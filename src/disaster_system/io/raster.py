"""Lightweight GeoTIFF and PNG+WorldFile (.pgw/.wld) raster loader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile
from pyproj import Transformer

from disaster_system.config.loader import SecuritySettings
from disaster_system.io.validators import validate_raster_file
from disaster_system.utils.security import SecurityValidationError


@dataclass(frozen=True)
class GeoRaster:
    """Georeferenced multi-band or single-band satellite raster."""

    data: np.ndarray  # Shape (H, W, C) float32 or uint8
    # Affine coefficients mapping pixel (col, row) -> (x, y) in source CRS:
    # x = origin_x + col * pixel_size_x + row * rot_x
    # y = origin_y + col * rot_y + row * pixel_size_y
    origin_x: float
    origin_y: float
    pixel_size_x: float
    pixel_size_y: float
    rot_x: float = 0.0
    rot_y: float = 0.0
    crs_epsg: str = "EPSG:4326"

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    def pixel_to_crs(self, col: float, row: float) -> tuple[float, float]:
        """Map raster pixel center/corner (col, row) to source CRS coordinates."""
        x = self.origin_x + col * self.pixel_size_x + row * self.rot_x
        y = self.origin_y + col * self.rot_y + row * self.pixel_size_y
        return x, y

    def pixel_to_wgs84(self, col: float, row: float) -> tuple[float, float]:
        """Return (lon, lat) in EPSG:4326 for a given pixel coordinate."""
        x, y = self.pixel_to_crs(col, row)
        if self.crs_epsg.upper() == "EPSG:4326":
            return x, y
        transformer = Transformer.from_crs(self.crs_epsg, "EPSG:4326", always_xy=True)
        lon, lat = transformer.transform(x, y)
        return float(lon), float(lat)

    def bounds_wgs84(self) -> tuple[float, float, float, float]:
        """Return (min_lon, min_lat, max_lon, max_lat)."""
        corners = [
            self.pixel_to_wgs84(0.0, 0.0),
            self.pixel_to_wgs84(float(self.width), 0.0),
            self.pixel_to_wgs84(0.0, float(self.height)),
            self.pixel_to_wgs84(float(self.width), float(self.height)),
        ]
        lons = [c[0] for c in corners]
        lats = [c[1] for c in corners]
        return (min(lons), min(lats), max(lons), max(lats))


def _load_world_file(raster_path: Path) -> tuple[float, float, float, float, float, float, str]:
    candidates = [
        raster_path.with_suffix(".pgw"),
        raster_path.with_suffix(".wld"),
        raster_path.with_suffix(".tfw"),
    ]
    world_path = next((p for p in candidates if p.exists()), None)
    if world_path is None:
        raise SecurityValidationError(
            f"PNG raster '{raster_path.name}' requires a sidecar world file (.pgw or .wld)"
        )
    lines = [
        line.strip() for line in world_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if len(lines) < 6:
        raise SecurityValidationError(f"World file '{world_path.name}' must have 6 numeric lines")
    px_x, rot_y, rot_x, px_y, origin_x, origin_y = (float(lines[i]) for i in range(6))

    crs_epsg = "EPSG:4326"
    meta_sidecar = raster_path.with_suffix(".json")
    if meta_sidecar.exists():
        meta = json.loads(meta_sidecar.read_text(encoding="utf-8"))
        if isinstance(meta, dict) and isinstance(meta.get("crs"), str):
            crs_epsg = meta["crs"]
    return origin_x, origin_y, px_x, px_y, rot_x, rot_y, crs_epsg


def load_geo_raster(path: str | Path, security: SecuritySettings | None = None) -> GeoRaster:
    """Load a GeoTIFF or PNG+world file satellite image into a GeoRaster."""
    sec = security or SecuritySettings()
    resolved = validate_raster_file(path, sec)
    suffix = resolved.suffix.lower()

    if suffix == ".png":
        img = cv2.imread(str(resolved), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise SecurityValidationError(f"Failed to decode PNG raster: {resolved.name}")
        if img.ndim == 2:
            img = img[:, :, np.newaxis]
        elif img.shape[2] >= 3:
            # Convert OpenCV BGR(A) to RGB(A)
            if img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        origin_x, origin_y, px_x, px_y, rot_x, rot_y, crs_epsg = _load_world_file(resolved)
        return GeoRaster(
            data=img.astype(np.float32),
            origin_x=origin_x,
            origin_y=origin_y,
            pixel_size_x=px_x,
            pixel_size_y=px_y,
            rot_x=rot_x,
            rot_y=rot_y,
            crs_epsg=crs_epsg,
        )

    # GeoTIFF path via tifffile
    with tifffile.TiffFile(str(resolved)) as tif:
        arr = tif.asarray()
        if arr.ndim == 2:
            arr = arr[:, :, np.newaxis]
        elif (
            arr.ndim == 3
            and arr.shape[0] <= 8
            and arr.shape[0] < arr.shape[1]
            and arr.shape[0] < arr.shape[2]
        ):
            # Convert band-first (C, H, W) to (H, W, C)
            arr = np.transpose(arr, (1, 2, 0))

        page = tif.pages[0]
        tags: Any = page.tags if isinstance(page, tifffile.TiffPage) else {}
        scale_tag = tags.get("ModelPixelScaleTag")
        tie_tag = tags.get("ModelTiepointTag")
        if scale_tag is not None and tie_tag is not None:
            sx, sy, _ = scale_tag.value
            tie = tie_tag.value  # (i, j, k, x, y, z)
            origin_x = float(tie[3]) - float(tie[0]) * float(sx)
            origin_y = float(tie[4]) + float(tie[1]) * float(sy)
            px_x = float(sx)
            px_y = -float(sy)
            crs_epsg = "EPSG:4326"
            geo_keys = tags.get("GeoKeyDirectoryTag")
            if geo_keys is not None and len(geo_keys.value) >= 8:
                vals = list(geo_keys.value)
                for idx in range(4, len(vals) - 3, 4):
                    key_id, _loc, _cnt, val_off = vals[idx : idx + 4]
                    # GeographicTypeGeoKey (2048) or ProjectedCSTypeGeoKey (3072)
                    if key_id in (2048, 3072) and 1000 <= val_off <= 32767:
                        crs_epsg = f"EPSG:{val_off}"
            return GeoRaster(
                data=arr.astype(np.float32),
                origin_x=origin_x,
                origin_y=origin_y,
                pixel_size_x=px_x,
                pixel_size_y=px_y,
                crs_epsg=crs_epsg,
            )

        # Fallback to world file alongside TIFF if GeoTIFF tags absent
        origin_x, origin_y, px_x, px_y, rot_x, rot_y, crs_epsg = _load_world_file(resolved)
        return GeoRaster(
            data=arr.astype(np.float32),
            origin_x=origin_x,
            origin_y=origin_y,
            pixel_size_x=px_x,
            pixel_size_y=px_y,
            rot_x=rot_x,
            rot_y=rot_y,
            crs_epsg=crs_epsg,
        )
