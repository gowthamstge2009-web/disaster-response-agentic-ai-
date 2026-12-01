"""Before/after satellite flood change detection for optical (NDWI/RGB) and SAR imagery."""

from __future__ import annotations

import cv2
import numpy as np
from pyproj import Transformer
from shapely.geometry import Polygon, mapping

from disaster_system.config.loader import ChangeDetectionSettings
from disaster_system.geospatial.index import project_geometry
from disaster_system.io.raster import GeoRaster
from disaster_system.models import FloodChangeResult


def _compute_water_mask(raster: GeoRaster, settings: ChangeDetectionSettings) -> np.ndarray:
    """Compute binary water mask (uint8 0/255) for optical (NDWI/RGB) or SAR imagery."""
    arr = raster.data.astype(np.float32)

    if settings.sensor_type == "sar":
        # Band 0 holds backscatter in dB (or 0-255 scaled proxy if uint8)
        band0 = arr[:, :, 0]
        if band0.max() > 10.0 and band0.min() >= 0.0:
            # Convert 8-bit SAR intensity proxy [0..255] to approximate dB [-30..0]
            band0 = (band0 / 255.0) * 30.0 - 30.0
        # Speckle smoothing before thresholding
        smoothed = cv2.medianBlur(band0.astype(np.float32), 3)
        mask = (smoothed < settings.sar_water_threshold_db).astype(np.uint8) * 255
        return mask

    # Optical imagery
    if arr.shape[2] >= 4:
        # Standard 4-band RGB+NIR: NDWI = (Green - NIR) / (Green + NIR + eps)
        green = arr[:, :, 1]
        nir = arr[:, :, 3]
        ndwi = (green - nir) / (green + nir + 1e-6)
        return (ndwi > settings.ndwi_threshold).astype(np.uint8) * 255

    if arr.shape[2] == 3:
        # 3-band RGB optical proxy: Blue-Green dominance over Red & moderate brightness
        r = arr[:, :, 0]
        g = arr[:, :, 1]
        b = arr[:, :, 2]
        water_idx = ((b + g) * 0.5 - r) / ((b + g) * 0.5 + r + 1e-6)
        blue_over_green = b >= (g * 0.90)
        not_bright_white = (r < 210.0) | (b > r + 15.0)
        return (
            (water_idx > settings.rgb_water_index_threshold) & blue_over_green & not_bright_white
        ).astype(np.uint8) * 255

    # Single-band grayscale fallback
    norm = arr[:, :, 0]
    return (norm < np.percentile(norm, 20)).astype(np.uint8) * 255


def detect_flood_change(
    before_raster: GeoRaster,
    after_raster: GeoRaster,
    settings: ChangeDetectionSettings | None = None,
) -> FloodChangeResult:
    """Detect newly inundated areas between before and after satellite images."""
    cfg = settings or ChangeDetectionSettings()

    # Align after_raster dimensions to before_raster if slightly mismatched
    if (after_raster.height, after_raster.width) != (before_raster.height, before_raster.width):
        resized_data = cv2.resize(
            after_raster.data,
            (before_raster.width, before_raster.height),
            interpolation=cv2.INTER_NEAREST,
        )
        if resized_data.ndim == 2:
            resized_data = resized_data[:, :, np.newaxis]
        after_aligned = GeoRaster(
            data=resized_data,
            origin_x=before_raster.origin_x,
            origin_y=before_raster.origin_y,
            pixel_size_x=before_raster.pixel_size_x,
            pixel_size_y=before_raster.pixel_size_y,
            rot_x=before_raster.rot_x,
            rot_y=before_raster.rot_y,
            crs_epsg=before_raster.crs_epsg,
        )
    else:
        after_aligned = after_raster

    before_water = _compute_water_mask(before_raster, cfg)
    after_water = _compute_water_mask(after_aligned, cfg)

    # Newly flooded pixels = water in after image AND NOT permanent water in before image
    change_mask = cv2.bitwise_and(after_water, cv2.bitwise_not(before_water))
    k = max(1, cfg.morphology_kernel_size | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    change_mask = cv2.morphologyEx(change_mask, cv2.MORPH_OPEN, kernel)
    change_mask = cv2.morphologyEx(change_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(change_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    to_equal_area = Transformer.from_crs("EPSG:4326", cfg.equal_area_crs, always_xy=True)

    features: list[dict[str, object]] = []
    total_area_m2 = 0.0

    for idx, cnt in enumerate(contours):
        if len(cnt) < 3:
            continue
        # Simplify slightly to keep GeoJSON compact and Leaflet rendering fast
        epsilon = 1.5
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        if len(approx) < 3:
            approx = cnt

        coords = [after_aligned.pixel_to_wgs84(float(pt[0][0]), float(pt[0][1])) for pt in approx]
        if coords[0] != coords[-1]:
            coords.append(coords[0])
        poly = Polygon(coords)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or poly.geom_type not in {"Polygon", "MultiPolygon"}:
            continue

        poly_eq = project_geometry(poly, to_equal_area)
        area_m2 = float(poly_eq.area)
        if area_m2 < cfg.min_flood_polygon_area_m2:
            continue

        total_area_m2 += area_m2
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(poly),
                "properties": {
                    "id": f"flood_zone_{idx + 1}",
                    "area_sq_km": round(area_m2 / 1_000_000.0, 5),
                    "sensor_type": cfg.sensor_type,
                },
            }
        )

    return FloodChangeResult(
        sensor_type=cfg.sensor_type,
        flooded_area_sq_km=round(total_area_m2 / 1_000_000.0, 5),
        polygon_count=len(features),
        flood_geojson={"type": "FeatureCollection", "features": features},
        pixel_count_changed=int(np.count_nonzero(change_mask)),
        bounds_wgs84=after_aligned.bounds_wgs84(),
    )
