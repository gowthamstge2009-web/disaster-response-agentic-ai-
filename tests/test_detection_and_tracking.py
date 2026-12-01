"""Unit tests for ONNX/EdgeLite detection, ByteTrack-lite tracking, and satellite change detection."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np

from disaster_system.config.loader import (
    ChangeDetectionSettings,
    DetectionSettings,
    TrackingSettings,
)
from disaster_system.detection.change_detection import detect_flood_change
from disaster_system.detection.detector import EdgeLiteDetector, ONNXDetector
from disaster_system.detection.tracker import ByteTrackLite
from disaster_system.io.raster import GeoRaster
from disaster_system.models import BoundingBox, Detection2D, ObjectClass


class _MockInput:
    name = "images"


class _MockOrtSession:
    """Mock onnxruntime.InferenceSession returning YOLOv8 (1, 84, 2) tensor."""

    def get_inputs(self) -> list[_MockInput]:
        return [_MockInput()]

    def run(self, _outputs: object, _inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        arr = np.zeros((1, 84, 2), dtype=np.float32)
        # Anchor 0: person (class 0) at center (320, 192), size (40, 80), conf 0.85
        arr[0, 0:4, 0] = [320.0, 192.0, 40.0, 80.0]
        arr[0, 4 + 0, 0] = 0.85
        # Anchor 1: car (class 2 -> vehicle) at (120, 100), size (60, 40), conf 0.78
        arr[0, 0:4, 1] = [120.0, 100.0, 60.0, 40.0]
        arr[0, 4 + 2, 1] = 0.78
        return [arr]


def test_onnx_detector_decodes_yolov8_tensor() -> None:
    settings = DetectionSettings(backend="onnx", input_width=640, input_height=384)
    det = ONNXDetector(settings, session=_MockOrtSession())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    out = det.detect(frame, frame_index=0, timestamp=datetime.now(UTC))
    classes = {d.object_class for d in out}
    assert ObjectClass.PERSON in classes
    assert ObjectClass.VEHICLE in classes


def test_edge_lite_detector_handles_empty_frame() -> None:
    det = EdgeLiteDetector(DetectionSettings(backend="edge_lite"))
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    assert det.detect(blank, 0, datetime.now(UTC)) == []


def test_bytetrack_lite_maintains_ids_across_motion() -> None:
    tracker = ByteTrackLite(TrackingSettings(high_conf_threshold=0.5, low_conf_threshold=0.2))
    t0 = datetime.now(UTC)

    d0 = [
        Detection2D(
            frame_index=0,
            timestamp=t0,
            object_class=ObjectClass.VEHICLE,
            confidence=0.85,
            bbox=BoundingBox(x1=100, y1=100, x2=160, y2=140),
        )
    ]
    out0 = tracker.update(d0, frame_index=0)
    assert len(out0) == 1
    tid = out0[0].track_id

    # Low-confidence detection slightly shifted (ByteTrack stage-2 association!)
    d1 = [
        Detection2D(
            frame_index=1,
            timestamp=t0 + timedelta(seconds=0.1),
            object_class=ObjectClass.VEHICLE,
            confidence=0.30,
            bbox=BoundingBox(x1=106, y1=102, x2=166, y2=142),
        )
    ]
    out1 = tracker.update(d1, frame_index=1)
    assert len(out1) == 1
    assert out1[0].track_id == tid


def test_optical_ndwi_and_sar_change_detection() -> None:
    # 4-band RGB+NIR optical test: flood square in center
    before_opt = np.zeros((100, 100, 4), dtype=np.float32)
    before_opt[:, :, 1] = 0.2  # Green
    before_opt[:, :, 3] = 0.6  # High NIR -> dry vegetation (NDWI < 0)

    after_opt = before_opt.copy()
    after_opt[30:70, 30:70, 1] = 0.5  # Green
    after_opt[30:70, 30:70, 3] = 0.1  # Low NIR -> water (NDWI > 0.6)

    r_before = GeoRaster(before_opt, 80.22, 13.02, 0.0001, -0.0001)
    r_after = GeoRaster(after_opt, 80.22, 13.02, 0.0001, -0.0001)
    res_opt = detect_flood_change(r_before, r_after, ChangeDetectionSettings(sensor_type="optical"))
    assert res_opt.flooded_area_sq_km > 0.0
    assert res_opt.polygon_count >= 1

    # SAR test: dB backscatter drops from -6 dB (dry) to -22 dB (specular water)
    before_sar = np.full((100, 100, 1), -6.0, dtype=np.float32)
    after_sar = before_sar.copy()
    after_sar[25:65, 25:65, 0] = -22.0
    res_sar = detect_flood_change(
        GeoRaster(before_sar, 80.22, 13.02, 0.0001, -0.0001),
        GeoRaster(after_sar, 80.22, 13.02, 0.0001, -0.0001),
        ChangeDetectionSettings(sensor_type="sar", sar_water_threshold_db=-15.0),
    )
    assert res_sar.flooded_area_sq_km > 0.0
    assert res_sar.sensor_type == "sar"
