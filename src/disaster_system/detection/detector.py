"""Lightweight UAV object detectors (ONNX Runtime YOLOv8n/v11n + EdgeLite CPU fallback)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from disaster_system.config.loader import DetectionSettings
from disaster_system.models import BoundingBox, Detection2D, ObjectClass
from disaster_system.utils.logging import get_logger
from disaster_system.utils.security import validate_safe_path

logger = get_logger("detection.detector")

# Standard COCO class index mapping for YOLOv8/YOLOv11 models
COCO_CLASS_MAP: dict[int, ObjectClass] = {
    0: ObjectClass.PERSON,
    2: ObjectClass.VEHICLE,  # car
    3: ObjectClass.VEHICLE,  # motorcycle
    5: ObjectClass.VEHICLE,  # bus
    7: ObjectClass.VEHICLE,  # truck
}


class BaseDetector(ABC):
    """Abstract detector interface returning 2D image-space detections."""

    @abstractmethod
    def detect(
        self, frame_bgr: np.ndarray, frame_index: int, timestamp: datetime
    ) -> list[Detection2D]:
        """Run inference on a single BGR frame."""


class ONNXDetector(BaseDetector):
    """YOLOv8n / YOLOv11n ONNX Runtime detector with session reuse and letterbox scaling."""

    def __init__(self, settings: DetectionSettings, session: Any | None = None) -> None:
        self.settings = settings
        if session is not None:
            self.session = session
        else:
            if not settings.onnx_model_path:
                raise ValueError("onnx_model_path must be set for ONNXDetector")
            model_path = validate_safe_path(
                settings.onnx_model_path, allowed_extensions={".onnx"}, must_exist=True
            )
            import onnxruntime as ort

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
        self.input_name = self.session.get_inputs()[0].name

    def _preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float, float]:
        h0, w0 = frame_bgr.shape[:2]
        iw, ih = self.settings.input_width, self.settings.input_height
        resized = cv2.resize(frame_bgr, (iw, ih), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))[np.newaxis, :, :, :]
        return np.ascontiguousarray(chw), w0 / float(iw), h0 / float(ih)

    def _decode_yolo_output(
        self,
        raw_output: np.ndarray,
        scale_x: float,
        scale_y: float,
        img_w: int,
        img_h: int,
        frame_index: int,
        timestamp: datetime,
    ) -> list[Detection2D]:
        arr = np.squeeze(raw_output, axis=0) if raw_output.ndim == 3 else raw_output
        # YOLOv8 outputs (4 + num_classes, N); transpose to (N, 4 + num_classes)
        if arr.ndim == 2 and (
            (arr.shape[0] < arr.shape[1] and arr.shape[0] <= 128)
            or (arr.shape[0] in {84, 85} and arr.shape[1] not in {84, 85})
        ):
            arr = arr.T

        if arr.ndim != 2 or arr.shape[1] < 5:
            return []

        boxes_xywh: list[list[float]] = []
        scores: list[float] = []
        classes: list[ObjectClass] = []

        # Support end-to-end (N, 6) [x1, y1, x2, y2, conf, cls] or (N, 4+C)
        if arr.shape[1] == 6:
            for row in arr:
                conf = float(row[4])
                cls_id = int(row[5])
                if conf < self.settings.confidence_threshold or cls_id not in COCO_CLASS_MAP:
                    continue
                x1 = max(0.0, min(float(img_w), float(row[0]) * scale_x))
                y1 = max(0.0, min(float(img_h), float(row[1]) * scale_y))
                x2 = max(x1 + 1.0, min(float(img_w), float(row[2]) * scale_x))
                y2 = max(y1 + 1.0, min(float(img_h), float(row[3]) * scale_y))
                boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
                scores.append(conf)
                classes.append(COCO_CLASS_MAP[cls_id])
        else:
            cls_scores = arr[:, 4:]
            cls_ids = np.argmax(cls_scores, axis=1)
            confs = np.max(cls_scores, axis=1)
            mask = confs >= self.settings.confidence_threshold
            for row, conf, cls_id in zip(arr[mask], confs[mask], cls_ids[mask], strict=True):
                cid = int(cls_id)
                if cid not in COCO_CLASS_MAP:
                    continue
                cx, cy, bw, bh = (
                    float(row[0]) * scale_x,
                    float(row[1]) * scale_y,
                    float(row[2]) * scale_x,
                    float(row[3]) * scale_y,
                )
                x1 = max(0.0, cx - 0.5 * bw)
                y1 = max(0.0, cy - 0.5 * bh)
                x2 = min(float(img_w), cx + 0.5 * bw)
                y2 = min(float(img_h), cy + 0.5 * bh)
                if x2 <= x1 or y2 <= y1:
                    continue
                boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
                scores.append(float(conf))
                classes.append(COCO_CLASS_MAP[cid])

        if not boxes_xywh:
            return []

        indices = cv2.dnn.NMSBoxes(
            boxes_xywh,
            scores,
            self.settings.confidence_threshold,
            self.settings.nms_iou_threshold,
        )
        flat_indices = np.array(indices).flatten().tolist() if len(indices) > 0 else []
        results: list[Detection2D] = []
        for idx in flat_indices[: self.settings.max_detections_per_frame]:
            x1, y1, w, h = boxes_xywh[idx]
            results.append(
                Detection2D(
                    frame_index=frame_index,
                    timestamp=timestamp,
                    object_class=classes[idx],
                    confidence=min(1.0, max(0.0, scores[idx])),
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x1 + w, y2=y1 + h),
                )
            )
        return results

    def detect(
        self, frame_bgr: np.ndarray, frame_index: int, timestamp: datetime
    ) -> list[Detection2D]:
        h0, w0 = frame_bgr.shape[:2]
        blob, sx, sy = self._preprocess(frame_bgr)
        outputs = self.session.run(None, {self.input_name: blob})
        return self._decode_yolo_output(
            np.asarray(outputs[0]), sx, sy, w0, h0, frame_index, timestamp
        )


class EdgeLiteDetector(BaseDetector):
    """Deterministic zero-dependency CPU detector for offline edge execution & synthetic scenes.

    Detects distinct high-saliency foreground blobs (people, vehicles, buildings) using
    HSV spectral-spatial separation and geometric shape heuristics without external weights.
    """

    def __init__(self, settings: DetectionSettings) -> None:
        self.settings = settings

    def _extract_class_boxes(
        self,
        mask: np.ndarray,
        obj_class: ObjectClass,
        min_area: float,
        max_area: float,
        scale_x: float,
        scale_y: float,
        base_conf: float,
        frame_index: int,
        timestamp: datetime,
    ) -> list[Detection2D]:
        kernel = np.ones((3, 3), dtype=np.uint8)
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        dets: list[Detection2D] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            fill_ratio = area / max(1.0, float(w * h))
            conf = min(0.96, base_conf + 0.15 * fill_ratio)
            if conf < self.settings.confidence_threshold:
                continue
            dets.append(
                Detection2D(
                    frame_index=frame_index,
                    timestamp=timestamp,
                    object_class=obj_class,
                    confidence=round(conf, 4),
                    bbox=BoundingBox(
                        x1=x * scale_x,
                        y1=y * scale_y,
                        x2=(x + w) * scale_x,
                        y2=(y + h) * scale_y,
                    ),
                )
            )
        return dets

    def detect(
        self, frame_bgr: np.ndarray, frame_index: int, timestamp: datetime
    ) -> list[Detection2D]:
        h0, w0 = frame_bgr.shape[:2]
        iw, ih = self.settings.input_width, self.settings.input_height
        resized = cv2.resize(frame_bgr, (iw, ih), interpolation=cv2.INTER_AREA)
        sx = w0 / float(iw)
        sy = h0 / float(ih)
        area_scale = (iw * ih) / (1280.0 * 720.0)

        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        # 1) Building rooftops: terracotta/red-orange roofs (H in [0..14] or [168..179])
        bldg_mask1 = cv2.inRange(hsv, (0, 95, 110), (14, 255, 255))
        bldg_mask2 = cv2.inRange(hsv, (168, 95, 110), (179, 255, 255))
        bldg_mask = cv2.bitwise_or(bldg_mask1, bldg_mask2)

        # 2) Vehicles: bright yellow/amber bodies (H in [20..36], S>120, V>140)
        veh_mask = cv2.inRange(hsv, (20, 120, 140), (36, 255, 255))

        # 3) People: high-visibility magenta/pink rescue vests (H in [138..164], S>110, V>130)
        person_mask = cv2.inRange(hsv, (138, 110, 130), (164, 255, 255))

        detections: list[Detection2D] = []
        detections.extend(
            self._extract_class_boxes(
                bldg_mask,
                ObjectClass.BUILDING,
                min_area=max(60.0, 450.0 * area_scale),
                max_area=20000.0 * area_scale,
                scale_x=sx,
                scale_y=sy,
                base_conf=0.78,
                frame_index=frame_index,
                timestamp=timestamp,
            )
        )
        detections.extend(
            self._extract_class_boxes(
                veh_mask,
                ObjectClass.VEHICLE,
                min_area=max(20.0, 90.0 * area_scale),
                max_area=3000.0 * area_scale,
                scale_x=sx,
                scale_y=sy,
                base_conf=0.75,
                frame_index=frame_index,
                timestamp=timestamp,
            )
        )
        detections.extend(
            self._extract_class_boxes(
                person_mask,
                ObjectClass.PERSON,
                min_area=max(6.0, 20.0 * area_scale),
                max_area=600.0 * area_scale,
                scale_x=sx,
                scale_y=sy,
                base_conf=0.72,
                frame_index=frame_index,
                timestamp=timestamp,
            )
        )
        return detections[: self.settings.max_detections_per_frame]


def build_detector(settings: DetectionSettings) -> BaseDetector:
    """Factory creating ONNX or EdgeLite detector based on config and model availability."""
    if settings.backend == "onnx":
        return ONNXDetector(settings)
    if settings.backend == "auto" and settings.onnx_model_path:
        p = Path(settings.onnx_model_path)
        if p.exists():
            logger.info("Using ONNXDetector with model %s", p.name)
            return ONNXDetector(settings)
        logger.warning("Configured ONNX model %s not found; falling back to EdgeLiteDetector", p)
    logger.info("Using EdgeLiteDetector (lightweight offline CPU mode)")
    return EdgeLiteDetector(settings)
