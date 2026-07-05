import time
from threading import Lock
from typing import List, Optional, Tuple

from PIL import Image

from server.config import Settings
from server.schemas import Detection, DetectResponse


class YOLOService:
    """Lazy-loaded local YOLO detector.

    The model is loaded on the first request so `/docs` and `/health` start quickly.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model = None
        self._lock = Lock()

    @property
    def model_name(self) -> str:
        return self.settings.yolo_model

    def _load_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from ultralytics import YOLO

                    self._model = YOLO(self.settings.yolo_model)
        return self._model

    def detect(self, image: Image.Image, confidence: Optional[float] = None) -> DetectResponse:
        model = self._load_model()
        threshold = confidence if confidence is not None else self.settings.yolo_confidence

        start = time.perf_counter()
        results = model.predict(image, conf=threshold, verbose=False)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        detections: List[Detection] = []
        if results:
            result = results[0]
            names = result.names
            if result.boxes is not None:
                for box in result.boxes:
                    xyxy = [float(v) for v in box.xyxy[0].tolist()]
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    label = str(names.get(cls_id, cls_id))
                    x1, y1, x2, y2 = xyxy
                    area_px = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                    detections.append(
                        Detection(
                            label=label,
                            confidence=round(conf, 4),
                            box_xyxy=[round(v, 2) for v in xyxy],
                            area_px=round(area_px, 2),
                        )
                    )

        width, height = image.size
        return DetectResponse(
            model=self.settings.yolo_model,
            image_width=width,
            image_height=height,
            inference_ms=round(elapsed_ms, 2),
            detections=detections,
        )

    def is_ready(self) -> Tuple[bool, str]:
        try:
            self._load_model()
            return True, "YOLO model loaded."
        except Exception as exc:
            return False, f"YOLO model failed to load: {exc}"
