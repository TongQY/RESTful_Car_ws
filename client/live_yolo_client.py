#!/usr/bin/env python3
"""Open a webcam or video, call the RESTful_Car_ws YOLO endpoint, and draw boxes.

The detector is not run in this client process. Frames are encoded as JPEG,
posted to the FastAPI server's /detect endpoint, and the returned bbox JSON is
rendered on the video stream.
"""

from __future__ import annotations

import argparse
import base64
import time
from pathlib import Path
from typing import Any

import cv2
import requests


WINDOW_NAME = "RESTful_Car_ws remote YOLO client"


class RemoteYoloError(RuntimeError):
    """Raised when the remote YOLO endpoint cannot return valid detections."""


def parse_source(value: str) -> int | str:
    """Convert numeric camera source strings to int, otherwise keep video path/URL."""

    if value.isdigit():
        return int(value)
    return value


def encode_frame_to_base64(frame: Any, jpeg_quality: int) -> str:
    """Encode an OpenCV BGR frame as base64 JPEG."""

    ok, buffer = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
    )
    if not ok:
        raise RemoteYoloError("Could not encode frame as JPEG.")
    return base64.b64encode(buffer).decode("ascii")


def call_detect_endpoint(
    session: requests.Session,
    api_url: str,
    frame: Any,
    confidence: float,
    jpeg_quality: int,
    timeout: float,
) -> dict[str, Any]:
    """Send one frame to /detect and return the JSON response."""

    image_base64 = encode_frame_to_base64(frame, jpeg_quality=jpeg_quality)
    payload = {"image_base64": image_base64, "confidence": confidence}

    try:
        response = session.post(api_url, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise RemoteYoloError(f"Request to {api_url} failed: {exc}") from exc

    if response.status_code != 200:
        text = response.text[:500]
        raise RemoteYoloError(f"Remote API returned HTTP {response.status_code}: {text}")

    try:
        data = response.json()
    except ValueError as exc:
        raise RemoteYoloError("Remote API did not return valid JSON.") from exc

    return data


def draw_detections(frame: Any, detection_result: dict[str, Any], min_confidence: float) -> None:
    """Draw detection boxes in-place on a BGR frame."""

    detections = detection_result.get("detections", [])
    for det in detections:
        confidence = float(det.get("confidence", 0.0))
        if confidence < min_confidence:
            continue

        label = str(det.get("label", "object"))
        x1, y1, x2, y2 = [int(round(v)) for v in det.get("box_xyxy", [0, 0, 0, 0])]
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w - 1, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{label} {confidence:.2f}"
        text_y = max(20, y1 - 8)
        cv2.putText(
            frame,
            text,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )


def draw_overlay(
    frame: Any,
    fps: float,
    remote_ms: float | None,
    detections_count: int,
    status: str,
) -> None:
    """Draw status text on the frame."""

    remote_text = "remote: n/a" if remote_ms is None else f"remote: {remote_ms:.1f} ms"
    lines = [
        f"fps: {fps:.1f} | {remote_text} | detections: {detections_count}",
        status,
        "q/ESC: quit | s: save screenshot",
    ]

    y = 26
    for line in lines:
        cv2.putText(
            frame,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y += 26


def resize_for_sending(frame: Any, width: int | None) -> tuple[Any, float, float]:
    """Resize a frame before sending it to the server and return scale factors.

    Returns (frame_to_send, scale_x, scale_y), where scale maps remote boxes back
    to the original display frame size.
    """

    if width is None or width <= 0 or frame.shape[1] <= width:
        return frame, 1.0, 1.0

    original_h, original_w = frame.shape[:2]
    ratio = width / float(original_w)
    new_h = int(round(original_h * ratio))
    resized = cv2.resize(frame, (width, new_h), interpolation=cv2.INTER_AREA)
    return resized, original_w / float(width), original_h / float(new_h)


def scale_detection_boxes(detection_result: dict[str, Any], scale_x: float, scale_y: float) -> dict[str, Any]:
    """Scale bbox coordinates from sent-frame size back to displayed-frame size."""

    if scale_x == 1.0 and scale_y == 1.0:
        return detection_result

    scaled = dict(detection_result)
    scaled_detections = []
    for det in detection_result.get("detections", []):
        det_copy = dict(det)
        x1, y1, x2, y2 = det_copy.get("box_xyxy", [0, 0, 0, 0])
        det_copy["box_xyxy"] = [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y]
        scaled_detections.append(det_copy)
    scaled["detections"] = scaled_detections
    return scaled


def build_output_writer(path: str | None, fps: float, frame: Any) -> cv2.VideoWriter | None:
    """Create a video writer if an output path is requested."""

    if not path:
        return None
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(output_path), fourcc, max(1.0, fps), (w, h))
    if not writer.isOpened():
        raise RemoteYoloError(f"Could not open output video file: {output_path}")
    return writer


def run_client(args: argparse.Namespace) -> None:
    source = parse_source(args.source)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    source_fps = capture.get(cv2.CAP_PROP_FPS)
    if source_fps <= 1 or source_fps != source_fps:
        source_fps = 30.0

    session = requests.Session()
    last_result: dict[str, Any] = {"detections": []}
    last_remote_ms: float | None = None
    last_status = "waiting for first remote detection"
    writer: cv2.VideoWriter | None = None
    frame_index = 0
    fps = 0.0
    previous_time = time.perf_counter()

    print(f"Source: {args.source}")
    print(f"Remote YOLO endpoint: {args.api_url}")
    print("Press q or ESC to quit.")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            now = time.perf_counter()
            fps = 1.0 / max(1e-6, now - previous_time)
            previous_time = now

            should_call_remote = frame_index % args.detect_every == 0
            if should_call_remote:
                frame_to_send, scale_x, scale_y = resize_for_sending(frame, args.resize_width)
                try:
                    start = time.perf_counter()
                    result = call_detect_endpoint(
                        session=session,
                        api_url=args.api_url,
                        frame=frame_to_send,
                        confidence=args.confidence,
                        jpeg_quality=args.jpeg_quality,
                        timeout=args.timeout,
                    )
                    last_remote_ms = (time.perf_counter() - start) * 1000.0
                    last_result = scale_detection_boxes(result, scale_x, scale_y)
                    last_status = "remote YOLO OK"
                except RemoteYoloError as exc:
                    last_status = f"remote error: {exc}"
                    print(last_status)

            draw_detections(frame, last_result, min_confidence=args.confidence)
            draw_overlay(
                frame=frame,
                fps=fps,
                remote_ms=last_remote_ms,
                detections_count=len(last_result.get("detections", [])),
                status=last_status,
            )

            if writer is None and args.output:
                writer = build_output_writer(args.output, source_fps, frame)
            if writer is not None:
                writer.write(frame)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                screenshot_path = Path(args.screenshot)
                screenshot_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(screenshot_path), frame)
                print(f"Saved screenshot: {screenshot_path}")

            frame_index += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        session.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Open a webcam/video, call RESTful_Car_ws /detect, and draw YOLO bboxes.",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index such as 0, a video path, or a video stream URL. Default: 0.",
    )
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000/detect",
        help="Full URL of the RESTful_Car_ws /detect endpoint.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="YOLO confidence threshold sent to the server. Default: 0.25.",
    )
    parser.add_argument(
        "--detect-every",
        type=int,
        default=3,
        help="Call the remote detector every N frames and reuse the latest boxes in between. Default: 3.",
    )
    parser.add_argument(
        "--resize-width",
        type=int,
        default=960,
        help="Resize frames to this width before sending. Use 0 to disable. Default: 960.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=80,
        help="JPEG quality for frames sent to the API, 1-100. Default: 80.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="HTTP timeout in seconds. Default: 10.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save annotated video, for example outputs/annotated.mp4.",
    )
    parser.add_argument(
        "--screenshot",
        default="outputs/client_screenshot.jpg",
        help="Path used when pressing s. Default: outputs/client_screenshot.jpg.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.detect_every < 1:
        raise SystemExit("--detect-every must be >= 1")
    if not 1 <= args.jpeg_quality <= 100:
        raise SystemExit("--jpeg-quality must be between 1 and 100")
    if not 0.0 <= args.confidence <= 1.0:
        raise SystemExit("--confidence must be between 0.0 and 1.0")

    run_client(args)


if __name__ == "__main__":
    main()
