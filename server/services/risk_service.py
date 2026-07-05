from collections import Counter
from typing import List

from server.schemas import Detection, RiskItem

VULNERABLE_ROAD_USERS = {"person", "bicycle", "motorcycle"}
VEHICLES = {"car", "bus", "truck", "train"}
TRAFFIC_OBJECTS = {"traffic light", "stop sign", "parking meter"}
ANIMALS = {"dog", "cat", "horse", "sheep", "cow"}


def build_risks(detections: List[Detection], image_width: int, image_height: int) -> List[RiskItem]:
    """Simple local decision layer using YOLO detections.

    This is intentionally transparent. It should not pretend to be a validated safety system.
    Its job is to turn local perception output into research triage signals.
    """

    risks: List[RiskItem] = []
    labels = [det.label for det in detections]
    counts = Counter(labels)
    image_area = max(1, image_width * image_height)

    if any(label in VULNERABLE_ROAD_USERS for label in labels):
        users = sorted(set(labels).intersection(VULNERABLE_ROAD_USERS))
        risks.append(
            RiskItem(
                name="vulnerable road users",
                severity="high",
                reason=f"Detected {', '.join(users)}. These cases are important for safety validation.",
            )
        )

    vehicle_count = sum(counts[label] for label in VEHICLES)
    if vehicle_count >= 5:
        risks.append(
            RiskItem(
                name="crowded traffic scene",
                severity="medium",
                reason=f"Detected {vehicle_count} vehicle-like objects; occlusion and association errors are likely.",
            )
        )
    elif vehicle_count > 0:
        risks.append(
            RiskItem(
                name="vehicle interaction",
                severity="low",
                reason=f"Detected {vehicle_count} vehicle-like objects that can be used for tracking or spacing checks.",
            )
        )

    large_objects = [det for det in detections if det.area_px / image_area > 0.20]
    if large_objects:
        names = sorted({det.label for det in large_objects})
        risks.append(
            RiskItem(
                name="near-field object",
                severity="high",
                reason=f"Large image footprint from {', '.join(names)}; likely close range or partial occlusion.",
            )
        )

    if any(label in TRAFFIC_OBJECTS for label in labels):
        objs = sorted(set(labels).intersection(TRAFFIC_OBJECTS))
        risks.append(
            RiskItem(
                name="traffic control cue",
                severity="medium",
                reason=f"Detected {', '.join(objs)}; useful for decision-making and rule-compliance tests.",
            )
        )

    if any(label in ANIMALS for label in labels):
        animals = sorted(set(labels).intersection(ANIMALS))
        risks.append(
            RiskItem(
                name="unusual road obstacle",
                severity="medium",
                reason=f"Detected {', '.join(animals)}; useful for out-of-distribution evaluation.",
            )
        )

    if not risks:
        risks.append(
            RiskItem(
                name="no obvious local risk",
                severity="low",
                reason="YOLO did not detect high-priority road users, traffic signs, or large near-field objects.",
            )
        )

    return risks


def build_recommendation(risks: List[RiskItem], detections: List[Detection]) -> str:
    severities = [risk.severity for risk in risks]
    if "high" in severities:
        return (
            "Prioritize this frame for manual review. It likely contains safety-critical or close-range objects."
        )
    if "medium" in severities:
        return (
            "Keep this frame for validation. It has useful interaction or traffic-control cues, but check labels manually."
        )
    if len(detections) == 0:
        return (
            "Use as a negative or low-complexity sample, but do not oversell it as a hard perception case."
        )
    return "Useful as a routine perception sample. Add it to the dataset only if it improves class balance."
