"""Local desktop demo. Press Q or Esc to end the session."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import tempfile
import time

from cards import read_roster


class EventGate:
    """One room-level alert per category until the scene has cleared."""
    def __init__(self):
        self.state = {}

    def update(self, labels, now):
        alerts = []
        for label in list(self.state):
            if now - self.state[label][1] > 1.5:
                del self.state[label]
        for label in sorted(labels):
            start, _, emitted, count = self.state.get(label, (now, now, False, 0))
            count += 1
            if not emitted and count >= 2 and now - start >= 0.6:
                alerts.append(label)
                emitted = True
            self.state[label] = start, now, emitted, count
        return alerts


def check_in(payloads, roster, seen):
    added = []
    for payload in payloads:
        if not payload.startswith("EXAM:"):
            continue
        key = payload[5:]
        if key in roster and key not in seen:
            seen.add(key)
            added.append(key)
    return added


def run(args):
    import cv2
    from ultralytics import YOLO

    roster = read_roster(args.roster)
    model = YOLO(args.weights)
    phone_weights = args.phone_weights
    local_phone_weights = Path(__file__).with_name("phone-edge.pt")
    if phone_weights is None and args.weights == "yolov8n.pt" and local_phone_weights.is_file():
        phone_weights = str(local_phone_weights)
    phone_model = YOLO(phone_weights) if phone_weights else None
    labels = {"cell phone": "visible_phone", "visible_phone": "visible_phone",
              "paper_handoff": "paper_handoff"}
    phone_classes = []
    if phone_model is not None:
        phone_classes = [i for i, name in phone_model.names.items()
                         if labels.get(name) == "visible_phone"]
        if not phone_classes:
            raise ValueError("Phone weights must include cell phone or visible_phone")
    if not any(name in labels for name in model.names.values()):
        raise ValueError("Weights must include cell phone, visible_phone or paper_handoff")
    wanted = [i for i, name in model.names.items() if name in labels or name == "person"]
    source = int(args.source) if args.source.isdecimal() else args.source
    camera = cv2.VideoCapture(source)
    if not camera.isOpened():
        raise SystemExit(f"Cannot open source {source!r}. Check camera access or video path.")
    folder = Path("sessions")
    folder.mkdir(exist_ok=True)
    session = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=folder))
    print("Session logs:", session)
    detector, gate, seen = cv2.QRCodeDetector(), EventGate(), set()
    fps = camera.get(cv2.CAP_PROP_FPS)
    frame_number = 0
    start = time.monotonic()
    try:
        with (session / "attendance.csv").open("w", newline="", encoding="utf-8") as att, \
             (session / "events.csv").open("w", newline="", encoding="utf-8") as evt:
            attendance, events = csv.writer(att), csv.writer(evt)
            attendance.writerow(["seconds", "student_id", "name"])
            events.writerow(["seconds", "room_event", "review_status"])
            while True:
                ok, frame = camera.read()
                if not ok:
                    if not frame_number:
                        raise SystemExit("Source opened but supplied no frames")
                    break
                if isinstance(source, int):
                    now = time.monotonic() - start
                else:
                    now = frame_number / fps if fps > 0 else camera.get(cv2.CAP_PROP_POS_MSEC) / 1000
                frame_number += 1
                success, codes, _, _ = detector.detectAndDecodeMulti(frame)
                if not success or not any(codes):
                    code, _, _ = detector.detectAndDecode(frame)
                    codes = (code,) if code else ()
                for key in check_in(codes, roster, seen):
                    attendance.writerow([round(now, 2), key, roster[key]])
                    att.flush()
                result = model.predict(
                    frame, classes=wanted, conf=args.conf, imgsz=args.imgsz, verbose=False
                )[0]
                detected = [result.names[i] for i in result.boxes.cls.int().tolist()]
                view = result.plot()
                present = {labels[name] for name in detected if name in labels}
                if phone_model is not None and "visible_phone" not in present:
                    phone_result = phone_model.predict(
                        frame, classes=phone_classes, conf=args.conf, imgsz=args.imgsz, verbose=False
                    )[0]
                    phone_names = [phone_result.names[i] for i in phone_result.boxes.cls.int().tolist()]
                    present.update(labels[name] for name in phone_names if name in labels)
                    if phone_names:
                        view = phone_result.plot(img=view)
                for label in gate.update(present, now):
                    events.writerow([round(now, 2), label, "pending"])
                    evt.flush()
                visible_labels = present | ({"person"} if "person" in detected else set())
                visible = ", ".join(sorted(visible_labels)).replace("_", " ") or "none"
                status = f"Attendance {len(seen)}/{len(roster)} | Q: quit"
                cv2.putText(view, status, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 255, 100), 2)
                cv2.putText(view, f"Detected: {visible}", (10, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 255, 100), 2)
                if present:
                    cv2.putText(view, "CHEATING? Review required", (10, 86),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow("ExamVision", view)
                if cv2.waitKey(1) & 255 in (27, ord("q")):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--phone-weights", help="Optional supplemental phone detector checkpoint")
    parser.add_argument("--source", default="0", help="Camera index or local video path")
    parser.add_argument("--roster", default="roster.csv")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=960, help="YOLO inference image size")
    run(parser.parse_args())
