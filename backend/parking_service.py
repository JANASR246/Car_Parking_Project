
import cv2
import json
import math
import time
import threading
from pathlib import Path
from collections import deque
from ultralytics import YOLO
from datetime import datetime

# Project paths
BASE = Path(__file__).resolve().parent.parent

VIDEO_FILE = BASE / "parking.mp4"
SLOTS_FILE = BASE / "slots.json"
POINTS_FILE = BASE / "entry_exit.json"
MODEL_FILE = BASE / "yolov8n.pt"

# Original occupancy settings
CANNY_LOW = 60
CANNY_HIGH = 160
OCCUPANCY_THRESHOLD = 0.12

VEHICLE_CLASSES = [2, 3, 5, 7]
YOLO_CONFIDENCE = 0.25
TRACKER_CONFIG = "bytetrack.yaml"

GATE_RADIUS = 55
HISTORY_LENGTH = 7
OCCUPIED_VOTES = 3


class ParkingService:

    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.thread = None

        self.model = None
        self.latest_frame = None
        self.error = None

        self.slots = []
        self.entry_point = None
        self.exit_point = None
        self.slot_states = []
        self.state_history = []

        self.entry_count = 0
        self.exit_count = 0

        self.entry_counted_ids = set()
        self.exit_counted_ids = set()

        self.recommended_slot = None

        # Vehicle entry and exit history
        self.events = deque(maxlen=200)

    def load_data(self):
        if SLOTS_FILE.exists():
            data = json.loads(
                SLOTS_FILE.read_text(encoding="utf-8")
            )

            if isinstance(data, list):
                for item in data:
                    if (
                        isinstance(item, list)
                        and len(item) == 4
                        and all(
                            isinstance(v, (int, float))
                            for v in item
                        )
                    ):
                        x1, y1, x2, y2 = map(int, item)

                        if x2 > x1 and y2 > y1:
                            self.slots.append(
                                [x1, y1, x2, y2]
                            )

        if POINTS_FILE.exists():
            data = json.loads(
                POINTS_FILE.read_text(encoding="utf-8")
            )

            self.entry_point = data.get("entry")
            self.exit_point = data.get("exit")

        self.slot_states = [False] * len(self.slots)

    def start(self):
        if self.running:
            return

        self.running = True

        self.thread = threading.Thread(
            target=self.process_video,
            daemon=True
        )

        self.thread.start()

    def get_snapshot(self):
        with self.lock:
            vacant = sum(
                not x for x in self.slot_states
            )

            occupied = sum(self.slot_states)

            return {
                "status": (
                    "online"
                    if self.latest_frame is not None
                    else "starting"
                ),

                "total_slots": len(self.slots),
                "vacant_slots": vacant,
                "occupied_slots": occupied,

                "entry_count": self.entry_count,
                "exit_count": self.exit_count,

                "inside_count": max(
                    0,
                    self.entry_count - self.exit_count
                ),

                "recommended_slot": (
                    self.recommended_slot + 1
                    if self.recommended_slot is not None
                    else None
                ),

                "slots": [
                    {
                        "slot_number": i + 1,
                        "status": (
                            "occupied"
                            if occupied
                            else "vacant"
                        ),
                        "recommended": (
                            i == self.recommended_slot
                        )
                    }
                    for i, occupied in enumerate(
                        self.slot_states
                    )
                ],

                "error": self.error
            }

    def get_frame(self):
        with self.lock:
            return self.latest_frame

    # Get vehicle entry and exit history
    def get_events(self):
        with self.lock:
            return list(self.events)

    def recommend_slot(self):
        with self.lock:
            available = [
                i
                for i, occupied in enumerate(
                    self.slot_states
                )
                if not occupied
            ]

            if not available:
                self.recommended_slot = None
                return None

            if self.entry_point is None:
                self.recommended_slot = available[0]

            else:
                self.recommended_slot = min(
                    available,
                    key=lambda i: math.dist(
                        self.entry_point,
                        self.slot_center(self.slots[i])
                    )
                )

            return self.recommended_slot + 1

    @staticmethod
    def slot_center(slot):
        x1, y1, x2, y2 = slot

        return (
            (x1 + x2) // 2,
            (y1 + y2) // 2
        )

    def calculate_occupancy(self, frame):
        height, width = frame.shape[:2]

        raw_states = []

        for x1, y1, x2, y2 in self.slots:

            x1 = max(0, min(width, x1))
            x2 = max(0, min(width, x2))

            y1 = max(0, min(height, y1))
            y2 = max(0, min(height, y2))

            roi = frame[y1:y2, x1:x2]

            if roi.size == 0:
                raw_states.append(False)
                continue

            gray = cv2.cvtColor(
                roi,
                cv2.COLOR_BGR2GRAY
            )

            edges = cv2.Canny(
                gray,
                CANNY_LOW,
                CANNY_HIGH
            )

            edge_ratio = (
                cv2.countNonZero(edges)
                / float(edges.size)
            )

            raw_states.append(
                edge_ratio >= OCCUPANCY_THRESHOLD
            )

        self.state_history.append(
            raw_states[:]
        )

        if len(self.state_history) > HISTORY_LENGTH:
            self.state_history.pop(0)

        smoothed = []

        for i in range(len(raw_states)):

            votes = sum(
                1
                for old in self.state_history
                if i < len(old) and old[i]
            )

            smoothed.append(
                votes >= min(
                    OCCUPIED_VOTES,
                    len(self.state_history)
                )
            )

        return smoothed

    # Record a vehicle event
    def record_event(self, track_id, event_name):
        self.events.appendleft({
            "vehicle_id": int(track_id),
            "event": event_name,
            "time": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        })

    def process_video(self):
        cap = None

        try:
            self.load_data()

            self.model = YOLO(
                str(MODEL_FILE)
            )

            cap = cv2.VideoCapture(
                str(VIDEO_FILE)
            )

            if not cap.isOpened():
                raise RuntimeError(
                    "Cannot open parking.mp4"
                )

            while self.running:

                ok, frame = cap.read()

                if not ok:
                    cap.set(
                        cv2.CAP_PROP_POS_FRAMES,
                        0
                    )

                    self.state_history.clear()
                    continue

                results = self.model.track(
                    frame,
                    persist=True,
                    classes=VEHICLE_CLASSES,
                    conf=YOLO_CONFIDENCE,
                    tracker=TRACKER_CONFIG,
                    verbose=False
                )[0]

                vehicles = []

                if results.boxes is not None:

                    ids = (
                        results.boxes.id.int().cpu().tolist()
                        if results.boxes.id is not None
                        else [-1] * len(results.boxes)
                    )

                    boxes = (
                        results.boxes.xyxy.int().cpu().tolist()
                    )

                    classes = (
                        results.boxes.cls.int().cpu().tolist()
                    )

                    vehicles = list(
                        zip(ids, boxes, classes)
                    )

                states = self.calculate_occupancy(
                    frame
                )

                with self.lock:

                    self.slot_states = states

                    # Vehicle entry and exit counting
                    for track_id, box, class_id in vehicles:

                        if class_id != 2 or track_id < 0:
                            continue

                        x1, y1, x2, y2 = box

                        foot = (
                            (x1 + x2) // 2,
                            y2
                        )

                        # Entry event
                        if (
                            self.entry_point is not None
                            and track_id not in self.entry_counted_ids
                            and math.dist(
                                foot,
                                tuple(self.entry_point)
                            ) <= GATE_RADIUS
                        ):

                            self.entry_counted_ids.add(
                                track_id
                            )

                            self.entry_count += 1

                            self.record_event(
                                track_id,
                                "Entry"
                            )

                        # Exit event
                        if (
                            self.exit_point is not None
                            and track_id not in self.exit_counted_ids
                            and math.dist(
                                foot,
                                tuple(self.exit_point)
                            ) <= GATE_RADIUS
                        ):

                            self.exit_counted_ids.add(
                                track_id
                            )

                            self.exit_count += 1

                            self.record_event(
                                track_id,
                                "Exit"
                            )

                    # Clear recommendation if slot becomes occupied
                    if (
                        self.recommended_slot is not None
                        and self.recommended_slot < len(states)
                        and states[self.recommended_slot]
                    ):
                        self.recommended_slot = None

                display = self.draw_frame(
                    frame,
                    vehicles,
                    states
                )

                success, encoded = cv2.imencode(
                    ".jpg",
                    display
                )

                if success:
                    with self.lock:
                        self.latest_frame = encoded.tobytes()

                time.sleep(0.01)

        except Exception as exc:
            self.error = str(exc)

            print(
                "Parking service error:",
                exc
            )

        finally:
            self.running = False

            if cap is not None:
                cap.release()

    def draw_frame(self, frame, vehicles, states):

        view = frame.copy()

        # Vehicle boxes without confidence scores
        for track_id, box, class_id in vehicles:

            x1, y1, x2, y2 = box

            cv2.rectangle(
                view,
                (x1, y1),
                (x2, y2),
                (255, 180, 0),
                2
            )

            name = {
                2: "Car",
                3: "Motorcycle",
                5: "Bus",
                7: "Truck"
            }.get(class_id, "Vehicle")

            suffix = (
                f" ID:{track_id}"
                if track_id >= 0
                else ""
            )

            cv2.putText(
                view,
                name + suffix,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 180, 0),
                1
            )

        # Slot status dots
        for i, slot in enumerate(self.slots):

            point = self.slot_center(slot)

            occupied = (
                states[i]
                if i < len(states)
                else False
            )

            color = (
                (0, 0, 255)
                if occupied
                else (0, 220, 0)
            )

            cv2.circle(
                view,
                point,
                9,
                color,
                -1
            )

            cv2.circle(
                view,
                point,
                11,
                (255, 255, 255),
                1
            )

            cv2.putText(
                view,
                str(i + 1),
                (point[0] + 12, point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1
            )

            if i == self.recommended_slot:

                cv2.circle(
                    view,
                    point,
                    16,
                    (0, 255, 255),
                    2
                )

        # Entry -> recommended slot -> Exit
        if self.recommended_slot is not None:

            index = self.recommended_slot

            if index < len(self.slots) and not states[index]:

                target = self.slot_center(
                    self.slots[index]
                )

                if self.entry_point is not None:

                    cv2.arrowedLine(
                        view,
                        tuple(self.entry_point),
                        target,
                        (255, 120, 0),
                        3,
                        tipLength=0.05
                    )

                if self.exit_point is not None:

                    cv2.arrowedLine(
                        view,
                        target,
                        tuple(self.exit_point),
                        (0, 220, 255),
                        3,
                        tipLength=0.05
                    )

        # Entry marker
        if self.entry_point is not None:

            cv2.drawMarker(
                view,
                tuple(self.entry_point),
                (255, 0, 0),
                cv2.MARKER_TILTED_CROSS,
                24,
                3
            )

        # Exit marker
        if self.exit_point is not None:

            cv2.drawMarker(
                view,
                tuple(self.exit_point),
                (0, 165, 255),
                cv2.MARKER_TILTED_CROSS,
                24,
                3
            )

        vacant = sum(
            not x for x in states
        )

        occupied = sum(states)

        cv2.putText(
            view,
            f"TOTAL: {len(self.slots)}  "
            f"VACANT: {vacant}  "
            f"OCCUPIED: {occupied}",
            (12, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2
        )

        cv2.putText(
            view,
            f"ENTRY: {self.entry_count}  "
            f"EXIT: {self.exit_count}  "
            f"INSIDE: {max(0, self.entry_count - self.exit_count)}",
            (12, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2
        )

        return view


parking_service = ParkingService()
