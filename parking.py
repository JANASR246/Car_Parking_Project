
import cv2
import json
import math
from pathlib import Path
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
VIDEO = BASE / "parking.mp4"
SLOTS_FILE = BASE / "slots.json"
POINTS_FILE = BASE / "entry_exit.json"

MODEL = "yolov8n.pt"
WINDOW = "YOLO Smart Parking"

# Vehicle classes: car, motorcycle, bus, truck
VEHICLE_CLASSES = [2, 3, 5, 7]

# Tune this threshold for your video
YOLO_CONF = 0.25
SLOT_OVERLAP_THRESHOLD = 0.20

slots = []
entry = None
exit_point = None
recommended = None
slot_states = []

# Entry/exit car counters (unique YOLO tracking IDs)
entry_count = 0
exit_count = 0
entry_counted_ids = set()
exit_counted_ids = set()
GATE_RADIUS = 55  # pixels around the saved entry/exit points

zoom = 1.0
view_x = 0.0
view_y = 0.0
width = height = 0

paused = False
mode = "normal"
first_corner = None
dragging = False
last_mouse = None
current_frame = None


def load_data():
    global slots, entry, exit_point

    if SLOTS_FILE.exists():
        try:
            data = json.loads(SLOTS_FILE.read_text())
            slots = [
                list(map(int, s)) for s in data
                if isinstance(s, list) and len(s) == 4
            ]
        except Exception as e:
            print("Slot loading error:", e)
            slots = []

    if POINTS_FILE.exists():
        try:
            data = json.loads(POINTS_FILE.read_text())
            entry = data.get("entry")
            exit_point = data.get("exit")
        except Exception:
            entry = exit_point = None


def save_slots():
    SLOTS_FILE.write_text(json.dumps(slots, indent=2))
    print("Parking slots saved:", len(slots))


def save_points():
    POINTS_FILE.write_text(json.dumps({
        "entry": entry,
        "exit": exit_point
    }, indent=2))
    print("Entry and exit saved.")


def clamp_view():
    global view_x, view_y
    view_x = max(0, min(view_x, width - width / zoom))
    view_y = max(0, min(view_y, height - height / zoom))


def screen_to_video(x, y):
    return (
        int(view_x + x / zoom),
        int(view_y + y / zoom)
    )


def video_to_screen(point):
    return (
        int((point[0] - view_x) * zoom),
        int((point[1] - view_y) * zoom)
    )


def zoom_at(x, y, factor):
    global zoom, view_x, view_y

    old = zoom
    zoom = max(1.0, min(5.0, zoom * factor))

    anchor_x = view_x + x / old
    anchor_y = view_y + y / old

    view_x = anchor_x - x / zoom
    view_y = anchor_y - y / zoom
    clamp_view()


def get_overlap(vehicle, slot):
    """Return overlap ratios relative to the vehicle and the slot."""
    vx1, vy1, vx2, vy2 = vehicle
    sx1, sy1, sx2, sy2 = slot

    ix1 = max(vx1, sx1)
    iy1 = max(vy1, sy1)
    ix2 = min(vx2, sx2)
    iy2 = min(vy2, sy2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0, 0.0

    intersection = (ix2 - ix1) * (iy2 - iy1)
    vehicle_area = max(1, (vx2 - vx1) * (vy2 - vy1))
    slot_area = max(1, (sx2 - sx1) * (sy2 - sy1))

    return intersection / vehicle_area, intersection / slot_area


def detect_vehicles(model, frame):
    result = model.predict(
        frame,
        classes=VEHICLE_CLASSES,
        conf=YOLO_CONF,
        verbose=False
    )[0]

    vehicles = []

    if result.boxes is not None:
        for box in result.boxes:
            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )
            class_id = int(box.cls[0])

            vehicles.append((x1, y1, x2, y2, class_id))

    return vehicles



def update_entry_exit_counts(model, frame):
    """Count each tracked car once when it reaches the entry/exit point."""
    global entry_count, exit_count

    if entry is None and exit_point is None:
        return

    result = model.track(
        frame,
        persist=True,
        classes=[2],  # count cars only
        conf=YOLO_CONF,
        tracker="bytetrack.yaml",
        verbose=False
    )[0]

    if result.boxes is None or result.boxes.id is None:
        return

    ids = result.boxes.id.int().cpu().tolist()
    boxes = result.boxes.xyxy.int().cpu().tolist()

    for track_id, (x1, y1, x2, y2) in zip(ids, boxes):
        # Bottom-centre approximates where the car touches the road.
        center = ((x1 + x2) // 2, y2)

        if entry is not None and track_id not in entry_counted_ids:
            if math.dist(center, tuple(entry)) <= GATE_RADIUS:
                entry_counted_ids.add(track_id)
                entry_count += 1
                print(f"ENTRY car counted. Total entry: {entry_count}")

        if exit_point is not None and track_id not in exit_counted_ids:
            if math.dist(center, tuple(exit_point)) <= GATE_RADIUS:
                exit_counted_ids.add(track_id)
                exit_count += 1
                print(f"EXIT car counted. Total exit: {exit_count}")


def check_slots(vehicles):
    """
    Match detected vehicles to parking slots.

    For elevated/angled camera views, the bottom-centre of a YOLO box
    can be a better estimate of the vehicle's ground position than its
    geometric centre. The overlap fallback catches vehicles whose
    detection box is larger or shifted.
    """
    states = []

    for slot in slots:
        sx1, sy1, sx2, sy2 = slot
        slot_w = max(1, sx2 - sx1)
        slot_h = max(1, sy2 - sy1)

        occupied = False

        for vehicle in vehicles:
            vx1, vy1, vx2, vy2 = vehicle[:4]

            # Test the centre and bottom-centre of the detected vehicle.
            center_x = (vx1 + vx2) / 2.0
            center_y = (vy1 + vy2) / 2.0
            bottom_y = vy2 - 0.15 * max(1, vy2 - vy1)

            center_inside = (
                sx1 <= center_x <= sx2 and
                sy1 <= center_y <= sy2
            )
            bottom_center_inside = (
                sx1 <= center_x <= sx2 and
                sy1 <= bottom_y <= sy2
            )

            vehicle_overlap, slot_overlap = get_overlap(
                (vx1, vy1, vx2, vy2), slot
            )

            # Require meaningful overlap with the slot as well as
            # a meaningful fraction of the detected vehicle.
            overlap_match = (
                vehicle_overlap >= 0.30 and
                slot_overlap >= 0.12
            )

            if center_inside or bottom_center_inside or overlap_match:
                occupied = True
                break

        states.append(occupied)

    return states


def slot_center(slot):
    x1, y1, x2, y2 = slot
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def render(frame, vehicles):
    # Crop and zoom the original video frame.
    x0, y0 = int(view_x), int(view_y)
    crop_w = max(1, int(width / zoom))
    crop_h = max(1, int(height / zoom))

    crop = frame[
        y0:min(height, y0 + crop_h),
        x0:min(width, x0 + crop_w)
    ]

    view = cv2.resize(crop, (width, height))

    # Draw vehicle boxes without confidence scores.
    for x1, y1, x2, y2, class_id in vehicles:
        p1 = video_to_screen((x1, y1))
        p2 = video_to_screen((x2, y2))

        if class_id == 2:
            name = "Car"
        elif class_id == 3:
            name = "Motorcycle"
        elif class_id == 5:
            name = "Bus"
        else:
            name = "Truck"

        cv2.rectangle(view, p1, p2, (255, 180, 0), 2)
        cv2.putText(
            view, name, (p1[0], max(20, p1[1] - 7)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (255, 180, 0), 2
        )

    # Draw one navigation route only.
    if recommended is not None and recommended < len(slots):
        if not slot_states[recommended]:
            target = slot_center(slots[recommended])

            if entry is not None:
                cv2.arrowedLine(
                    view,
                    video_to_screen(entry),
                    video_to_screen(target),
                    (255, 100, 0), 3,
                    tipLength=0.04
                )

            if exit_point is not None:
                cv2.line(
                    view,
                    video_to_screen(target),
                    video_to_screen(exit_point),
                    (0, 220, 255), 3
                )

    # Draw slot dots.
    for i, slot in enumerate(slots):
        p = video_to_screen(slot_center(slot))

        if not (0 <= p[0] < width and 0 <= p[1] < height):
            continue

        occupied = slot_states[i]
        color = (0, 0, 255) if occupied else (0, 220, 0)

        cv2.circle(view, p, 9, color, -1)
        cv2.circle(view, p, 11, (255, 255, 255), 1)

        if i == recommended:
            cv2.circle(view, p, 16, (0, 255, 255), 2)

        cv2.putText(
            view, str(i + 1),
            (p[0] + 12, p[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            color, 2
        )

    # Entry and exit markers.
    if entry is not None:
        p = video_to_screen(entry)
        cv2.drawMarker(
            view, p, (255, 0, 0),
            cv2.MARKER_TILTED_CROSS, 24, 3
        )
        cv2.putText(view, "ENTRY", (p[0] + 12, p[1] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    if exit_point is not None:
        p = video_to_screen(exit_point)
        cv2.drawMarker(
            view, p, (0, 165, 255),
            cv2.MARKER_TILTED_CROSS, 24, 3
        )
        cv2.putText(view, "EXIT", (p[0] + 12, p[1] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

    vacant = slot_states.count(False)
    occupied = slot_states.count(True)

    inside_count = max(0, entry_count - exit_count)
    lines = [
        f"Total: {len(slots)} | Vacant: {vacant} | Occupied: {occupied}",
        f"Entry Cars: {entry_count} | Exit Cars: {exit_count} | Inside: {inside_count}",
        f"Zoom: {zoom:.1f}x | Mode: {mode.upper()}",
        "P: Pause | C: Mark slots | S: Save | E: Entry | X: Exit",
        "A: Recommend | R: Reset recommendation | Q: Quit",
        "Counts use tracked cars near ENTRY/EXIT markers",
        "Mouse wheel: Zoom | Right drag: Pan"
    ]

    for i, line in enumerate(lines):
        cv2.putText(
            view, line, (12, 25 + i * 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (255, 255, 255), 2
        )

    return view


def mouse_callback(event, x, y, flags, param):
    global entry, exit_point, first_corner
    global dragging, last_mouse, view_x, view_y

    if event == cv2.EVENT_MOUSEWHEEL:
        zoom_at(x, y, 1.2 if flags > 0 else 1 / 1.2)

    elif event == cv2.EVENT_RBUTTONDOWN:
        dragging = True
        last_mouse = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and dragging:
        dx = x - last_mouse[0]
        dy = y - last_mouse[1]

        view_x -= dx / zoom
        view_y -= dy / zoom
        last_mouse = (x, y)
        clamp_view()

    elif event == cv2.EVENT_RBUTTONUP:
        dragging = False
        last_mouse = None

    elif event == cv2.EVENT_LBUTTONDOWN:
        point = screen_to_video(x, y)

        if mode == "entry":
            entry = point
            save_points()
            set_mode("normal")
            print("Common entry marked:", entry)

        elif mode == "exit":
            exit_point = point
            save_points()
            set_mode("normal")
            print("Common exit marked:", exit_point)

        elif mode == "mark_slots":
            if first_corner is None:
                first_corner = point
                print("First corner selected.")
            else:
                x1, y1 = first_corner
                x2, y2 = point

                if abs(x2 - x1) >= 3 and abs(y2 - y1) >= 3:
                    slots.append([
                        min(x1, x2), min(y1, y2),
                        max(x1, x2), max(y1, y2)
                    ])
                    print("Slot marked:", len(slots))

                first_corner = None


def set_mode(value):
    global mode, first_corner
    mode = value
    first_corner = None


def main():
    global width, height, paused, current_frame
    global slot_states, recommended

    if not VIDEO.exists():
        print("parking.mp4 not found.")
        return

    if not SLOTS_FILE.exists():
        print("slots.json not found.")
        return

    print("Loading YOLO model...")
    model = YOLO(MODEL)

    load_data()

    cap = cv2.VideoCapture(str(VIDEO))

    if not cap.isOpened():
        print("Cannot open parking.mp4.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Warn if saved slot coordinates are outside this video's frame.
    invalid_slots = [
        i + 1 for i, (x1, y1, x2, y2) in enumerate(slots)
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height
    ]
    if invalid_slots:
        print("\\nWARNING: Some parking slots are outside the video frame.")
        print("Video resolution:", width, "x", height)
        print("Invalid slot numbers:", invalid_slots)
        print("Press C to remark slots for this video, then S to save.\\n")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, min(width, 1280), min(height, 800))
    cv2.setMouseCallback(WINDOW, mouse_callback)

    print("Loaded parking slots:", len(slots))

    last_states = None
    vehicles = []
    state_history = []
    HISTORY_LENGTH = 9

    while True:
        if not paused:
            ok, frame = cap.read()

            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            current_frame = frame.copy()

            vehicles = detect_vehicles(model, current_frame)
            update_entry_exit_counts(model, current_frame)
            raw_states = check_slots(vehicles)

            # Keep the last few frames and use a majority vote per slot.
            state_history.append(raw_states)
            if len(state_history) > HISTORY_LENGTH:
                state_history.pop(0)

            if raw_states:
                # Require repeated evidence before changing a slot to vacant.
                # This reduces brief missed detections while a car is parked.
                required_votes = max(2, int(len(state_history) * 0.45))
                slot_states = [
                    sum(history[i] for history in state_history) >= required_votes
                    for i in range(len(raw_states))
                ]
            else:
                slot_states = []

            if last_states is not None:
                for i, state in enumerate(slot_states):
                    if i < len(last_states) and state != last_states[i]:
                        print(
                            f"Slot {i + 1}: "
                            f"{'OCCUPIED' if state else 'VACANT'}"
                        )

            last_states = slot_states.copy()

        if current_frame is not None:
            cv2.imshow(WINDOW, render(current_frame, vehicles))

        key = cv2.waitKey(30 if not paused else 50) & 0xFF

        if key in (ord("q"), 27):
            break

        elif key == ord("p"):
            paused = not paused

        elif key == ord("c"):
            paused = True
            slots.clear()
            recommended = None
            set_mode("mark_slots")
            print("Mark slots using two opposite corners.")

        elif key == ord("s"):
            save_slots()
            set_mode("normal")

        elif key == ord("e"):
            paused = True
            set_mode("entry")
            print("Click common road entry point.")

        elif key == ord("x"):
            paused = True
            set_mode("exit")
            print("Click common road exit point.")

        elif key == ord("a"):
            available = [
                i for i, state in enumerate(slot_states)
                if not state
            ]

            if available:
                if entry is not None:
                    recommended = min(
                        available,
                        key=lambda i: math.dist(
                            entry, slot_center(slots[i])
                        )
                    )
                else:
                    recommended = available[0]

                print("Recommended slot:", recommended + 1)
            else:
                recommended = None
                print("No vacant slot detected.")

        elif key == ord("r"):
            recommended = None

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
