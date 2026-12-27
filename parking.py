"""
AI Smart Parking System for parking.mp4

Controls (click the OpenCV video window before using keys):
  P       Play / pause
  Mouse   While paused in SELECT mode: click two opposite corners per slot
  S       Save slots and start monitoring
  E       Select entry point (then click video)
  X       Select exit point (then click video)
  A       Driver assistant: recommend a vacant slot
  C       Clear all slots and start selection again
  R       Clear entry, exit and recommendation
  Mouse wheel  Zoom in/out around the cursor
  Q / Esc Quit

slots.json format: [[x1, y1, x2, y2], ...] in original video coordinates.

Note: Occupancy is a basic image-processing estimate, not trained AI detection.
Entry-to-all-vacant-slot and vacant-slot-to-exit arrows are visual straight-line guidance, not road-aware routing.
"""

import cv2
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
VIDEO = BASE / "parking.mp4"
SLOTS_FILE = BASE / "slots.json"
WINDOW = "AI Smart Parking System"

DISPLAY_WIDTH = 1100
OCCUPANCY_THRESHOLD = 0.12

if not VIDEO.is_file():
    raise SystemExit(
        f"Video file not found: {VIDEO}\n"
        "Put parking.mp4 in the same folder as parking.py."
    )

cap = cv2.VideoCapture(str(VIDEO))
if not cap.isOpened():
    raise SystemExit("OpenCV could not open parking.mp4.")

ok, first_frame = cap.read()
if not ok:
    cap.release()
    raise SystemExit("Could not read the first frame of parking.mp4.")

H, W = first_frame.shape[:2]
DISPLAY_SCALE = min(1.0, DISPLAY_WIDTH / W)
DW = max(1, int(W * DISPLAY_SCALE))
DH = max(1, int(H * DISPLAY_SCALE))

# Slot coordinates always remain in ORIGINAL video coordinates.
slots = []
if SLOTS_FILE.exists():
    try:
        loaded = json.loads(SLOTS_FILE.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            for item in loaded:
                if (isinstance(item, list) and len(item) == 4
                        and all(isinstance(v, (int, float)) for v in item)):
                    x1, y1, x2, y2 = map(int, item)
                    if 0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H:
                        slots.append([x1, y1, x2, y2])
        else:
            print("slots.json is not a list. Starting with no saved slots.")
    except (json.JSONDecodeError, OSError) as exc:
        print(f"Cannot load slots.json: {exc}. Starting with no saved slots.")

mode = "monitor" if slots else "select"
playing = True
frame = first_frame.copy()
select_points = []
entry_point = None
exit_point = None
target_slot = None
last_status = {}

# Zoom viewport, in original video coordinates.
zoom = 1.0
view_cx = W / 2.0
view_cy = H / 2.0
MIN_ZOOM = 1.0
MAX_ZOOM = 4.0


def viewport():
    """Return the visible crop in original frame coordinates."""
    vw = W / zoom
    vh = H / zoom
    left = max(0.0, min(W - vw, view_cx - vw / 2.0))
    top = max(0.0, min(H - vh, view_cy - vh / 2.0))
    return left, top, vw, vh


def display_to_original(x, y):
    left, top, vw, vh = viewport()
    ox = int(left + (x / DW) * vw)
    oy = int(top + (y / DH) * vh)
    return max(0, min(W - 1, ox)), max(0, min(H - 1, oy))


def original_to_display(point):
    left, top, vw, vh = viewport()
    x, y = point
    return (
        int((x - left) * DW / vw),
        int((y - top) * DH / vh)
    )


def save_slots():
    SLOTS_FILE.write_text(json.dumps(slots, indent=2), encoding="utf-8")
    print(f"Saved {len(slots)} parking spaces to {SLOTS_FILE}")


def mouse_callback(event, x, y, flags, userdata):
    global entry_point, exit_point, mode, target_slot
    global zoom, view_cx, view_cy

    if event == cv2.EVENT_MOUSEWHEEL:
        # Keep the original image point under the cursor fixed while zooming.
        before = display_to_original(x, y)
        if flags > 0:
            zoom = min(MAX_ZOOM, zoom * 1.25)
        else:
            zoom = max(MIN_ZOOM, zoom / 1.25)

        if zoom == MIN_ZOOM:
            view_cx, view_cy = W / 2.0, H / 2.0
        else:
            new_vw, new_vh = W / zoom, H / zoom
            view_cx = before[0] - (x / DW - 0.5) * new_vw
            view_cy = before[1] - (y / DH - 0.5) * new_vh
            view_cx = max(new_vw / 2, min(W - new_vw / 2, view_cx))
            view_cy = max(new_vh / 2, min(H - new_vh / 2, view_cy))
        return

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    point = display_to_original(x, y)

    if mode == "set_entry":
        entry_point = point
        mode = "monitor"
        print("Entry point selected.")
    elif mode == "set_exit":
        exit_point = point
        mode = "monitor"
        print("Exit point selected.")
    elif mode == "select" and not playing:
        select_points.append(point)
        if len(select_points) == 2:
            (ax, ay), (bx, by) = select_points
            x1, x2 = sorted((ax, bx))
            y1, y2 = sorted((ay, by))
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                slots.append([x1, y1, x2, y2])
                print(f"Marked parking space {len(slots)}.")
            else:
                print("Selection too small. Click two corners farther apart.")
            select_points.clear()


cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW, DW, DH)
cv2.setMouseCallback(WINDOW, mouse_callback)

fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps < 1 or fps > 120:
    fps = 25.0
frame_delay = max(1, int(1000 / fps))

print("Video started.")
if not slots:
    print("No valid saved slots. Press P to pause, mark each slot with two clicks, then press S.")
else:
    print(f"Loaded {len(slots)} saved parking spaces.")

while True:
    if playing:
        ok, next_frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, next_frame = cap.read()
        if ok:
            frame = next_frame

    left, top, vw, vh = viewport()
    x1c, y1c = int(left), int(top)
    x2c, y2c = min(W, int(left + vw)), min(H, int(top + vh))
    crop = frame[y1c:y2c, x1c:x2c]
    if crop.size == 0:
        crop = frame
    view = cv2.resize(crop, (DW, DH))

    vacant_ids = []
    occupied_ids = []

    for idx, (sx1, sy1, sx2, sy2) in enumerate(slots):
        roi = frame[sy1:sy2, sx1:sx2]
        if roi.size == 0:
            continue

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 160)
        edge_ratio = cv2.countNonZero(edges) / float(edges.size)
        occupied = edge_ratio >= OCCUPANCY_THRESHOLD

        center = ((sx1 + sx2) // 2, (sy1 + sy2) // 2)
        if occupied:
            occupied_ids.append(idx)
        else:
            vacant_ids.append(idx)

        p1 = original_to_display((sx1, sy1))
        p2 = original_to_display((sx2, sy2))
        pc = original_to_display(center)
        color = (0, 0, 255) if occupied else (0, 220, 0)

        # Show each parking space as a coloured DOT (no rectangle).
        # Green = vacant, red = occupied.
        cv2.circle(view, pc, 9, color, -1)
        cv2.circle(view, pc, 11, (255, 255, 255), 1)
        cv2.putText(view, str(idx + 1), (pc[0] + 12, pc[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Print a notification when a slot changes state.
    current_status = {i: (i in occupied_ids) for i in range(len(slots))}
    for i, status in current_status.items():
        if i in last_status and last_status[i] != status:
            label = "OCCUPIED" if status else "VACANT"
            print(f"Notification: Parking space {i + 1} is now {label}.")
    last_status = current_status

    # Navigation for EVERY currently vacant parking space:
    # ENTRY road point -> each vacant slot, and each vacant slot -> EXIT road point.
    # These are straight-line visual guides, not road-following paths.
    for slot_id in vacant_ids:
        sx1, sy1, sx2, sy2 = slots[slot_id]
        slot_center = original_to_display(((sx1 + sx2) // 2, (sy1 + sy2) // 2))

        if entry_point:
            cv2.arrowedLine(
                view, original_to_display(entry_point), slot_center,
                (255, 120, 0), 1, tipLength=0.06
            )
        if exit_point:
            cv2.arrowedLine(
                view, slot_center, original_to_display(exit_point),
                (0, 220, 255), 1, tipLength=0.06
            )

    # Driver assistant recommendation is highlighted with a thicker arrow.
    if target_slot is not None:
        if target_slot in occupied_ids or target_slot >= len(slots):
            target_slot = None
            print("Suggested space is no longer available. Press A for another suggestion.")
        else:
            sx1, sy1, sx2, sy2 = slots[target_slot]
            destination = original_to_display(((sx1 + sx2) // 2, (sy1 + sy2) // 2))
            if entry_point:
                cv2.arrowedLine(view, original_to_display(entry_point), destination,
                                (255, 120, 0), 3, tipLength=0.08)
            if exit_point:
                cv2.arrowedLine(view, destination, original_to_display(exit_point),
                                (0, 220, 255), 3, tipLength=0.08)
            cv2.putText(view, f"Recommended: Space {target_slot + 1}",
                        (12, DH - 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 255), 2)

    # Entry and exit markers.
    if entry_point:
        ep = original_to_display(entry_point)
        cv2.circle(view, ep, 8, (255, 120, 0), -1)
        cv2.putText(view, "ENTRY", (ep[0] + 8, ep[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 120, 0), 2)
    if exit_point:
        xp = original_to_display(exit_point)
        cv2.circle(view, xp, 8, (0, 220, 255), -1)
        cv2.putText(view, "EXIT", (xp[0] + 8, xp[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)

    # Preview first corner while selecting.
    for point in select_points:
        cv2.circle(view, original_to_display(point), 7, (0, 255, 255), -1)

    # Status header.
    cv2.rectangle(view, (0, 0), (DW, 86), (20, 20, 20), -1)
    cv2.putText(view,
                f"VACANT: {len(vacant_ids)}   OCCUPIED: {len(occupied_ids)}   TOTAL: {len(slots)}",
                (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    if mode == "select":
        instruction = "SELECT: P pause/play | paused: click 2 corners per space | S save"
    elif mode == "set_entry":
        instruction = "Click the ENTRY point on the video"
    elif mode == "set_exit":
        instruction = "Click the EXIT point on the video"
    else:
        instruction = "P play/pause | E entry | X exit | A assistant | C reselect | R reset | Q quit"

    cv2.putText(view, instruction[:120], (12, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.putText(view, f"ZOOM {zoom:.1f}x  (mouse wheel)",
                (max(10, DW - 235), DH - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    if not playing:
        cv2.putText(view, "PAUSED", (DW - 115, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    cv2.imshow(WINDOW, view)
    key = cv2.waitKey(frame_delay if playing else 30) & 0xFF

    if key in (ord("q"), 27):
        break
    elif key == ord("p"):
        playing = not playing
        if mode == "select" and playing:
            print("Video playing. Press P again to pause before selecting slots.")
        elif mode == "select":
            print("Paused. Zoom with mouse wheel, then click two opposite corners per parking space.")
    elif key == ord("s") and mode == "select":
        if not slots:
            print("No parking spaces selected. Pause and mark at least one space first.")
        else:
            save_slots()
            mode = "monitor"
            playing = True
            last_status = {}
    elif key == ord("e") and mode == "monitor":
        mode = "set_entry"
        print("Click the entry point in the video window.")
    elif key == ord("x") and mode == "monitor":
        mode = "set_exit"
        print("Click the exit point in the video window.")
    elif key == ord("a") and mode == "monitor":
        if vacant_ids:
            if entry_point:
                ex, ey = entry_point
                target_slot = min(
                    vacant_ids,
                    key=lambda i: (
                        ((slots[i][0] + slots[i][2]) // 2 - ex) ** 2
                        + ((slots[i][1] + slots[i][3]) // 2 - ey) ** 2
                    )
                )
            else:
                target_slot = vacant_ids[0]
            print(f"Driver assistant recommends parking space {target_slot + 1}.")
        else:
            target_slot = None
            print("Driver assistant: no vacant spaces detected.")
    elif key == ord("c"):
        slots.clear()
        select_points.clear()
        target_slot = None
        last_status.clear()
        mode = "select"
        playing = False
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame0 = cap.read()
        if ok:
            frame = frame0
        zoom = 1.0
        view_cx, view_cy = W / 2.0, H / 2.0
        print("Slots cleared. Video paused at first frame. Mark slots and press S.")
    elif key == ord("r"):
        entry_point = None
        exit_point = None
        target_slot = None
        if mode in ("set_entry", "set_exit"):
            mode = "monitor"
        print("Entry, exit and recommendation cleared.")

cap.release()
cv2.destroyAllWindows()
