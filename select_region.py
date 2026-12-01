"""
Usage:
    python select_region.py res/output_orig.mp4                 # saves to regions.json
    python select_region.py res/output_orig.mp4 my_regions.json # saves to my_regions.json
    python heatmap.py regions.json

    left click  add point
    n           finish the current region and start a new one
    u           undo last point (or reopen the previous region if the current one is empty)
    c           clear the current region
    Enter / q   finish and print regions
"""
import json
import sys

import cv2

MAX_DISPLAY = 1200

path = sys.argv[1] if len(sys.argv) > 1 else "res/output_orig.mp4"
out_path = sys.argv[2] if len(sys.argv) > 2 else "regions.json"

if path.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
    cap = cv2.VideoCapture(path)
    ok, img = cap.read()
    cap.release()
    assert ok, f"Could not read a frame from {path}"
else:
    img = cv2.imread(path)
    assert img is not None, f"Could not read image {path}"

h, w = img.shape[:2]
scale = min(1.0, MAX_DISPLAY / max(h, w))
display = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1 else img.copy()

regions = []
points = []
COLORS = [(0, 255, 0), (255, 128, 0), (255, 0, 255), (0, 255, 255), (0, 128, 255), (255, 255, 0)]


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((int(x / scale), int(y / scale)))


def draw_region(canvas, region, color, closed, label):
    pts = [(int(px * scale), int(py * scale)) for px, py in region]
    for i, p in enumerate(pts):
        cv2.circle(canvas, p, 5, (0, 0, 255), -1)
        if i > 0:
            cv2.line(canvas, pts[i - 1], p, color, 2)
    if len(pts) > 2:
        cv2.line(canvas, pts[-1], pts[0], color, 2 if closed else 1)
    if pts:
        cv2.putText(canvas, label, pts[0], cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def redraw():
    canvas = display.copy()
    for i, region in enumerate(regions):
        draw_region(canvas, region, COLORS[i % len(COLORS)], True, f"R{i + 1}")
    draw_region(canvas, points, COLORS[len(regions) % len(COLORS)], False, f"R{len(regions) + 1}")
    cv2.imshow(WINDOW, canvas)


WINDOW = "select regions (n = next region, Enter/q = done, u = undo, c = clear)"
cv2.namedWindow(WINDOW)
cv2.setMouseCallback(WINDOW, on_mouse)

while True:
    redraw()
    key = cv2.waitKey(20) & 0xFF
    if key in (13, ord("q")):
        break
    if key == ord("n") and len(points) >= 2:
        regions.append(points)
        points = []
    if key == ord("u"):
        if points:
            points.pop()
        elif regions:
            points = regions.pop()
    if key == ord("c"):
        points.clear()

cv2.destroyAllWindows()
cv2.waitKey(1)

if len(points) >= 2:
    regions.append(points)

named = []
for i, r in enumerate(regions):
    name = input(f"Name for region R{i + 1} (Enter = R{i + 1}): ").strip() or f"R{i + 1}"
    named.append({"name": name, "points": [list(p) for p in r]})

with open(out_path, "w") as f:
    json.dump(named, f, indent=2)
print(f"Saved {len(regions)} region(s) to {out_path}")
