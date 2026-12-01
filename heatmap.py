"""
    heatmap_output.mp4  annotated video (heatmap + regions with live counts)
    heatmap_output.png  final image: last frame + heatmap + labelled regions

    python heatmap.py
    python heatmap.py regions.json
    python heatmap.py regions.json --imgsz 1280
    python heatmap.py regions.json -o campus      # -> campus.mp4 + campus.png
"""
import argparse
import json
import os
import shutil
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from ultralytics import solutions

parser = argparse.ArgumentParser()
parser.add_argument("regions", nargs="?", help="regions JSON file from select_region.py (optional)")
parser.add_argument("--video", default="res/output_orig.mp4", help="input video")
parser.add_argument("--imgsz", type=int, default=1280,
                    help="inference size; the default 640 downsizes the frame and misses small/far people")
parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu",
                    help="mps = Apple GPU (~7x faster than cpu on this Mac)")
parser.add_argument("-o", "--output", default="heatmap_output", help="output name, without extension")
parser.add_argument("--min-move", type=float, default=0.25,
                    help="a person only adds heat again after moving this fraction of their box height "
                         "(stops someone standing still from absorbing all the heat; 0 = original behaviour)")
args = parser.parse_args()

VIDEO_PATH = args.output + ".mp4"
IMAGE_PATH = args.output + ".png"
TMP_PATH = args.output + "_tmp.avi"

cap = cv2.VideoCapture(args.video)
assert cap.isOpened(), "Error reading video file"

w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
video_writer = cv2.VideoWriter(TMP_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

regions = []
if args.regions:
    with open(args.regions) as f:
        raw = json.load(f)
    for i, r in enumerate(raw):
        if isinstance(r, dict):
            regions.append({"name": r.get("name") or f"R{i + 1}", "points": r["points"]})
        else:
            regions.append({"name": f"R{i + 1}", "points": r})
    print(f"Loaded {len(regions)} region(s) from {args.regions}")
else:
    print("No regions file given, producing a plain heatmap (usage: python heatmap.py regions.json)")

COLORS = [(0, 255, 0), (255, 128, 0), (255, 0, 255), (0, 255, 255), (0, 128, 255), (255, 255, 0)]
polygons = [np.array(r["points"], dtype=np.int32) for r in regions]
seen_ids = [set() for _ in regions]  # unique track IDs that have ever been inside each region

class MovingHeatmap(solutions.Heatmap):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.last_stamp = {}  # track_id -> (x, y) where it last added heat

    def process(self, im0):
        if not self.initialized:
            self.heatmap = np.zeros(im0.shape[:2], dtype=np.float32)
            self.initialized = True

        self.extract_tracks(im0)
        plot_im = im0.copy()

        for box, track_id in zip(self.boxes, self.track_ids):
            x1, y1, x2, y2 = map(float, box)
            foot = np.array([(x1 + x2) / 2, y2])
            prev = self.last_stamp.get(int(track_id))
            if prev is None or np.linalg.norm(foot - prev) >= args.min_move * (y2 - y1):
                self.heatmap_effect(box)
                self.last_stamp[int(track_id)] = foot

        if self.heatmap.any():
            normalized = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            colored = cv2.applyColorMap(normalized, self.colormap)
            plot_im = cv2.addWeighted(plot_im, 0.5, colored, 0.5, 0)

        self.display_output(plot_im)
        return SimpleNamespace(plot_im=plot_im)


heatmap = MovingHeatmap(
    show=True,  
    model="res/yolov8m.pt",  
    colormap=cv2.COLORMAP_HOT,  
    classes=[0, 1],
    imgsz=args.imgsz,
    device=args.device,
)

last_frame = None
while cap.isOpened():
    success, im0 = cap.read()
    if not success:
        print("Video frame is empty or processing is complete.")
        break

    last_frame = im0.copy()
    frame = heatmap(im0).plot_im

    for i, poly in enumerate(polygons):
        color = COLORS[i % len(COLORS)]
        inside_now = 0
        for box, track_id in zip(heatmap.boxes, heatmap.track_ids):
            x1, y1, x2, y2 = map(float, box)
            foot = ((x1 + x2) / 2, y2)
            if cv2.pointPolygonTest(poly, foot, False) >= 0:
                inside_now += 1
                seen_ids[i].add(int(track_id))

        cv2.polylines(frame, [poly], isClosed=True, color=color, thickness=2)
        x, y = poly[0]
        cv2.putText(frame, f"{regions[i]['name']}: now {inside_now} | total {len(seen_ids[i])}",
                    (int(x), int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    video_writer.write(frame)

cap.release()
video_writer.release()
cv2.destroyAllWindows()

if shutil.which("ffmpeg"):
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", TMP_PATH,
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", VIDEO_PATH],
        check=True,
    )
    os.remove(TMP_PATH)
    print(f"Saved {VIDEO_PATH}")
else:
    print(f"ffmpeg not found, video left as {TMP_PATH}")

image = last_frame.copy()
if heatmap.heatmap is not None and heatmap.heatmap.any():
    normalized = cv2.normalize(heatmap.heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_HOT)
    alpha = np.clip(normalized.astype(np.float32) / 255 * 3, 0, 0.7)[..., None]
    image = (image * (1 - alpha) + colored * alpha).astype(np.uint8)

font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = w / 1600  # ~1.2 for a 1920-wide video
thickness = max(2, int(w / 600))

fill = image.copy()
for i, poly in enumerate(polygons):
    cv2.fillPoly(fill, [poly], COLORS[i % len(COLORS)])
image = cv2.addWeighted(fill, 0.15, image, 0.85, 0)

for i, (poly, region) in enumerate(zip(polygons, regions)):
    color = COLORS[i % len(COLORS)]
    cv2.polylines(image, [poly], isClosed=True, color=color, thickness=thickness)

    label = f"{region['name']}: {len(seen_ids[i])}"
    m = cv2.moments(poly)
    if m["m00"]:
        cx, cy = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
    else:
        cx, cy = map(int, poly.mean(axis=0))
    (tw, th), base = cv2.getTextSize(label, font, font_scale, thickness)
    x = int(np.clip(cx - tw / 2, 8, w - tw - 8))
    y = int(np.clip(cy + th / 2, th + 8, h - base - 8))
    pad = 8
    cv2.rectangle(image, (x - pad, y - th - pad), (x + tw + pad, y + base + pad), (0, 0, 0), -1)
    cv2.rectangle(image, (x - pad, y - th - pad), (x + tw + pad, y + base + pad), color, 2)
    cv2.putText(image, label, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

cv2.imwrite(IMAGE_PATH, image)
print(f"Saved {IMAGE_PATH}")

for region, ids in zip(regions, seen_ids):
    print(f"{region['name']}: {len(ids)} unique objects entered")
