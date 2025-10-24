#!/usr/bin/env python3
"""
Improved Barcode Detector using Edge Detection (no OpenCV)
Works directly with JPEG images in main folder.
Output: One clean bounding box drawn around the barcode.
"""

import sys
import os
import numpy as np
from PIL import Image, ImageDraw, ImageOps

def load_image(path):
    img = Image.open(path).convert("RGB")
    return img

def to_grayscale_np(img):
    gray = ImageOps.grayscale(img)
    return np.array(gray, dtype=np.float32)

def horizontal_gradient(arr):
    # Detect vertical edges (bar patterns)
    grad = np.abs(np.diff(arr, axis=1))
    return grad

def column_strength_map(grad):
    # Sum edge strength along height → get per-column intensity
    return grad.mean(axis=0)

def find_main_region(col_strength, thresh_rel=0.4, merge_gap=30):
    # Threshold edges
    maxv = col_strength.max()
    thresh = maxv * thresh_rel
    mask = col_strength > thresh

    # Find continuous edge clusters
    regions = []
    start = None
    for i, val in enumerate(mask):
        if val and start is None:
            start = i
        elif not val and start is not None:
            end = i
            regions.append((start, end))
            start = None
    if start is not None:
        regions.append((start, len(mask)-1))

    # Merge close regions (fixes double-box issue)
    merged = []
    for r in regions:
        if not merged:
            merged.append(r)
        else:
            prev_start, prev_end = merged[-1]
            cur_start, cur_end = r
            if cur_start - prev_end <= merge_gap:
                merged[-1] = (prev_start, cur_end)
            else:
                merged.append(r)

    # Choose the largest merged region as main barcode
    if merged:
        main = max(merged, key=lambda r: r[1]-r[0])
        return main
    return None

def refine_vertical_bounds(arr, col_range, threshold=0.15):
    c1, c2 = col_range
    c1 = max(0, c1)
    c2 = min(arr.shape[1]-1, c2)
    region = arr[:, c1:c2+1]
    row_strength = region.mean(axis=1)
    maxr = row_strength.max()
    mask = row_strength > (maxr * threshold)

    start = None
    rows = []
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            end = i
            rows.append((start, end))
            start = None
    if start is not None:
        rows.append((start, len(mask)-1))

    if rows:
        top, bottom = min(rows)[0], max(rows)[1]
        return top, bottom
    else:
        return 0, arr.shape[0]-1

def draw_box(img, bbox, out_path):
    draw = ImageDraw.Draw(img)
    draw.rectangle(bbox, outline="red", width=4)
    img.save(out_path)
    print("✅ Saved output image:", out_path)

def detect_barcode(image_path):
    img = load_image(image_path)
    arr = to_grayscale_np(img)
    grad = horizontal_gradient(arr)
    col_strength = column_strength_map(grad)

    region = find_main_region(col_strength, thresh_rel=0.35, merge_gap=40)
    if region is None:
        print("❌ No barcode detected.")
        return

    c1, c2 = region
    top, bottom = refine_vertical_bounds(arr, (c1, c2), threshold=0.2)

    pad = 10
    bbox = (
        max(0, c1 - pad),
        max(0, top - pad),
        min(arr.shape[1]-1, c2 + pad),
        min(arr.shape[0]-1, bottom + pad)
    )

    base, ext = os.path.splitext(image_path)
    out_path = base + "_boxed.png"
    draw_box(img, bbox, out_path)

    print("Detected Barcode Box:", bbox)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python detect_barcode.py product1.jpeg")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print("❌ File not found:", image_path)
        sys.exit(1)

    detect_barcode(image_path)
