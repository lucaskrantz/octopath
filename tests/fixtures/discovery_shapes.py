"""Two simple pixel rules for the labeled synthetic discovery fixture only."""

import json
import sys

import cv2
import numpy as np


def classify(image, mode):
    b, g, r = cv2.split(image.astype(np.int16))
    if ((g > 180) & (b > 180) & (r < 80)).sum() > 200:
        return "overlay_obscured", "cyan graphic covers center"
    mask = (r - g > (75 if mode == "strict" else 30)).astype(np.uint8)
    _, _, width, height = cv2.boundingRect(mask)
    if not width:
        return "empty_candidate", "no contrasting silhouette"
    if height > width * 1.6:
        return "other_cephalopod", "elongated pointed silhouette"
    if height < 55:
        return "uncertain", "only a narrow strip visible"
    if mode == "sensitive" and float((r - g)[mask > 0].mean()) < 80:
        return "camouflaged", "faint silhouette against background"
    return "confirmed", "rounded silhouette with spreading arms"


if __name__ == "__main__":
    task = json.load(sys.stdin)
    sheet = cv2.imread(task["sheet"])
    spans = []
    for i in range(len(task["tiles"])):
        y, x = divmod(i, 4)
        crop = sheet[y * 242 : y * 242 + 216, x * 384 : (x + 1) * 384]
        label, reason = classify(crop, sys.argv[1])
        spans.append(
            dict(first=i, last=i, label=label, reason=reason, overlay=label == "overlay_obscured")
        )
    print(json.dumps(dict(job=task["job"], sheet_sha256=task["sheet_sha256"], spans=spans)))
