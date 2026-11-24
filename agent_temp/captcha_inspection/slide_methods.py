"""Temporary offline comparison of simple slide matching features."""

import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.getcwd())
from captcha_solver.vision import locate_slide_piece


ROOT = "data/slide"
rows = list(csv.DictReader(open(os.path.join(ROOT, "labels.csv"), encoding="utf-8")))
methods = {name: [] for name in ("gray_ccorr", "edge_ccorr", "outline_ccorr", "chamfer")}
edge_details = []
color_details = []

for row in rows:
    bg = cv2.imread(os.path.join(ROOT, row["background_filename"]), cv2.IMREAD_COLOR)
    piece = cv2.imread(os.path.join(ROOT, row["piece_filename"]), cv2.IMREAD_UNCHANGED)
    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    y = int(row["piece_top"])
    target = int(row["target_x"])
    alpha = piece[:, :, 3]
    mask = np.where(alpha >= 128, 255, 0).astype(np.uint8)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
    mask3 = cv2.merge((mask, mask, mask))
    h, w = mask.shape

    piece_gray = cv2.cvtColor(piece[:, :, :3], cv2.COLOR_BGR2GRAY)
    gray_score = cv2.matchTemplate(gray, piece_gray, cv2.TM_CCORR_NORMED, mask=mask)
    methods["gray_ccorr"].append((target, int(cv2.minMaxLoc(gray_score[y:y + 1])[3][0]), max(0, target - w), min(gray_score.shape[1]-1, target+w)))

    bg_edge = cv2.Canny(gray, 40, 120)
    template_edge = cv2.Canny(mask, 50, 150)
    edge_score = cv2.matchTemplate(bg_edge, template_edge, cv2.TM_CCORR_NORMED)
    edge_row = edge_score[y:y + 1].copy()
    _, edge_best, _, edge_point = cv2.minMaxLoc(edge_row)
    edge_alt = edge_row.copy()
    edge_alt[:, max(0, edge_point[0] - w // 2):min(edge_alt.shape[1], edge_point[0] + w // 2 + 1)] = -1
    edge_alternate = max(0.0, float(cv2.minMaxLoc(edge_alt)[1]))
    edge_margin = max(0.0, float(edge_best) - edge_alternate)
    edge_confidence = 0.55 * float(edge_best) + 0.45 * min(1.0, edge_margin / 0.10)
    methods["edge_ccorr"].append((target, int(edge_point[0]), max(0, target-w), min(edge_score.shape[1]-1, target+w)))
    edge_details.append((target, int(edge_point[0]), float(edge_best), edge_alternate, edge_confidence))
    color_result = locate_slide_piece(bg, piece, piece_top=y)
    color_details.append((target, color_result.x, color_result.confidence))

    outline = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    outline_score = cv2.matchTemplate(bg_edge, outline, cv2.TM_CCORR_NORMED)
    methods["outline_ccorr"].append((target, int(cv2.minMaxLoc(outline_score[y:y + 1])[3][0]), max(0, target-w), min(outline_score.shape[1]-1, target+w)))

    # A chamfer score asks whether the expected piece boundary lands near image edges.
    dist = cv2.distanceTransform(255 - bg_edge, cv2.DIST_L2, 3)
    edge_points = np.argwhere(outline > 0)
    candidates = []
    for x in range(dist.shape[1] - w + 1):
        vals = dist[y + edge_points[:, 0], x + edge_points[:, 1]]
        candidates.append(float(np.mean(np.minimum(vals, 12.0))))
    methods["chamfer"].append((target, int(np.argmin(candidates)), max(0, target-w), min(len(candidates)-1, target+w)))

for name, values in methods.items():
    errors = np.asarray([abs(pred - target) for target, pred, _, _ in values], dtype=np.float32)
    close = [abs(pred - target) <= 3 for target, pred, _, _ in values]
    in_window = [lo <= pred <= hi for target, pred, lo, hi in values]
    print(name, "MAE", round(float(np.mean(errors)), 2), "±3px", round(float(np.mean(close)), 3), "preds", sum(in_window))

print("edge score/confidence mean", round(float(np.mean([v[2] for v in edge_details])), 3), round(float(np.mean([v[4] for v in edge_details])), 3))
for threshold in (0.4, 0.45, 0.5, 0.55, 0.6, 0.65):
    accepted = [v for v in edge_details if v[4] >= threshold]
    hit = sum(abs(v[1] - v[0]) <= 3 for v in accepted) / float(max(1, len(accepted)))
    print("edge confidence", threshold, "coverage", round(len(accepted) / len(edge_details), 3), "accepted ±3", round(hit, 3), len(accepted))
for threshold in (0.5, 0.55, 0.6, 0.65, 0.7):
    accepted = [v for v in color_details if v[2] >= threshold]
    hit = sum(abs(v[1] - v[0]) <= 3 for v in accepted) / float(max(1, len(accepted)))
    print("color confidence", threshold, "coverage", round(len(accepted) / len(color_details), 3), "accepted ±3", round(hit, 3), len(accepted))
for choose_color_margin in (-0.2, -0.1, 0.0, 0.1, 0.2):
    chosen = []
    for edge, color in zip(edge_details, color_details):
        chosen.append(color if color[2] > edge[4] + choose_color_margin else (edge[0], edge[1], edge[4]))
    err = [abs(v[1] - v[0]) for v in chosen]
    print("choose color if conf-edge >", choose_color_margin, "MAE", round(float(np.mean(err)), 2), "±3", round(float(np.mean(np.asarray(err) <= 3)), 3))
print("edge worst", sorted(edge_details, key=lambda v: abs(v[1] - v[0]), reverse=True)[:12])
