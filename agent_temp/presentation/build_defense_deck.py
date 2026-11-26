"""Render the local CAPTCHA experiment defense deck and package it as PPTX.

The deck is rendered at 1920x1080 per slide using Matplotlib, then packaged as
a standards-based PowerPoint file with one high-resolution PNG per slide.
"""

import csv
import html
import json
import math
import os
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/verifycode-matplotlib-cache")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RENDER_DIR = HERE / "rendered"
CHART_DIR = HERE / "charts"
PPTX_PATH = ROOT / "presentation.pptx"
METRICS_PATH = HERE / "experiment_metrics.json"
FONT_PATH = "/System/Library/Fonts/Hiragino Sans GB.ttc"
CN = FontProperties(fname=FONT_PATH)

W, H, DPI = 16.0, 9.0, 120
EMU_PER_INCH = 914400
# Standard PowerPoint widescreen size; artwork itself is rendered at 1920x1080.
SLIDE_CX = 12192000
SLIDE_CY = 6858000

COLORS = {
    "navy": "#10263D",
    "navy2": "#193B5A",
    "blue": "#3478B8",
    "teal": "#1A9B8A",
    "orange": "#E69B35",
    "coral": "#D9605A",
    "green": "#31866D",
    "ink": "#1D2B3A",
    "muted": "#627386",
    "light": "#F3F6F8",
    "line": "#DCE4EA",
    "panel": "#FFFFFF",
    "pale_blue": "#EAF2F9",
    "pale_teal": "#E7F4F1",
    "pale_orange": "#FBF2E3",
    "pale_coral": "#F9ECEB",
}

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.facecolor"] = "white"


def text_field(row, key, default=""):
    value = row.get(key, default)
    return value.strip() if isinstance(value, str) else value


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def rgba_to_rgb(image):
    if image is None:
        return None
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class SlideCanvas:
    def __init__(self, number, title=None, section="实验汇报", dark=False):
        self.number = number
        self.dark = dark
        self.bg = COLORS["navy"] if dark else COLORS["light"]
        self.ink = "#F6F8FB" if dark else COLORS["ink"]
        self.muted = "#B7C8D8" if dark else COLORS["muted"]
        self.fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=self.bg)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.axis("off")
        self.ax.set_facecolor(self.bg)
        self.fig.subplots_adjust(0, 0, 1, 1)
        if not dark:
            self.ax.add_patch(Rectangle((0, H - 0.12), W, 0.12, color=COLORS["teal"], lw=0))
            self.txt(0.68, 0.43, section.upper(), 10, COLORS["teal"], weight="bold")
            if title:
                self.txt(0.68, 0.78, title, 27, COLORS["navy"], weight="bold")
            self.ax.plot([0.68, 15.32], [H - 1.47, H - 1.47], color=COLORS["line"], lw=1.1)
            self.ax.plot([0.68, 15.32], [0.48, 0.48], color=COLORS["line"], lw=0.8)
            self.txt(0.68, 8.64, "智验通本地平台实验  ·  OpenCV × CNN × Selenium", 9, COLORS["muted"])
            self.txt(15.32, 8.64, "{:02d} / 12".format(number), 9, COLORS["muted"], ha="right")

    def txt(self, x, y_top, value, size=16, color=None, weight="normal", ha="left", va="top", **kwargs):
        return self.ax.text(
            x,
            H - y_top,
            str(value),
            fontproperties=CN,
            fontsize=size,
            fontweight=weight,
            color=color or self.ink,
            ha=ha,
            va=va,
            linespacing=1.35,
            **kwargs
        )

    def box(self, x, y_top, width, height, face, edge=None, radius=0.16, lw=1.0, alpha=1.0):
        patch = FancyBboxPatch(
            (x, H - y_top - height),
            width,
            height,
            boxstyle="round,pad=0.018,rounding_size={}".format(radius),
            facecolor=face,
            edgecolor=edge or face,
            linewidth=lw,
            alpha=alpha,
        )
        self.ax.add_patch(patch)
        return patch

    def line(self, x1, y1, x2, y2, color=None, lw=1.8, style="-"):
        self.ax.plot([x1, x2], [H - y1, H - y2], color=color or COLORS["line"], lw=lw, ls=style)

    def arrow(self, x1, y1, x2, y2, color=None, lw=2.0, scale=14):
        arrow = FancyArrowPatch(
            (x1, H - y1),
            (x2, H - y2),
            arrowstyle="-|>",
            mutation_scale=scale,
            linewidth=lw,
            color=color or COLORS["teal"],
        )
        self.ax.add_patch(arrow)

    def circle(self, x, y_top, radius, face, edge=None, lw=1.0):
        circle = Circle(
            (x, H - y_top), radius, facecolor=face, edgecolor=edge or face, linewidth=lw
        )
        self.ax.add_patch(circle)
        return circle

    def image(self, image, x, y_top, width, height, border="#FFFFFF", lw=1.2, cmap=None):
        if isinstance(image, (str, Path)):
            image = plt.imread(str(image))
        axes = self.fig.add_axes(
            [x / W, 1.0 - (y_top + height) / H, width / W, height / H],
            facecolor="white",
        )
        axes.imshow(image, cmap=cmap, aspect="auto")
        axes.axis("off")
        self.ax.add_patch(
            FancyBboxPatch(
                (x, H - y_top - height),
                width,
                height,
                boxstyle="round,pad=0.0,rounding_size=0.10",
                facecolor="none",
                edgecolor=border,
                linewidth=lw,
                zorder=10,
            )
        )
        return axes

    def chart_axes(self, x, y_top, width, height, face="#FFFFFF"):
        axes = self.fig.add_axes(
            [x / W, 1.0 - (y_top + height) / H, width / W, height / H],
            facecolor=face,
        )
        axes.tick_params(colors=COLORS["muted"], labelsize=10, length=0, pad=6)
        for label in axes.get_xticklabels() + axes.get_yticklabels():
            label.set_fontproperties(CN)
        for spine in axes.spines.values():
            spine.set_visible(False)
        axes.set_axisbelow(True)
        return axes

    def save(self, path):
        self.fig.savefig(path, dpi=DPI, facecolor=self.bg)
        plt.close(self.fig)


def add_metric_card(slide, x, y, w, h, value, label, color, note=None):
    slide.box(x, y, w, h, "#FFFFFF", edge=COLORS["line"], radius=0.14, lw=0.9)
    slide.box(x, y, 0.10, h, color, edge=color, radius=0.05, lw=0)
    slide.txt(x + 0.30, y + 0.22, value, 28, color, weight="bold")
    slide.txt(x + 0.30, y + 0.72, label, 13, COLORS["ink"], weight="bold")
    if note:
        slide.txt(x + 0.30, y + h - 0.22, note, 10, COLORS["muted"], va="bottom")


def setup_plot(ax, x_grid=True):
    ax.grid(axis="x" if x_grid else "y", color="#E7EDF1", linewidth=0.9)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=COLORS["muted"], labelsize=10, length=0, pad=5)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(CN)


def panel_label(slide, x, y, label, color=COLORS["teal"]):
    slide.txt(x, y, label, 11, color, weight="bold")


def draw_arrow_chain(slide, xs, y, labels, widths, colors):
    for index, (x, label, width, color) in enumerate(zip(xs, labels, widths, colors)):
        slide.box(x, y, width, 1.14, "#FFFFFF", edge=COLORS["line"], radius=0.13, lw=1)
        slide.circle(x + 0.28, y + 0.33, 0.12, color)
        slide.txt(x + 0.52, y + 0.23, label, 13, COLORS["ink"], weight="bold")
        if index < len(xs) - 1:
            slide.arrow(x + width + 0.03, y + 0.57, xs[index + 1] - 0.05, y + 0.57, color=COLORS["teal"])


def load_slide_example():
    labels = read_csv(ROOT / "data/slide/labels.csv")
    eval_rows = read_csv(HERE / "slide_eval.csv")
    ranked = [
        row
        for row in eval_rows
        if row["split"] == "holdout"
        and int(row["error_px"]) <= 1
        and float(row["confidence"]) >= 0.60
    ]
    chosen = ranked[0]
    label = next(row for row in labels if row["background_filename"] == chosen["background_filename"])
    bg_path = ROOT / "data/slide" / label["background_filename"]
    piece_path = ROOT / "data/slide" / label["piece_filename"]
    background = cv2.imread(str(bg_path), cv2.IMREAD_COLOR)
    piece = cv2.imread(str(piece_path), cv2.IMREAD_UNCHANGED)
    x = int(chosen["predicted_x"])
    y = int(label["piece_top"])
    h, w = piece.shape[:2]
    canvas = background.copy()
    roi = canvas[y : y + h, x : x + w]
    if piece.shape[2] == 4:
        alpha = piece[:, :, 3:4].astype(np.float32) / 255.0
        roi[:] = (piece[:, :, :3] * alpha + roi * (1.0 - alpha)).astype(np.uint8)
    else:
        roi[:] = piece[:, :, :3]
    edges = cv2.Canny(cv2.cvtColor(background, cv2.COLOR_BGR2GRAY), 40, 120)
    return {
        "composite": cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB),
        "piece": rgba_to_rgb(piece),
        "edges": edges,
        "x": x,
        "y": y,
        "confidence": float(chosen["confidence"]),
    }


def load_rotation_example():
    metrics = read_csv(HERE / "../.." / "models/rotate/validation_predictions.csv")
    label_rows = read_csv(ROOT / "data/rotate/labels.csv")
    label_by_file = {row["filename"]: int(row["correction"]) for row in label_rows}
    chosen_rows = [
        row
        for row in metrics
        if row["selected_correct_candidate"].lower() == "true"
        and float(row["confidence"]) >= 0.40
    ]
    chosen = max(chosen_rows, key=lambda row: float(row["confidence"]))
    filename = chosen["filename"]
    image = cv2.imread(str(ROOT / "data/rotate" / filename), cv2.IMREAD_COLOR)
    from captcha_solver.rotate_model import prepare_candidate_views
    from captcha_solver.vision import estimate_rotation_candidates

    estimate = estimate_rotation_candidates(image, max_correction_deg=359.9)
    candidates = estimate.all_correction_candidates_deg
    views = prepare_candidate_views(image, candidates)
    target = label_by_file[filename]
    distances = [min(abs(value - target) % 360, 360 - (abs(value - target) % 360)) for value in candidates]
    return {
        "original": rgba_to_rgb(image),
        "views": views,
        "candidates": candidates,
        "target_index": int(np.argmin(distances)),
        "target": target,
        "confidence": float(chosen["confidence"]),
    }


def load_text_example():
    rows = read_csv(ROOT / "agent_temp/text_refresh/combined3k/train_labels.csv")
    row = next(row for row in rows if text_field(row, "text"))
    path = Path(row["filename"])
    if not path.is_absolute():
        path = ROOT / path
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return rgba_to_rgb(image), text_field(row, "text").upper()


def slide_01():
    s = SlideCanvas(1, dark=True)
    # restrained technical grid
    for x in np.arange(0.8, 15.6, 0.65):
        for y in np.arange(0.7, 8.5, 0.65):
            s.circle(x, y, 0.012, "#2A4560")
    s.box(0.78, 0.65, 4.0, 0.48, "#1D415E", edge="#315775", radius=0.16, lw=0.8)
    s.txt(0.98, 0.76, "实验课题答辩  /  COMPUTER VISION", 11, "#B8D7E8", weight="bold")
    s.txt(0.80, 2.02, "基于计算机视觉的", 35, "#F5F8FA", weight="bold")
    s.txt(0.80, 2.85, "多类型验证码识别系统", 38, "#FFFFFF", weight="bold")
    s.txt(0.84, 4.05, "OpenCV 视觉定位  +  CNN 图像识别  +  Selenium 交互", 19, "#BED0DE")
    s.txt(0.84, 4.78, "从拼图定位、字符序列解码到旋转朝向判别的实验实现", 15, "#9FB5C6")
    s.line(0.84, 5.56, 7.8, 5.56, color="#31516B", lw=1.2)
    for x, label, color in [(0.88, "OpenCV 4.11", COLORS["teal"]), (2.75, "TensorFlow 2.15", COLORS["blue"]), (5.08, "Python 3.9", COLORS["orange"])]:
        s.circle(x, 6.15, 0.08, color)
        s.txt(x + 0.2, 6.03, label, 13, "#DAE5ED")
    s.txt(0.84, 8.12, "本地教学平台实验  ·  2026年11月", 12, "#9FB5C6")

    s.box(9.15, 1.30, 5.95, 6.35, "#142F49", edge="#33546F", radius=0.22, lw=1.2)
    s.txt(9.58, 1.72, "三种挑战 · 一条识别链路", 16, "#EAF2F7", weight="bold")
    chips = [
        ("SLIDE", "轮廓定位", COLORS["teal"]),
        ("TEXT", "序列分类", COLORS["blue"]),
        ("ROTATE", "朝向判别", COLORS["orange"]),
    ]
    for i, (tag, desc, color) in enumerate(chips):
        y = 2.55 + i * 1.18
        s.box(9.62, y, 4.95, 0.86, "#1A3A56", edge="#31536D", radius=0.12, lw=0.9)
        s.box(9.83, y + 0.18, 1.05, 0.48, color, edge=color, radius=0.10, lw=0)
        s.txt(10.355, y + 0.30, tag, 10, "#FFFFFF", weight="bold", ha="center")
        s.txt(11.15, y + 0.23, desc, 15, "#D9E5ED", weight="bold")
        if i < 2:
            s.arrow(12.1, y + 0.89, 12.1, y + 1.10, color="#7FA2BC", lw=1.3, scale=10)
    s.txt(9.70, 6.52, "监督数据  →  视觉模型  →  置信度门控  →  浏览器验证", 11, "#B5C8D7")
    return s


def slide_02():
    s = SlideCanvas(2, "研究问题：三类挑战对应三种视觉任务", "问题定义")
    cards = [
        (0.72, "01", "滑动拼图", "位置估计", "暗化缺口与纹理背景下，\n能否稳定定位拼图块？", "OpenCV 边缘模板匹配", COLORS["teal"], COLORS["pale_teal"]),
        (5.52, "02", "文本验证码", "字符序列识别", "固定长度字符图，能否由 CNN\n直接解码为字符序列？", "5 位 · 31 类字符", COLORS["blue"], COLORS["pale_blue"]),
        (10.32, "03", "图片旋转", "朝向判别", "方形边框存在 90° 对称，\n如何消除朝向歧义？", "Hough + 四分类 CNN", COLORS["orange"], COLORS["pale_orange"]),
    ]
    for x, number, name, task, question, method, color, pale in cards:
        s.box(x, 1.88, 4.55, 4.48, "#FFFFFF", edge=COLORS["line"], radius=0.18, lw=1)
        s.box(x + 0.27, 2.18, 0.62, 0.62, pale, edge=pale, radius=0.16, lw=0)
        s.txt(x + 0.58, 2.29, number, 14, color, weight="bold", ha="center")
        s.txt(x + 1.07, 2.20, name, 19, COLORS["navy"], weight="bold")
        s.txt(x + 0.32, 3.18, task, 14, color, weight="bold")
        s.txt(x + 0.32, 3.78, question, 15, COLORS["ink"])
        s.line(x + 0.32, 5.18, x + 4.20, 5.18, color=COLORS["line"], lw=1)
        s.txt(x + 0.32, 5.45, "方法", 10, COLORS["muted"], weight="bold")
        s.txt(x + 0.32, 5.81, method, 13, COLORS["ink"], weight="bold")
    s.box(0.72, 6.72, 14.15, 1.05, COLORS["navy"], edge=COLORS["navy"], radius=0.16, lw=0)
    s.txt(1.05, 6.97, "研究目标", 13, "#8FCCC1", weight="bold")
    s.txt(3.0, 6.91, "为不同几何结构选择合适方法，并用带标签数据验证识别精度、覆盖率与运行代价。", 17, "#F0F5F8", weight="bold")
    return s


def slide_03():
    s = SlideCanvas(3, "系统架构：监督样本到浏览器交互的闭环", "系统设计")
    nodes = [
        (0.75, 2.08, 2.36, "训练数据接口", "text / slide / rotate", COLORS["navy2"]),
        (3.42, 2.08, 2.40, "采集与预处理", "标签 / 解码 / 归一化", COLORS["blue"]),
        (6.14, 2.08, 3.36, "视觉识别器", "OpenCV 基线 + CNN", COLORS["teal"]),
        (9.82, 2.08, 2.18, "置信度门控", "不确定则跳过", COLORS["orange"]),
        (12.34, 2.08, 2.90, "Selenium 控件", "读图 / 拖动 / 验证", COLORS["navy2"]),
    ]
    for x, y, w, title, sub, color in nodes:
        s.box(x, y, w, 1.42, "#FFFFFF", edge=COLORS["line"], radius=0.14, lw=1)
        s.box(x, y, w, 0.13, color, edge=color, radius=0.05, lw=0)
        s.txt(x + 0.20, y + 0.35, title, 14, COLORS["navy"], weight="bold")
        s.txt(x + 0.20, y + 0.88, sub, 10, COLORS["muted"])
    for i in range(len(nodes) - 1):
        x, y, w, *_ = nodes[i]
        nx = nodes[i + 1][0]
        s.arrow(x + w + 0.03, 2.78, nx - 0.05, 2.78, color=COLORS["teal"], lw=2)
    s.txt(0.82, 4.02, "三类任务分支", 12, COLORS["muted"], weight="bold")
    branch_cards = [
        (0.75, "SLIDE", "alpha 轮廓 → Canny → matchTemplate", "位置 x", COLORS["teal"]),
        (5.54, "TEXT", "320×112 → CNN → 5 个字符槽位", "字符串", COLORS["blue"]),
        (10.33, "ROTATE", "Hough 候选 → 4 类 CNN → 最大正向分", "校正角", COLORS["orange"]),
    ]
    for x, tag, body, result, color in branch_cards:
        s.box(x, 4.50, 4.47, 1.58, "#FFFFFF", edge=COLORS["line"], radius=0.15, lw=1)
        s.txt(x + 0.24, 4.76, tag, 11, color, weight="bold")
        s.txt(x + 0.24, 5.15, body, 11, COLORS["ink"], weight="bold")
        s.txt(x + 0.24, 5.72, "输出：" + result, 10, COLORS["muted"])
    s.box(0.75, 6.48, 14.05, 0.90, COLORS["pale_blue"], edge=COLORS["pale_blue"], radius=0.14, lw=0)
    s.txt(1.02, 6.68, "平台韧性", 11, COLORS["blue"], weight="bold")
    s.txt(2.45, 6.63, "采集遇 HTTP 429：等待 5、10、15…50 秒，最多重试 10 次；已下载样本逐条落盘。", 13, COLORS["navy"], weight="bold")
    return s


def slide_04(metrics):
    s = SlideCanvas(4, "数据集与实验协议", "数据与方法")
    totals = [metrics["text"]["labeled_images"], metrics["slide"]["labeled_images"], metrics["rotate"]["labeled_images"]]
    labels = ["文本", "滑块", "旋转"]
    colors = [COLORS["blue"], COLORS["teal"], COLORS["orange"]]
    ax = s.chart_axes(0.92, 2.00, 6.50, 4.72)
    bars = ax.barh(labels, totals, color=colors, height=0.52)
    ax.invert_yaxis()
    ax.set_xlim(0, 3400)
    ax.set_xlabel("文本为高干扰训练池样本数；其余为任务标注样本数", fontproperties=CN, fontsize=9, color=COLORS["muted"])
    setup_plot(ax)
    for bar, value in zip(bars, totals):
        ax.text(value + 18, bar.get_y() + bar.get_height() / 2, str(value), va="center", fontsize=12, color=COLORS["ink"], fontweight="bold")
    s.box(0.76, 1.78, 6.82, 5.48, "#FFFFFF", edge=COLORS["line"], radius=0.16, lw=1)
    ax.set_zorder(5)

    s.box(7.95, 1.78, 7.02, 5.48, "#FFFFFF", edge=COLORS["line"], radius=0.16, lw=1)
    s.txt(8.25, 2.06, "样本拆分与标签", 15, COLORS["navy"], weight="bold")
    columns = [(8.25, "类型"), (9.75, "标注 / 规模"), (11.40, "评估拆分"), (13.40, "主要输出")]
    for x, label in columns:
        s.txt(x, 2.65, label, 10, COLORS["muted"], weight="bold")
    s.line(8.25, 2.98, 14.65, 2.98, color=COLORS["line"], lw=1)
    rows = [
        ("文本", "3,000 · 5位/31类", "2,700 / 300", "600 张外测", COLORS["blue"]),
        ("滑块", "500 · 320×180", "50 校准 / 450 留出", "误差 px", COLORS["teal"]),
        ("旋转", "1000 · 180×180", "772 / 194 分组", "角度 ±5°", COLORS["orange"]),
    ]
    for i, (name, sample, split, result, color) in enumerate(rows):
        y = 3.28 + i * 0.95
        s.circle(8.34, y + 0.20, 0.07, color)
        s.txt(8.55, y, name, 12, COLORS["ink"], weight="bold")
        s.txt(9.75, y, sample, 10, COLORS["ink"])
        s.txt(11.40, y, split, 10, COLORS["ink"])
        s.txt(13.40, y, result, 10, color, weight="bold")
        s.line(8.25, y + 0.62, 14.65, y + 0.62, color="#EDF1F4", lw=0.7)
    s.txt(8.25, 6.33, "文本集另训练 2,160/240 的独立成员；两成员在同一组 600 张新图评估。", 10, COLORS["muted"])
    s.txt(8.25, 6.69, "旋转集按底图感知哈希分组；各任务标签由本地训练接口提供。", 10, COLORS["muted"])
    s.box(0.76, 7.48, 14.21, 0.53, COLORS["pale_teal"], edge=COLORS["pale_teal"], radius=0.12, lw=0)
    s.txt(1.02, 7.61, "评估原则：训练标签来自接口；拆分策略按任务确定；旋转重点报告准确率与拒识覆盖率。", 12, COLORS["navy"], weight="bold")
    return s


def slide_05(metrics, example):
    s = SlideCanvas(5, "滑动拼图：边缘模板匹配直接估计缺口位置", "方法一 · OpenCV")
    s.box(0.76, 1.80, 7.05, 5.65, "#FFFFFF", edge=COLORS["line"], radius=0.16, lw=1)
    s.txt(1.02, 2.08, "留出样本的匹配示意", 14, COLORS["navy"], weight="bold")
    s.image(example["composite"], 1.03, 2.52, 4.70, 2.75, border="#D6E0E7")
    s.image(example["piece"], 5.98, 2.70, 1.15, 1.15, border="#D6E0E7")
    s.txt(5.94, 4.00, "透明拼图块", 10, COLORS["muted"])
    s.image(example["edges"], 1.03, 5.60, 2.22, 1.20, border="#D6E0E7", cmap="gray")
    s.txt(1.08, 6.95, "背景 Canny 边缘", 10, COLORS["muted"])
    s.txt(3.65, 5.76, "target x = {} px".format(example["x"]), 15, COLORS["teal"], weight="bold")
    s.txt(3.65, 6.24, "match confidence = {:.3f}".format(example["confidence"]), 11, COLORS["muted"])

    s.txt(8.25, 1.97, "识别步骤", 14, COLORS["navy"], weight="bold")
    steps = [
        ("1", "alpha 通道", "提取拼图块轮廓"),
        ("2", "Canny 边缘", "减弱暗化与颜色干扰"),
        ("3", "matchTemplate", "在已知 y 带内找最佳匹配"),
        ("4", "置信度门控", "低置信度不拖动"),
    ]
    for i, (num, title, desc) in enumerate(steps):
        y = 2.48 + i * 0.98
        s.circle(8.48, y + 0.20, 0.19, COLORS["pale_teal"], edge=COLORS["pale_teal"])
        s.txt(8.48, y + 0.22, num, 11, COLORS["teal"], weight="bold", ha="center", va="center")
        s.txt(8.86, y, title, 12, COLORS["ink"], weight="bold")
        s.txt(8.86, y + 0.38, desc, 10, COLORS["muted"])
    s.box(8.25, 6.56, 6.50, 0.88, COLORS["pale_orange"], edge=COLORS["pale_orange"], radius=0.13, lw=0)
    s.txt(8.52, 6.76, "校准发现系统偏差 +2 px，运行时固定修正 -2 px。", 12, COLORS["navy"], weight="bold")
    return s


def slide_06(metrics, slide_eval):
    s = SlideCanvas(6, "滑块留出集：坐标校准显著降低误差", "结果一 · 滑块")
    s.box(0.76, 1.80, 7.00, 5.45, "#FFFFFF", edge=COLORS["line"], radius=0.16, lw=1)
    s.txt(1.04, 2.08, "中位系统偏差修正前后", 14, COLORS["navy"], weight="bold")
    holdout = [row for row in slide_eval if row["split"] == "holdout"]
    raw = [abs(int(row["raw_predicted_x"]) - int(row["target_x"])) for row in holdout]
    corrected = [int(row["error_px"]) for row in holdout]
    ax = s.chart_axes(1.28, 2.70, 5.85, 2.68)
    positions = np.arange(2)
    mae_values = [float(np.mean(raw)), float(np.mean(corrected))]
    bars = ax.bar(positions, mae_values, width=0.48, color=[COLORS["blue"], COLORS["teal"]])
    ax.set_xticks(positions, ["偏差修正前", "偏差修正后"])
    for label in ax.get_xticklabels():
        label.set_fontproperties(CN)
    ax.set_ylabel("平均绝对误差（px）", fontproperties=CN, fontsize=10, color=COLORS["muted"])
    ax.set_ylim(0, 2.65)
    ax.grid(axis="y", color="#E7EDF1", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    for bar, value in zip(bars, mae_values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.07, "{:.2f}".format(value), ha="center", fontsize=12, color=COLORS["ink"], fontweight="bold")
    setup_plot(ax, x_grid=False)
    s.txt(1.08, 5.72, "50 张校准集估计偏差；450 张独立留出集用于报告结果。", 10, COLORS["muted"])
    s.txt(1.08, 6.20, "最大误差 98 px 的样本置信度 0.230，低于 0.45 门槛并被拒识。", 10, COLORS["muted"])

    s.box(8.02, 1.80, 6.95, 5.45, "#FFFFFF", edge=COLORS["line"], radius=0.16, lw=1)
    s.txt(8.32, 2.08, "置信度门控：覆盖率与接受精度", 14, COLORS["navy"], weight="bold")
    thresholds = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    coverages, accuracies = [], []
    for threshold in thresholds:
        accepted = [row for row in holdout if float(row["confidence"]) >= threshold and float(row["score"]) >= 0.15]
        coverages.append(len(accepted) / len(holdout) * 100)
        accuracies.append(sum(int(row["error_px"]) <= 3 for row in accepted) / max(1, len(accepted)) * 100)
    ax = s.chart_axes(8.42, 2.65, 6.03, 3.35)
    ax.plot(thresholds, coverages, marker="o", linewidth=2.5, color=COLORS["blue"], label="处理覆盖率")
    ax.plot(thresholds, accuracies, marker="o", linewidth=2.5, color=COLORS["teal"], label="接受样本 ±3 px 命中率")
    ax.set_xlim(0.37, 0.68)
    ax.set_ylim(50, 103)
    ax.set_xticks(thresholds, [".40", ".45", ".50", ".55", ".60", ".65"])
    ax.set_ylabel("比例（%）", fontproperties=CN, fontsize=10, color=COLORS["muted"])
    ax.grid(axis="y", color="#E7EDF1", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.legend(prop=CN, frameon=False, loc="lower left", fontsize=9)
    setup_plot(ax, x_grid=False)
    s.txt(8.35, 6.42, "默认阈值 0.45：覆盖 92.4%；接受样本 416/416 命中 ±3 px。", 10, COLORS["muted"])

    return s


def slide_07(metrics, text_example):
    s = SlideCanvas(7, "文本模型迭代：强化干扰下优化整串准确率", "方法二 · 文本 CNN")
    s.box(0.76, 1.80, 4.54, 5.58, "#FFFFFF", edge=COLORS["line"], radius=0.16, lw=1)
    s.txt(1.02, 2.08, "当前强干扰样本", 14, COLORS["navy"], weight="bold")
    s.image(text_example[0], 1.05, 2.58, 3.92, 1.50, border="#D6E0E7")
    s.txt(1.06, 4.35, "标签：{}".format(text_example[1]), 13, COLORS["blue"], weight="bold")
    s.txt(1.06, 4.90, "输入 320×112 · 固定 5 位", 11, COLORS["muted"])
    s.txt(1.06, 5.35, "31 类；波纹线 + 彩色干扰点", 10, COLORS["muted"])
    s.txt(1.06, 5.82, "成员拆分：2,160/240；2,700/300", 10, COLORS["muted"])
    s.txt(1.06, 6.34, "独立强干扰测试：600 张", 11, COLORS["muted"])
    s.txt(1.06, 6.78, "A18 Pro Metal 训练；最佳 epoch 46", 10, COLORS["muted"])

    s.box(5.56, 1.80, 9.41, 3.05, "#FFFFFF", edge=COLORS["line"], radius=0.16, lw=1)
    s.txt(5.88, 2.08, "固定长度 CNN：保留字符位置顺序", 14, COLORS["navy"], weight="bold")
    xs = [5.92, 7.62, 9.32, 11.02, 12.72]
    labels = ["图像输入", "Conv 32/64/128", "映射 5 个位置", "Dense 128", "31 类 / 每位"]
    widths = [1.45, 1.52, 1.58, 1.35, 1.65]
    colors = [COLORS["navy2"], COLORS["blue"], COLORS["teal"], COLORS["blue"], COLORS["orange"]]
    for i, (x, label, width, color) in enumerate(zip(xs, labels, widths, colors)):
        y = 3.13
        s.box(x, y, width, 0.92, COLORS["light"], edge=COLORS["line"], radius=0.12, lw=0.8)
        s.box(x, y, width, 0.09, color, edge=color, radius=0.04, lw=0)
        s.txt(x + width / 2, y + 0.40, label, 10, COLORS["ink"], weight="bold", ha="center", va="center")
        if i < len(xs) - 1:
            s.arrow(x + width + 0.05, 3.59, xs[i + 1] - 0.06, 3.59, color=COLORS["teal"], lw=1.6, scale=10)
    s.txt(5.92, 4.42, "以验证集整串准确率选检查点；两份模型的逐字符概率取平均。", 11, COLORS["muted"])

    s.box(5.56, 5.08, 9.41, 2.30, "#FFFFFF", edge=COLORS["line"], radius=0.16, lw=1)
    s.txt(5.88, 5.31, "同一组 600 张新图：整串完全匹配率", 14, COLORS["navy"], weight="bold")
    comparison = metrics["text"]["comparison"]
    names = ["旧混合", "单 CNN", "双 CNN 集成"]
    vals = [
        comparison["mixed_baseline"]["sequence_accuracy"] * 100,
        comparison["strong_noise_single"]["sequence_accuracy"] * 100,
        comparison["strong_noise_ensemble"]["sequence_accuracy"] * 100,
    ]
    ax = s.chart_axes(6.72, 5.78, 4.38, 1.30)
    bars = ax.barh(names, vals, color=[COLORS["muted"], COLORS["blue"], COLORS["teal"]], height=0.56)
    ax.set_xlim(0, 72)
    ax.invert_yaxis()
    ax.set_xticks([0, 20, 40, 60], ["0", "20", "40", "60%"])
    ax.grid(axis="x", color="#E7EDF1", linewidth=0.8)
    for bar, value in zip(bars, vals):
        ax.text(value + 1.0, bar.get_y() + bar.get_height() / 2, "{:.1f}%".format(value), va="center", fontsize=10, color=COLORS["ink"], fontweight="bold")
    setup_plot(ax)
    s.txt(11.38, 5.82, "字符准确率\n91.1%", 13, COLORS["blue"], weight="bold")
    s.txt(11.38, 6.48, "+26.7 个百分点\n较旧混合基线", 11, COLORS["teal"], weight="bold")
    return s


def slide_08(rotation_example):
    s = SlideCanvas(8, "旋转验证码：先用几何候选，再用 CNN 消除 90° 歧义", "方法三 · Hough + CNN")
    s.box(0.76, 1.80, 6.95, 5.56, "#FFFFFF", edge=COLORS["line"], radius=0.16, lw=1)
    s.txt(1.04, 2.08, "同一底图的四个候选视图", 14, COLORS["navy"], weight="bold")
    s.image(rotation_example["original"], 1.06, 2.56, 1.66, 1.66, border="#D6E0E7")
    s.txt(1.08, 4.33, "输入图", 10, COLORS["muted"])
    s.txt(1.08, 4.72, "真实校正\n{:.1f}°".format(rotation_example["target"]), 10, COLORS["teal"], weight="bold")
    start_x, start_y = 3.02, 2.53
    for index, (view, angle) in enumerate(zip(rotation_example["views"], rotation_example["candidates"])):
        row, col = divmod(index, 2)
        x, y = start_x + col * 1.88, start_y + row * 1.90
        correct = index == rotation_example["target_index"]
        edge = COLORS["teal"] if correct else "#D6E0E7"
        s.image(view, x, y, 1.60, 1.50, border=edge, lw=2.2 if correct else 1.0)
        s.txt(x, y + 1.57, "{:.1f}°{}".format(angle, " · 标签" if correct else ""), 9, COLORS["teal"] if correct else COLORS["muted"], weight="bold" if correct else "normal")

    s.box(7.98, 1.80, 6.99, 5.56, "#FFFFFF", edge=COLORS["line"], radius=0.16, lw=1)
    s.txt(8.28, 2.08, "混合判别流程", 14, COLORS["navy"], weight="bold")
    blocks = [
        ("HoughLinesP", "检测近白画布中的旋转方框边界"),
        ("候选生成", "四个角度相差 90°；限定页面 0–300°"),
        ("CNN 四分类", "预测每个候选图为正向的概率 p0"),
        ("置信度", "最高 p0 - 次高 p0；低分差时拒识"),
    ]
    for i, (head, sub) in enumerate(blocks):
        y = 2.66 + i * 0.88
        color = [COLORS["blue"], COLORS["teal"], COLORS["orange"], COLORS["coral"]][i]
        s.circle(8.48, y + 0.17, 0.07, color)
        s.txt(8.74, y, head, 12, COLORS["ink"], weight="bold")
        s.txt(8.74, y + 0.34, sub, 10, COLORS["muted"])
    s.box(8.28, 6.33, 6.27, 0.67, COLORS["pale_blue"], edge=COLORS["pale_blue"], radius=0.11, lw=0)
    s.txt(8.53, 6.49, "训练：96×96 输入 · 4 类 · EarlyStopping · 22 epochs", 10, COLORS["navy"], weight="bold")
    return s


def slide_09(metrics):
    s = SlideCanvas(9, "旋转留出集：置信度门控以覆盖率换取精度", "结果二 · 旋转")
    rotate = metrics["rotate"]
    rm = metrics["rotation_training_metrics"]
    s.box(0.76, 1.80, 8.48, 5.53, "#FFFFFF", edge=COLORS["line"], radius=0.16, lw=1)
    s.txt(1.05, 2.07, "置信度阈值与接受样本角度精度", 14, COLORS["navy"], weight="bold")
    thresholds = [float(value) for value in rm["confidence_thresholds"].keys()]
    coverage = [rm["confidence_thresholds"][str(value)]["coverage"] * 100 for value in thresholds]
    accuracy = [rm["confidence_thresholds"][str(value)]["within_5deg"] * 100 for value in thresholds]
    ax = s.chart_axes(1.25, 2.77, 7.35, 3.55)
    ax.plot(thresholds, coverage, marker="o", lw=2.8, ms=6, color=COLORS["blue"], label="覆盖率")
    ax.plot(thresholds, accuracy, marker="o", lw=2.8, ms=6, color=COLORS["teal"], label="接受样本 ±5° 命中率")
    ax.axvline(0.40, color=COLORS["orange"], linestyle="--", linewidth=1.6)
    ax.set_xlim(0.08, 0.43)
    ax.set_ylim(70, 103)
    ax.set_xticks(thresholds, ["{:.2f}".format(value) for value in thresholds])
    ax.set_ylabel("比例（%）", fontproperties=CN, fontsize=10, color=COLORS["muted"])
    ax.grid(axis="y", color="#E7EDF1", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.legend(prop=CN, frameon=False, loc="lower left", fontsize=9)
    setup_plot(ax, x_grid=False)
    s.txt(1.05, 6.63, "阈值 0.40：157/194 接受；其中 156/157 在 ±5° 内。", 11, COLORS["navy"], weight="bold")

    s.box(9.52, 1.80, 5.45, 5.53, "#FFFFFF", edge=COLORS["line"], radius=0.16, lw=1)
    s.txt(9.82, 2.07, "验证集摘要", 14, COLORS["navy"], weight="bold")
    add_metric_card(s, 9.82, 2.58, 2.25, 1.48, "88.1%", "候选选择准确率", COLORS["blue"])
    add_metric_card(s, 12.32, 2.58, 2.25, 1.48, "99.4%", "接受样本 ±5°", COLORS["teal"])
    s.txt(9.84, 4.55, "1000 张标注样本", 12, COLORS["ink"], weight="bold")
    s.txt(9.84, 4.98, "Hough 覆盖 966 张（96.6%）", 11, COLORS["muted"])
    s.txt(9.84, 5.39, "751 个底图近重复分组", 11, COLORS["muted"])
    s.txt(9.84, 5.80, "772 训练 / 194 留出", 11, COLORS["muted"])
    s.box(9.82, 6.30, 4.87, 0.70, COLORS["pale_orange"], edge=COLORS["pale_orange"], radius=0.12, lw=0)
    s.txt(10.06, 6.47, "验证集较小；页面通过率尚需实测。", 10, COLORS["navy"], weight="bold")
    return s


def slide_10(metrics):
    s = SlideCanvas(10, "系统性能：识别延迟低，任务难度决定模型复杂度", "系统评估")
    s.box(0.76, 1.80, 8.90, 5.56, "#FFFFFF", edge=COLORS["line"], radius=0.16, lw=1)
    s.txt(1.05, 2.08, "预热后单样本视觉推理耗时（CPU）", 14, COLORS["navy"], weight="bold")
    names = ["滑块 · OpenCV", "文本 · CNN", "旋转 · Hough + CNN"]
    medians = [metrics["slide"]["latency"]["median_ms"], metrics["text"]["latency"]["median_ms"], metrics["rotate"]["latency"]["median_ms"]]
    p95s = [metrics["slide"]["latency"]["p95_ms"], metrics["text"]["latency"]["p95_ms"], metrics["rotate"]["latency"]["p95_ms"]]
    ax = s.chart_axes(2.38, 2.76, 6.55, 3.22)
    y = np.arange(3)
    bars = ax.barh(y, medians, color=[COLORS["teal"], COLORS["blue"], COLORS["orange"]], height=0.50)
    ax.errorbar(medians, y, xerr=[np.zeros(3), np.asarray(p95s) - np.asarray(medians)], fmt="none", ecolor=COLORS["ink"], capsize=4, lw=1.1)
    ax.set_yticks(y, names)
    for label in ax.get_yticklabels():
        label.set_fontproperties(CN)
    ax.invert_yaxis()
    ax.set_xlim(0, 33)
    ax.set_xlabel("毫秒 / 张（横线延伸至 P95）", fontproperties=CN, fontsize=10, color=COLORS["muted"])
    ax.grid(axis="x", color="#E7EDF1", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    for bar, median, p95 in zip(bars, medians, p95s):
        ax.text(p95 + 0.5, bar.get_y() + bar.get_height() / 2, "p50 {:.1f} / p95 {:.1f}".format(median, p95), va="center", fontsize=10, color=COLORS["ink"], fontweight="bold")
    setup_plot(ax)
    s.txt(1.06, 6.48, "基准：预热模型、预载图像；包含预处理与推理，不含浏览器启动、网络及页面交互。", 10, COLORS["muted"])

    s.box(9.97, 1.80, 5.00, 5.56, "#FFFFFF", edge=COLORS["line"], radius=0.16, lw=1)
    s.txt(10.27, 2.08, "运行环境与闭环", 14, COLORS["navy"], weight="bold")
    facts = [
        ("Python", metrics["system"]["python"]),
        ("OpenCV", metrics["system"]["opencv"]),
        ("TensorFlow", metrics["system"]["tensorflow"]),
        ("推理测时", "CPU（本次环境）"),
        ("文本训练", metrics["text"]["training"]["device"]),
    ]
    for i, (key, value) in enumerate(facts):
        y0 = 2.68 + i * 0.54
        s.txt(10.30, y0, key, 10, COLORS["muted"])
        s.txt(12.06, y0, value, 10, COLORS["ink"], weight="bold")
    s.line(10.28, 5.54, 14.65, 5.54, color=COLORS["line"], lw=1)
    s.txt(10.30, 5.82, "DOM 取图 → 视觉判断 → 置信度门控", 11, COLORS["navy"], weight="bold")
    s.txt(10.30, 6.28, "→ Selenium 拖动 → pointerup 触发页面校验", 10, COLORS["muted"])
    s.txt(10.30, 6.75, "低置信度跳过；数据采集 429 线性退避。", 10, COLORS["muted"])
    return s


def slide_11():
    s = SlideCanvas(11, "局限与后续工作", "讨论")
    items = [
        (0.76, 1.94, "01", "旋转样本覆盖", "留出集只有 194 张；阈值精度是 ±5° 角度精度，尚不能替代页面通过率。", COLORS["orange"]),
        (8.10, 1.94, "02", "文本整串准确率", "强干扰新 600 张：字符 91.1%、整串 62.5%；单字符错误仍会在整串层累积。", COLORS["blue"]),
        (0.76, 4.30, "03", "动态配置适应", "长度、字符集和干扰可改；需按固定 profile 采集，按标签长度分别训练并留出新测试集。", COLORS["teal"]),
        (8.10, 4.30, "04", "算法与模型部署", "CTC/注意力试验未胜过固定槽位 CNN；新权重需显式传路径，默认模型不会自动切换。", COLORS["coral"]),
    ]
    for x, y, number, title, body, color in items:
        s.box(x, y, 6.90, 1.90, "#FFFFFF", edge=COLORS["line"], radius=0.16, lw=1)
        s.box(x + 0.26, y + 0.25, 0.65, 0.65, color, edge=color, radius=0.14, lw=0)
        s.txt(x + 0.585, y + 0.39, number, 12, "#FFFFFF", weight="bold", ha="center")
        s.txt(x + 1.16, y + 0.29, title, 15, COLORS["navy"], weight="bold")
        s.txt(x + 1.16, y + 0.79, body, 11, COLORS["muted"])
    s.box(0.76, 6.83, 14.24, 0.63, COLORS["pale_teal"], edge=COLORS["pale_teal"], radius=0.12, lw=0)
    s.txt(1.04, 7.00, "下一步：扩充独立数据 → 覆盖低 / 强 / 随机干扰 → 评估浏览器整串通过率与端到端耗时。", 12, COLORS["navy"], weight="bold")
    return s


def slide_12():
    s = SlideCanvas(12, "结论：按任务结构选择视觉方法", "总结")
    findings = [
        ("滑块", "几何约束下的传统 CV 足够有效", "450 张留出集 ±3 px 命中率 99.8%；0.45 门槛覆盖率 92.4%，接受样本全命中。", COLORS["teal"]),
        ("文本", "模型迭代转向整串级评估与概率集成", "强干扰独立 600 张：字符 91.1%、整串 62.5%；较混合基线整串提升 26.7 个百分点。", COLORS["blue"]),
        ("旋转", "Hough 候选 + CNN 朝向分类可控地拒识", "1000 张收集；0.40 门槛下覆盖 80.9%，接受样本 99.4% 在 ±5° 内。", COLORS["orange"]),
    ]
    for i, (tag, title, body, color) in enumerate(findings):
        y = 1.95 + i * 1.47
        s.box(0.82, y, 10.05, 1.12, "#FFFFFF", edge=COLORS["line"], radius=0.14, lw=1)
        s.box(1.03, y + 0.20, 1.24, 0.70, color, edge=color, radius=0.12, lw=0)
        s.txt(1.65, y + 0.35, tag, 13, "#FFFFFF", weight="bold", ha="center")
        s.txt(2.57, y + 0.19, title, 14, COLORS["navy"], weight="bold")
        s.txt(2.57, y + 0.62, body, 10, COLORS["muted"])
    s.box(11.40, 1.95, 3.56, 4.06, COLORS["navy"], edge=COLORS["navy"], radius=0.20, lw=0)
    s.txt(13.18, 2.62, "Q & A", 31, "#FFFFFF", weight="bold", ha="center")
    s.line(12.05, 3.36, 14.30, 3.36, color="#53738D", lw=1.1)
    s.txt(13.18, 3.85, "谢谢", 20, "#DAE8F1", weight="bold", ha="center")
    s.txt(13.18, 4.45, "问题与讨论", 12, "#AFC4D4", ha="center")
    s.box(0.82, 6.74, 14.14, 0.70, COLORS["pale_blue"], edge=COLORS["pale_blue"], radius=0.12, lw=0)
    s.txt(1.10, 6.92, "参考：Canny (IEEE TPAMI, 1986, DOI 10.1109/TPAMI.1986.4767851)  ·  Duda & Hart (CACM, 1972, DOI 10.1145/361237.361242)  ·  LeCun et al. (Proceedings of the IEEE, 1998, DOI 10.1109/5.726791)", 8, COLORS["navy"])
    return s


def write_package(slide_paths, output_path):
    content_types = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Default Extension="png" ContentType="image/png"/>',
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
        '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
        '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
        '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>',
        '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>',
    ]
    for index in range(1, len(slide_paths) + 1):
        content_types.append(
            '<Override PartName="/ppt/slides/slide{}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'.format(index)
        )
    content_types.append("</Types>")

    rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="{}">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
        '</Relationships>'
    ).format(rel_ns)

    slide_ids = "".join(
        '<p:sldId id="{}" r:id="rId{}"/>'.format(255 + i, i + 1)
        for i in range(1, len(slide_paths) + 1)
    )
    presentation_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
        '<p:sldIdLst>{}</p:sldIdLst>'
        '<p:sldSz cx="{}" cy="{}" type="screen16x9"/>'
        '<p:notesSz cx="{}" cy="{}"/>'
        '<p:defaultTextStyle><a:defPPr><a:defRPr lang="zh-CN"/></a:defPPr></p:defaultTextStyle>'
        '</p:presentation>'
    ).format(slide_ids, SLIDE_CX, SLIDE_CY, int(7.5 * EMU_PER_INCH), int(10 * EMU_PER_INCH))
    presentation_rels = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="{}">'.format(rel_ns),
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>',
    ]
    for index in range(1, len(slide_paths) + 1):
        presentation_rels.append(
            '<Relationship Id="rId{}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{}.xml"/>'.format(index + 1, index)
        )
    presentation_rels.append("</Relationships>")

    empty_tree = (
        '<p:spTree>'
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
    )
    master_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:cSld name="Master">{}{}</p:spTree></p:cSld>'
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        '<p:sldLayoutIdLst><p:sldLayoutId id="1" r:id="rId1"/></p:sldLayoutIdLst>'
        '<p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles>'
        '</p:sldMaster>'
    ).format(empty_tree, "")
    master_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="{}">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>'
        '</Relationships>'
    ).format(rel_ns)
    layout_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1">'
        '<p:cSld name="Blank">{}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>'
    ).format(empty_tree)
    layout_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="{}">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>'
        '</Relationships>'
    ).format(rel_ns)

    theme_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Captcha Lab">'
        '<a:themeElements>'
        '<a:clrScheme name="Captcha Lab"><a:dk1><a:srgbClr val="10263D"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>'
        '<a:dk2><a:srgbClr val="1D2B3A"/></a:dk2><a:lt2><a:srgbClr val="F3F6F8"/></a:lt2>'
        '<a:accent1><a:srgbClr val="3478B8"/></a:accent1><a:accent2><a:srgbClr val="1A9B8A"/></a:accent2>'
        '<a:accent3><a:srgbClr val="E69B35"/></a:accent3><a:accent4><a:srgbClr val="D9605A"/></a:accent4>'
        '<a:accent5><a:srgbClr val="627386"/></a:accent5><a:accent6><a:srgbClr val="193B5A"/></a:accent6>'
        '<a:hlink><a:srgbClr val="3478B8"/></a:hlink><a:folHlink><a:srgbClr val="627386"/></a:folHlink></a:clrScheme>'
        '<a:fontScheme name="Captcha Lab"><a:majorFont><a:latin typeface="Arial"/><a:ea typeface="Hiragino Sans GB"/><a:cs typeface="Arial"/></a:majorFont>'
        '<a:minorFont><a:latin typeface="Arial"/><a:ea typeface="Hiragino Sans GB"/><a:cs typeface="Arial"/></a:minorFont></a:fontScheme>'
        '<a:fmtScheme name="Captcha Lab"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"><a:lumMod val="95000"/></a:schemeClr></a:solidFill><a:solidFill><a:schemeClr val="phClr"><a:lumMod val="90000"/></a:schemeClr></a:solidFill></a:fillStyleLst>'
        '<a:lnStyleLst><a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="12700"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>'
        '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>'
        '<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"><a:tint val="95000"/><a:satMod val="170000"/></a:schemeClr></a:solidFill><a:solidFill><a:schemeClr val="phClr"><a:tint val="90000"/><a:satMod val="150000"/></a:schemeClr></a:solidFill></a:bgFillStyleLst>'
        '</a:fmtScheme></a:themeElements></a:theme>'
    )

    core_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        '<dc:title>基于计算机视觉的多类型验证码识别系统</dc:title><dc:subject>实验课题答辩</dc:subject>'
        '<dc:creator>实验项目</dc:creator><cp:keywords>OpenCV, CNN, CAPTCHA, Selenium</cp:keywords>'
        '<dcterms:created xsi:type="dcterms:W3CDTF">{}</dcterms:created>'
        '</cp:coreProperties>'
    ).format(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    app_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
        'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
        '<Application>Matplotlib and OpenXML</Application><PresentationFormat>On-screen Show (16:9)</PresentationFormat>'
        '<Slides>{}</Slides><Company>Local CAPTCHA experiment</Company></Properties>'
    ).format(len(slide_paths))

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as archive:
        archive.writestr("[Content_Types].xml", "".join(content_types))
        archive.writestr("_rels/.rels", root_rels)
        archive.writestr("docProps/core.xml", core_xml)
        archive.writestr("docProps/app.xml", app_xml)
        archive.writestr("ppt/presentation.xml", presentation_xml)
        archive.writestr("ppt/_rels/presentation.xml.rels", "".join(presentation_rels))
        archive.writestr("ppt/slideMasters/slideMaster1.xml", master_xml)
        archive.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", master_rels)
        archive.writestr("ppt/slideLayouts/slideLayout1.xml", layout_xml)
        archive.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", layout_rels)
        archive.writestr("ppt/theme/theme1.xml", theme_xml)
        for index, path in enumerate(slide_paths, start=1):
            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                '<p:cSld name="Slide {}">{}'
                '<p:pic><p:nvPicPr><p:cNvPr id="2" name="Full slide artwork" descr="Rendered 16:9 academic presentation slide {}"/>'
                '<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
                '<p:blipFill><a:blip r:embed="rId2"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
                '<p:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{}" cy="{}"/></a:xfrm>'
                '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
                '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
            ).format(index, empty_tree, index, SLIDE_CX, SLIDE_CY)
            slide_rels = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="{}">'
                '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
                '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/slide{}.png"/>'
                '</Relationships>'
            ).format(rel_ns, index)
            archive.writestr("ppt/slides/slide{}.xml".format(index), slide_xml)
            archive.writestr("ppt/slides/_rels/slide{}.xml.rels".format(index), slide_rels)
            archive.write(str(path), "ppt/media/slide{}.png".format(index))


def make_contact_sheet(paths):
    thumbs = [plt.imread(str(path)) for path in paths]
    cols = 4
    rows = int(math.ceil(len(thumbs) / float(cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 2.5), facecolor="#E9EEF2")
    axes = np.asarray(axes).reshape(-1)
    for index, ax in enumerate(axes):
        ax.axis("off")
        if index < len(thumbs):
            ax.imshow(thumbs[index])
            ax.set_title("Slide {:02d}".format(index + 1), fontproperties=CN, fontsize=10)
    fig.tight_layout(pad=0.7)
    fig.savefig(HERE / "contact_sheet.png", dpi=110, facecolor="#E9EEF2")
    plt.close(fig)


def main():
    sys.path.insert(0, str(ROOT))
    with open(METRICS_PATH, "r", encoding="utf-8") as stream:
        metrics = json.load(stream)
    slide_eval = read_csv(HERE / "slide_eval.csv")
    slide_example = load_slide_example()
    rotation_example = load_rotation_example()
    text_example = load_text_example()

    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    slides = [
        slide_01(),
        slide_02(),
        slide_03(),
        slide_04(metrics),
        slide_05(metrics, slide_example),
        slide_06(metrics, slide_eval),
        slide_07(metrics, text_example),
        slide_08(rotation_example),
        slide_09(metrics),
        slide_10(metrics),
        slide_11(),
        slide_12(),
    ]
    paths = []
    for index, slide in enumerate(slides, start=1):
        path = RENDER_DIR / "slide_{:02d}.png".format(index)
        slide.save(path)
        paths.append(path)
    make_contact_sheet(paths)
    write_package(paths, PPTX_PATH)
    print("Rendered {} slides".format(len(paths)))
    print("PPTX: {} ({:.1f} MB)".format(PPTX_PATH, PPTX_PATH.stat().st_size / (1024 * 1024)))
    print("Contact sheet: {}".format(HERE / "contact_sheet.png"))


if __name__ == "__main__":
    main()
