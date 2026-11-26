"""Create a labeled contact sheet for the refreshed text CAPTCHA set."""

import csv
import argparse
import random
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/text_interference_v2")
    parser.add_argument("--output", default="agent_temp/text_refresh/sample_contact_sheet.jpg")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=8)
    args = parser.parse_args()
    data_dir = Path(args.data)
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output

    with (data_dir / "labels.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.count]
    columns, cell_w, cell_h = 4, 340, 145
    row_count = (len(rows) + columns - 1) // columns
    canvas = np.full((cell_h * row_count, cell_w * columns, 3), 248, dtype=np.uint8)
    for index, row in enumerate(rows):
        image = cv2.imread(str(data_dir / row["filename"]))
        if image is None:
            continue
        image = cv2.resize(image, (320, 112), interpolation=cv2.INTER_AREA)
        x = (index % columns) * cell_w + 10
        y = (index // columns) * cell_h + 8
        canvas[y : y + 112, x : x + 320] = image
        cv2.putText(
            canvas,
            row["text"],
            (x, y + 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (30, 30, 30),
            2,
            cv2.LINE_AA,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), canvas)
    print("saved", output)


if __name__ == "__main__":
    main()
