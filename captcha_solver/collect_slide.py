"""Collect labeled slide CAPTCHA samples from the local training endpoint."""

import argparse
import base64
import csv
import json
import os
import sys
import time
import urllib.request
import uuid
from urllib.error import HTTPError
from urllib.parse import urlencode


MAX_429_RETRIES = 10
RATE_LIMIT_DELAY_INCREMENT_SECONDS = 5
MAX_BATCH_SIZE = 50


class PlatformRateLimitError(RuntimeError):
    """Raised after the endpoint keeps returning HTTP 429 through all retries."""


def _fetch_slide_samples(base_url, count):
    query = urlencode({"count": count})
    url = base_url.rstrip("/") + "/api/internal/slide-dataset/?" + query
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    retry_count = 0
    while True:
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                document = json.loads(response.read().decode("utf-8"))
            break
        except HTTPError as exc:
            if exc.code != 429:
                raise
            if retry_count >= MAX_429_RETRIES:
                raise PlatformRateLimitError(
                    "连续重试 {} 次后仍收到 HTTP 429".format(MAX_429_RETRIES)
                ) from exc

            retry_count += 1
            delay = RATE_LIMIT_DELAY_INCREMENT_SECONDS * retry_count
            print(
                "HTTP 429：等待 {} 秒后重试批次（{}/{}）".format(
                    delay, retry_count, MAX_429_RETRIES
                ),
                flush=True,
            )
            exc.close()
            time.sleep(delay)

    if document.get("success") is False:
        raise ValueError("Training dataset endpoint returned success=false")
    samples = document.get("samples")
    if not isinstance(samples, list):
        raise ValueError("Training dataset endpoint did not return a samples list")
    return samples


def _decode_image_uri(uri, field_name):
    if not isinstance(uri, str) or not uri.startswith("data:image/") or ";base64," not in uri:
        raise ValueError("Training sample has no base64 {}".format(field_name))
    mime_type = uri.split(";", 1)[0].split("/", 1)[1]
    extension = {"jpeg": "jpg"}.get(mime_type, mime_type)
    encoded = uri.split(";base64,", 1)[1]
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("Training sample has invalid {} data".format(field_name)) from exc
    return image_bytes, extension


def collect(base_url, count, output_dir, delay, batch_size):
    os.makedirs(output_dir, exist_ok=True)
    labels_path = os.path.join(output_dir, "labels.csv")
    write_header = not os.path.exists(labels_path) or os.path.getsize(labels_path) == 0
    saved = 0
    fields = (
        "background_filename",
        "piece_filename",
        "target_x",
        "piece_top",
        "width",
        "height",
        "piece_width",
        "piece_height",
    )
    with open(labels_path, "a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if write_header:
            writer.writeheader()

        while saved < count:
            requested = min(batch_size, count - saved)
            try:
                samples = _fetch_slide_samples(base_url, requested)
            except PlatformRateLimitError as exc:
                raise PlatformRateLimitError(
                    "{}；本次已保存 {}/{} 组，图片和标签表保留在 {}".format(
                        exc, saved, count, output_dir
                    )
                ) from exc
            if not samples:
                raise ValueError("Training dataset endpoint returned an empty batch")

            batch_saved = 0
            for sample in samples:
                if saved >= count:
                    break
                answer = sample.get("answer") or {}
                try:
                    target_x = int(answer["target_x"])
                    piece_top = int(sample["piece_top"])
                    width = int(sample["width"])
                    height = int(sample["height"])
                    piece_width = int(sample["piece_width"])
                    piece_height = int(sample["piece_height"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError("Training sample has incomplete slide coordinates") from exc
                if target_x < 0 or target_x + piece_width > width:
                    raise ValueError("Training sample target_x is outside the background image")
                if piece_top < 0 or piece_top + piece_height > height:
                    raise ValueError("Training sample piece_top is outside the background image")

                background_bytes, background_ext = _decode_image_uri(
                    sample.get("background_image"), "background_image"
                )
                piece_bytes, piece_ext = _decode_image_uri(
                    sample.get("piece_image"), "piece_image"
                )
                sample_id = uuid.uuid4().hex
                background_filename = "slide_{}_background.{}".format(sample_id, background_ext)
                piece_filename = "slide_{}_piece.{}".format(sample_id, piece_ext)
                with open(os.path.join(output_dir, background_filename), "wb") as image_stream:
                    image_stream.write(background_bytes)
                with open(os.path.join(output_dir, piece_filename), "wb") as image_stream:
                    image_stream.write(piece_bytes)
                writer.writerow(
                    {
                        "background_filename": background_filename,
                        "piece_filename": piece_filename,
                        "target_x": target_x,
                        "piece_top": piece_top,
                        "width": width,
                        "height": height,
                        "piece_width": piece_width,
                        "piece_height": piece_height,
                    }
                )
                stream.flush()
                saved += 1
                batch_saved += 1

            if batch_saved == 0:
                raise ValueError("Training dataset endpoint returned no usable samples")
            print("Saved labeled slide pairs: {}/{}".format(saved, count), flush=True)
            if saved < count and delay > 0:
                time.sleep(delay)

    print("Added {} labeled slide pairs to {}".format(saved, labels_path))
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Local demo base URL")
    parser.add_argument("--count", type=int, default=500, help="Number of labeled pairs to add")
    parser.add_argument("--batch-size", type=int, default=50, help="Samples per request (max 50)")
    parser.add_argument("--output", default="data/slide")
    parser.add_argument("--delay", type=float, default=0.1, help="Seconds between batch requests")
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be greater than zero")
    if not 1 <= args.batch_size <= MAX_BATCH_SIZE:
        parser.error("--batch-size must be between 1 and {}".format(MAX_BATCH_SIZE))
    if args.delay < 0:
        parser.error("--delay cannot be negative")
    try:
        collect(args.url, args.count, args.output, args.delay, args.batch_size)
    except PlatformRateLimitError as exc:
        print(
            "平台请求异常：{}。如需补足本次采集数量，请将 --count 改为剩余数量后重试。".format(exc),
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
