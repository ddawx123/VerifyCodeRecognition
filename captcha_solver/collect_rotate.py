"""Collect labeled rotation CAPTCHA images from the local training endpoint."""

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


def _fetch_rotate_samples(base_url, count):
    query = urlencode({"count": count})
    url = base_url.rstrip("/") + "/api/internal/rotate-dataset/?" + query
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


def _decode_image_uri(uri):
    if not isinstance(uri, str) or not uri.startswith("data:image/") or ";base64," not in uri:
        raise ValueError("Training sample has no base64 image_data")
    mime_type = uri.split(";", 1)[0].split("/", 1)[1]
    extension = {"jpeg": "jpg"}.get(mime_type, mime_type)
    encoded = uri.split(";base64,", 1)[1]
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("Training sample has invalid image_data") from exc
    return image_bytes, extension


def collect(base_url, count, output_dir, delay, batch_size):
    os.makedirs(output_dir, exist_ok=True)
    labels_path = os.path.join(output_dir, "labels.csv")
    write_header = not os.path.exists(labels_path) or os.path.getsize(labels_path) == 0
    saved = 0
    fields = ("filename", "correction", "width", "height")
    with open(labels_path, "a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if write_header:
            writer.writeheader()

        while saved < count:
            requested = min(batch_size, count - saved)
            try:
                samples = _fetch_rotate_samples(base_url, requested)
            except PlatformRateLimitError as exc:
                raise PlatformRateLimitError(
                    "{}；本次已保存 {}/{} 张，图片和标签表保留在 {}".format(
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
                    correction = int(answer["correction"])
                    width = int(sample["width"])
                    height = int(sample["height"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError("Training sample has incomplete rotation labels") from exc
                if not 0 <= correction <= 300:
                    raise ValueError("Training sample correction is outside the 0–300° slider range")

                image_bytes, extension = _decode_image_uri(sample.get("image_data"))
                filename = "rotate_{}.{}".format(uuid.uuid4().hex, extension)
                with open(os.path.join(output_dir, filename), "wb") as image_stream:
                    image_stream.write(image_bytes)
                writer.writerow(
                    {
                        "filename": filename,
                        "correction": correction,
                        "width": width,
                        "height": height,
                    }
                )
                stream.flush()
                saved += 1
                batch_saved += 1

            if batch_saved == 0:
                raise ValueError("Training dataset endpoint returned no usable samples")
            print("Saved labeled rotation images: {}/{}".format(saved, count), flush=True)
            if saved < count and delay > 0:
                time.sleep(delay)

    print("Added {} labeled rotation images to {}".format(saved, labels_path))
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Local demo base URL")
    parser.add_argument("--count", type=int, default=1000, help="Number of labeled images to add")
    parser.add_argument("--batch-size", type=int, default=50, help="Samples per request (max 50)")
    parser.add_argument("--output", default="data/rotate")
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
