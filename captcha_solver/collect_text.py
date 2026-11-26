"""Collect labeled text CAPTCHA samples from the local training endpoint."""

import argparse
import base64
import csv
import http.client
import json
import os
import sys
import time
import urllib.request
import uuid
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode


MAX_429_RETRIES = 10
RATE_LIMIT_DELAY_INCREMENT_SECONDS = 5


class PlatformRateLimitError(RuntimeError):
    """Raised after the endpoint keeps returning HTTP 429 through all retries."""


class PlatformConnectionError(RuntimeError):
    """Raised after transient connection failures exhaust the retry budget."""


def _wait_before_retry(retry_count: int, reason: str) -> int:
    retry_count += 1
    delay = RATE_LIMIT_DELAY_INCREMENT_SECONDS * retry_count
    print(
        "{}：等待 {} 秒后重试批次（{}/{}）".format(
            reason, delay, retry_count, MAX_429_RETRIES
        ),
        flush=True,
    )
    time.sleep(delay)
    return retry_count


def _fetch_text_samples(base_url: str, count: int):
    query = urlencode({"count": count})
    url = base_url.rstrip("/") + "/api/internal/text-dataset/?" + query
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    retry_count = 0
    while True:
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                document = json.loads(response.read().decode("utf-8"))
            break
        except HTTPError as exc:
            if exc.code == 429:
                if retry_count >= MAX_429_RETRIES:
                    raise PlatformRateLimitError(
                        "连续重试 {} 次后仍收到 HTTP 429".format(MAX_429_RETRIES)
                    ) from exc
                exc.close()
                retry_count = _wait_before_retry(retry_count, "HTTP 429")
                continue
            if 500 <= exc.code < 600:
                if retry_count >= MAX_429_RETRIES:
                    raise PlatformConnectionError(
                        "训练接口连续重试 {} 次后仍返回 HTTP {}".format(
                            MAX_429_RETRIES, exc.code
                        )
                    ) from exc
                status = exc.code
                exc.close()
                retry_count = _wait_before_retry(
                    retry_count, "训练接口临时返回 HTTP {}".format(status)
                )
                continue
            raise
        except (http.client.HTTPException, TimeoutError, ConnectionError, URLError) as exc:
            if retry_count >= MAX_429_RETRIES:
                raise PlatformConnectionError(
                    "训练接口连续重试 {} 次后仍无法完成请求（{}: {}）".format(
                        MAX_429_RETRIES, type(exc).__name__, exc
                    )
                ) from exc
            retry_count = _wait_before_retry(
                retry_count,
                "训练接口连接中断（{}: {}）".format(type(exc).__name__, exc),
            )

    if document.get("success") is False:
        raise ValueError("Training dataset endpoint returned success=false")
    samples = document.get("samples")
    if not isinstance(samples, list):
        raise ValueError("Training dataset endpoint did not return a samples list")
    return samples


def _decode_sample(sample):
    uri = sample.get("image_data", "")
    answer = str(sample.get("answer") or "").strip().upper()
    if not answer:
        raise ValueError("Training dataset sample has an empty answer")
    if not uri.startswith("data:image/") or ";base64," not in uri:
        raise ValueError("Training dataset sample has no base64 image_data")
    mime_type = uri.split(";", 1)[0].split("/", 1)[1]
    extension = {"jpeg": "jpg"}.get(mime_type, mime_type)
    encoded = uri.split(";base64,", 1)[1]
    return base64.b64decode(encoded, validate=True), extension, answer


def collect(
    base_url: str,
    count: int,
    output_dir: str,
    delay: float,
    batch_size: int,
) -> int:
    os.makedirs(output_dir, exist_ok=True)
    labels_path = os.path.join(output_dir, "labels.csv")
    write_header = not os.path.exists(labels_path) or os.path.getsize(labels_path) == 0
    saved = 0
    with open(labels_path, "a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("filename", "text"))
        if write_header:
            writer.writeheader()

        while saved < count:
            requested = min(batch_size, count - saved)
            try:
                samples = _fetch_text_samples(base_url, requested)
            except PlatformRateLimitError as exc:
                raise PlatformRateLimitError(
                    "{}；本次已保存 {}/{} 张，图片和标签表保留在 {}".format(
                        exc, saved, count, output_dir
                    )
                ) from exc
            except PlatformConnectionError as exc:
                raise PlatformConnectionError(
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
                image_bytes, extension, answer = _decode_sample(sample)
                filename = "text_{}.{}".format(uuid.uuid4().hex, extension)
                image_path = os.path.join(output_dir, filename)
                with open(image_path, "wb") as image_stream:
                    image_stream.write(image_bytes)
                writer.writerow({"filename": filename, "text": answer})
                stream.flush()
                saved += 1
                batch_saved += 1

            if batch_saved == 0:
                raise ValueError("Training dataset endpoint returned no usable samples")
            print("Saved labeled samples: {}/{}".format(saved, count), flush=True)
            if saved < count and delay > 0:
                time.sleep(delay)

    print("Added {} labeled images to {}".format(saved, labels_path))
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Local demo base URL")
    parser.add_argument("--count", type=int, default=500, help="Number of labeled images to add")
    parser.add_argument("--batch-size", type=int, default=50, help="Samples requested per endpoint call")
    parser.add_argument("--output", default="data/text")
    parser.add_argument("--delay", type=float, default=0.1, help="Seconds between batch requests")
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be greater than zero")
    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero")
    try:
        collect(args.url, args.count, args.output, args.delay, args.batch_size)
    except PlatformRateLimitError as exc:
        print(
            "平台请求异常：{}。如需补足本次采集数量，请将 --count 改为剩余数量后重试。".format(exc),
            file=sys.stderr,
        )
        raise SystemExit(1)
    except PlatformConnectionError as exc:
        print(
            "平台连接异常：{}。已收集文件保留；请确认训练接口可用后重试，必要时调小 --batch-size。".format(exc),
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
