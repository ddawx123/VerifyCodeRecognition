"""Collect and train an isolated text CAPTCHA model profile."""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from captcha_solver.collect_text import (
    PlatformConnectionError,
    PlatformRateLimitError,
    collect,
)
from captcha_solver.text_model import DEFAULT_ALPHABET
from captcha_solver.train_text import train


ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _read_label_files(csv_paths):
    grouped = defaultdict(list)
    seen_images = set()
    source_counts = {}
    for csv_path_value in csv_paths:
        csv_path = Path(csv_path_value).expanduser().resolve()
        if not csv_path.is_file():
            raise FileNotFoundError("Labels CSV does not exist: {}".format(csv_path))
        count = 0
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or "filename" not in reader.fieldnames or "text" not in reader.fieldnames:
                raise ValueError("{} must contain filename and text columns".format(csv_path))
            for line, row in enumerate(reader, start=2):
                label = (row.get("text") or "").strip().upper()
                if not label:
                    continue
                filename = (row.get("filename") or "").strip()
                if not filename:
                    raise ValueError("{} line {} has an empty filename".format(csv_path, line))
                image_path = Path(filename).expanduser()
                if not image_path.is_absolute():
                    image_path = csv_path.parent / image_path
                image_path = image_path.resolve()
                if not image_path.is_file():
                    raise FileNotFoundError(
                        "{} line {} points to a missing image: {}".format(csv_path, line, image_path)
                    )
                identity = str(image_path)
                if identity in seen_images:
                    continue
                seen_images.add(identity)
                grouped[len(label)].append((image_path, label))
                count += 1
        source_counts[str(csv_path)] = count
    if not grouped:
        raise ValueError("No labeled images were found")
    return grouped, source_counts


def _infer_alphabet(rows):
    observed = {character for _, label in rows for character in label}
    ordered = [character for character in DEFAULT_ALPHABET if character in observed]
    ordered.extend(sorted(observed - set(DEFAULT_ALPHABET)))
    return "".join(ordered)


def _count_labeled_samples(csv_path):
    if not csv_path.is_file():
        return 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "text" not in reader.fieldnames:
            raise ValueError("{} must contain a text column".format(csv_path))
        return sum(1 for row in reader if (row.get("text") or "").strip())


def _write_group_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("filename", "text"))
        writer.writeheader()
        for image_path, label in rows:
            writer.writerow({"filename": str(image_path), "text": label})


def _check_profile_note(profile_file, config_note):
    if not profile_file.exists():
        return
    previous = json.loads(profile_file.read_text(encoding="utf-8"))
    previous_note = previous.get("config_note", "")
    if previous_note != config_note:
        raise ValueError(
            "Profile {} was already recorded with a different config note. "
            "Use a new --profile name for a different backend configuration.".format(
                profile_file.parent.name
            )
        )


def run_profile(args):
    if not PROFILE_PATTERN.fullmatch(args.profile) or args.profile in (".", ".."):
        raise ValueError("--profile must be a simple name using letters, digits, '.', '_' or '-'")
    if args.count is not None and args.count <= 0:
        raise ValueError("--count must be greater than zero")
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("--validation-fraction must be between 0 and 1")
    if args.test_fraction is None:
        args.test_fraction = 0.0 if args.test_labels else 0.2
    if not 0.0 <= args.test_fraction < 1.0:
        raise ValueError("--test-fraction must be between 0 and 1")
    if args.test_labels and args.test_fraction:
        raise ValueError("Set --test-fraction 0 when using --test-labels")
    if args.validation_fraction + args.test_fraction >= 1.0:
        raise ValueError("validation and test fractions must sum to less than 1")

    data_dir = ROOT / "data/text_profiles" / args.profile
    profile_model_dir = ROOT / "models/text_profiles" / args.profile
    data_dir.mkdir(parents=True, exist_ok=True)
    data_profile_file = data_dir / "profile.json"
    _check_profile_note(data_profile_file, args.config_note)
    if not data_profile_file.exists():
        data_profile_file.write_text(
            json.dumps(
                {
                    "profile": args.profile,
                    "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "config_note": args.config_note,
                    "status": "collecting_or_preparing",
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    if args.count is not None:
        labels_path = data_dir / "labels.csv"
        existing_count = _count_labeled_samples(labels_path)
        if existing_count < args.count:
            remaining = args.count - existing_count
            print(
                "Profile {}: 已有 {} 张，继续采集 {} 张以达到目标 {} 张。".format(
                    args.profile, existing_count, remaining, args.count
                ),
                flush=True,
            )
            collect(
                args.url,
                remaining,
                str(data_dir),
                args.delay,
                args.collect_batch_size,
            )
        else:
            print(
                "Profile {}: 已有 {} 张，达到 --count {} 的目标；跳过采集。".format(
                    args.profile, existing_count, args.count
                ),
                flush=True,
            )
        csv_paths = [str(labels_path)]
    else:
        csv_paths = args.labels

    grouped, source_counts = _read_label_files(csv_paths)
    test_grouped = {}
    test_source_counts = {}
    if args.test_labels:
        test_grouped, test_source_counts = _read_label_files(args.test_labels)
        extra_lengths = sorted(set(test_grouped) - set(grouped))
        if extra_lengths:
            raise ValueError(
                "External test data has lengths without training samples: {}".format(
                    extra_lengths
                )
            )
    run_id = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    model_dir = profile_model_dir / run_id
    model_dir.mkdir(parents=True, exist_ok=True)
    prepared_dir = data_dir / "prepared"
    lengths = []
    profile_models = []
    for length in sorted(grouped):
        rows = grouped[length]
        if args.alphabet:
            alphabet = args.alphabet
        else:
            alphabet = _infer_alphabet(rows)
        if not alphabet or len(set(alphabet)) != len(alphabet):
            raise ValueError("Alphabet must be non-empty and contain unique characters")
        unknown = sorted({char for _, label in rows for char in label} - set(alphabet))
        if unknown:
            raise ValueError(
                "Length {} labels contain characters outside --alphabet: {}".format(
                    length, "".join(unknown)
                )
            )

        labels_path = prepared_dir / "labels_length_{}.csv".format(length)
        _write_group_csv(labels_path, rows)
        test_labels_path = None
        if length in test_grouped:
            test_labels_path = prepared_dir / "test_labels_length_{}.csv".format(length)
            _write_group_csv(test_labels_path, test_grouped[length])
        output_dir = model_dir / "length_{}".format(length)
        run_seed = args.seed + length
        print(
            "Profile {}: {} samples, length {}, {} classes.".format(
                args.profile, len(rows), length, len(alphabet)
            ),
            flush=True,
        )
        metrics = train(
            labels_csv=str(labels_path),
            output_dir=str(output_dir),
            epochs=args.epochs,
            batch_size=args.batch_size,
            validation_fraction=args.validation_fraction,
            seed=run_seed,
            alphabet=alphabet,
            test_fraction=args.test_fraction,
            initial_model=args.initial_model,
            learning_rate=args.learning_rate,
            test_labels_csv=str(test_labels_path) if test_labels_path else None,
        )
        lengths.append({"text_length": length, "samples": len(rows), "alphabet": alphabet})
        profile_models.append(
            {
                "text_length": length,
                "alphabet": alphabet,
                "model": str((output_dir / "text_recognizer.keras").relative_to(ROOT)),
                "vocabulary": str((output_dir / "vocab.json").relative_to(ROOT)),
                "metrics": str((output_dir / "metrics.json").relative_to(ROOT)),
                "test": metrics["test"],
            }
        )

    profile = {
        "profile": args.profile,
        "run_id": run_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "config_note": args.config_note,
        "source_labels": source_counts,
        "test_source_labels": test_source_counts,
        "length_groups": lengths,
        "models": profile_models,
        "training": {
            "epochs_max": args.epochs,
            "batch_size": args.batch_size,
            "validation_fraction": args.validation_fraction,
            "test_fraction": args.test_fraction,
            "test_labels": args.test_labels,
            "initial_model": args.initial_model,
            "seed": args.seed,
        },
    }
    data_profile_file.write_text(
        json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (model_dir / "profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    profile_model_dir.mkdir(parents=True, exist_ok=True)
    (profile_model_dir / "profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Saved profile manifest: {}".format(profile_model_dir / "profile.json"), flush=True)
    for entry in profile_models:
        print(
            "Length {} model: {} (CLI vocab: {})".format(
                entry["text_length"], entry["model"], entry["vocabulary"]
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="Name for this CAPTCHA configuration")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--count",
        type=int,
        help="Target total labeled sample count for this profile; resumes partial collections",
    )
    source.add_argument(
        "--labels",
        action="append",
        help="Existing labels.csv; repeat to combine datasets from multiple configurations",
    )
    parser.add_argument(
        "--test-labels",
        action="append",
        help="External held-out labels.csv; repeat to combine held-out configurations",
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--collect-batch-size", type=int, default=50)
    parser.add_argument("--delay", type=float, default=0.1)
    parser.add_argument(
        "--config-note",
        required=True,
        help="Snapshot of length, character set, and interference settings for this profile",
    )
    parser.add_argument(
        "--alphabet",
        default=None,
        help="Allowed character sequence; default infers characters observed in each length group",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=None,
        help="Random test split; defaults to 20%%, or 0 when --test-labels is provided",
    )
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--initial-model", help="Optional source model for compatible-layer fine-tuning")
    parser.add_argument("--learning-rate", type=float)
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.collect_batch_size <= 0:
        parser.error("epochs, batch sizes must be positive")
    try:
        run_profile(args)
    except PlatformRateLimitError as exc:
        print("平台请求异常：{}".format(exc), file=sys.stderr)
        print(
            "已落盘样本保留；使用同一 --profile 和 --count 重跑会从已有数量续采。",
            file=sys.stderr,
        )
        raise SystemExit(1)
    except PlatformConnectionError as exc:
        print("训练接口连接异常：{}".format(exc), file=sys.stderr)
        print(
            "已落盘样本保留；使用同一 --profile 和 --count 重跑会续采。若仍频繁断连，可加 --collect-batch-size 10。",
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
