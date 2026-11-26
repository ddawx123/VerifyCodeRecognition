"""Run the local CAPTCHA recognition demonstration."""

import argparse
import os

from captcha_solver.browser import CaptchaBrowser
from captcha_solver.rotate_model import DEFAULT_ROTATE_MODEL, RotateRecognizer
from captcha_solver.text_model import TextRecognizer
from captcha_solver.vision import SLIDE_CONFIDENCE_THRESHOLD, SLIDE_X_OFFSET


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--browser", choices=("firefox", "chrome", "safari"), default="firefox")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--types", default="slide,rotate,text", help="Comma-separated challenge types")
    parser.add_argument(
        "--text-model",
        action="append",
        help="Text model path; repeat to average predictions from multiple models",
    )
    parser.add_argument("--text-vocab", default="models/text/vocab.json")
    parser.add_argument("--rotate-model", default=DEFAULT_ROTATE_MODEL)
    parser.add_argument(
        "--rotation-candidate-index",
        type=int,
        default=None,
        help="Force a Hough candidate index for rotation debugging; CNN is used by default",
    )
    parser.add_argument("--confidence", type=float, default=0.70)
    parser.add_argument(
        "--rotation-confidence",
        type=float,
        default=0.40,
        help="Minimum CNN score margin for using a rotation prediction",
    )
    parser.add_argument(
        "--rotation-border-confidence",
        type=float,
        default=0.15,
        help="Minimum OpenCV border confidence for using rotation candidates",
    )
    parser.add_argument(
        "--slide-confidence",
        type=float,
        default=SLIDE_CONFIDENCE_THRESHOLD,
        help="Minimum confidence for moving the slide CAPTCHA (calibrated on labeled local samples)",
    )
    parser.add_argument(
        "--slide-x-offset",
        type=int,
        default=SLIDE_X_OFFSET,
        help="Pixel correction for the slide edge-match coordinate (default calibrated value: -2)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Recognize and print without submitting")
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Keep a text, slide, or rotation preview session open until Ctrl+C or browser close",
    )
    args = parser.parse_args()
    if not args.text_model:
        args.text_model = ["models/text/text_recognizer.keras"]

    selected = [value.strip().lower() for value in args.types.split(",") if value.strip()]
    allowed = {"slide", "rotate", "text"}
    unknown = sorted(set(selected) - allowed)
    if unknown or not selected:
        parser.error("--types must contain one or more of slide, rotate, text")
    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1")
    if not 0.0 <= args.rotation_confidence <= 1.0:
        parser.error("--rotation-confidence must be between 0 and 1")
    if not 0.0 <= args.rotation_border_confidence <= 1.0:
        parser.error("--rotation-border-confidence must be between 0 and 1")
    if not 0.0 <= args.slide_confidence <= 1.0:
        parser.error("--slide-confidence must be between 0 and 1")
    if args.preview and selected not in (["text"], ["slide"], ["rotate"]):
        parser.error("--preview requires exactly one of --types text, slide, or rotate")
    if args.preview and selected == ["text"]:
        missing_models = [path for path in args.text_model if not os.path.isfile(path)]
        if missing_models:
            parser.error("--preview requires a trained model at {}".format(missing_models[0]))
    if (
        args.preview
        and selected == ["rotate"]
        and not os.path.isfile(args.rotate_model)
        and args.rotation_candidate_index is None
    ):
        parser.error("--preview requires a trained model at {}".format(args.rotate_model))

    recognizer = None
    if "text" in selected and all(os.path.isfile(path) for path in args.text_model):
        recognizer = TextRecognizer.load(args.text_model, args.text_vocab)
    elif "text" in selected:
        print(
            "Text OCR is unavailable until a labeled dataset is trained. "
            "The text card will be skipped."
        )

    rotation_recognizer = None
    if "rotate" in selected and os.path.isfile(args.rotate_model):
        rotation_recognizer = RotateRecognizer.load(args.rotate_model)
    elif "rotate" in selected and args.rotation_candidate_index is None:
        print(
            "Rotation CNN is unavailable until a labeled dataset is trained. "
            "The rotate card will be skipped."
        )

    browser = CaptchaBrowser(args.browser, args.headless)
    try:
        browser.open(args.url)
        print("Opened {} ({})".format(args.url, browser.driver.title))
        if "text" in selected and recognizer is not None:
            print(
                "Text model: {} (architecture={})".format(
                    ", ".join(os.path.abspath(path) for path in args.text_model),
                    recognizer.architecture,
                )
            )
        if args.preview:
            try:
                if selected == ["text"]:
                    browser.watch_text_preview(
                        recognizer,
                        confidence_threshold=args.confidence,
                    )
                elif selected == ["slide"]:
                    browser.watch_slide_preview(
                        confidence_threshold=args.slide_confidence,
                        x_offset=args.slide_x_offset,
                        dry_run=args.dry_run,
                    )
                else:
                    browser.watch_rotate_preview(
                        rotation_recognizer,
                        rotation_candidate_index=args.rotation_candidate_index,
                        confidence_threshold=args.rotation_confidence,
                        border_confidence_threshold=args.rotation_border_confidence,
                        dry_run=args.dry_run,
                    )
            except KeyboardInterrupt:
                print("\n停止验证码预览。")
            return
        for challenge_type in selected:
            try:
                status = browser.solve(
                    challenge_type,
                    text_recognizer=recognizer,
                    rotation_recognizer=rotation_recognizer,
                    rotation_candidate_index=args.rotation_candidate_index,
                    confidence_threshold=args.confidence,
                    rotation_confidence_threshold=args.rotation_confidence,
                    rotation_border_confidence_threshold=args.rotation_border_confidence,
                    slide_confidence_threshold=args.slide_confidence,
                    slide_x_offset=args.slide_x_offset,
                    dry_run=args.dry_run,
                    preview_text=args.preview,
                )
            except Exception as exc:
                status = "error: {}".format(exc)
            print("{}: {}".format(challenge_type, status))
    finally:
        browser.close()


if __name__ == "__main__":
    main()
