"""Run the local CAPTCHA recognition demonstration."""

import argparse
import os

from captcha_solver.browser import CaptchaBrowser
from captcha_solver.text_model import TextRecognizer
from captcha_solver.vision import SLIDE_CONFIDENCE_THRESHOLD, SLIDE_X_OFFSET


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--browser", choices=("firefox", "chrome", "safari"), default="firefox")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--types", default="slide,rotate,text", help="Comma-separated challenge types")
    parser.add_argument("--text-model", default="models/text/text_recognizer.keras")
    parser.add_argument("--text-vocab", default="models/text/vocab.json")
    parser.add_argument(
        "--rotation-candidate-index",
        type=int,
        default=None,
        help="Choose a locally calibrated candidate index; leave unset to report and skip rotation",
    )
    parser.add_argument("--confidence", type=float, default=0.70)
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
        help="Keep text preview or interactive slide recognition open until Ctrl+C or browser close",
    )
    args = parser.parse_args()

    selected = [value.strip().lower() for value in args.types.split(",") if value.strip()]
    allowed = {"slide", "rotate", "text"}
    unknown = sorted(set(selected) - allowed)
    if unknown or not selected:
        parser.error("--types must contain one or more of slide, rotate, text")
    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1")
    if not 0.0 <= args.slide_confidence <= 1.0:
        parser.error("--slide-confidence must be between 0 and 1")
    if args.preview and selected not in (["text"], ["slide"]):
        parser.error("--preview requires --types text or slide")
    if args.preview and selected == ["text"] and not os.path.isfile(args.text_model):
        parser.error("--preview requires a trained model at {}".format(args.text_model))

    recognizer = None
    if "text" in selected and os.path.isfile(args.text_model):
        recognizer = TextRecognizer.load(args.text_model, args.text_vocab)
    elif "text" in selected:
        print(
            "Text OCR is unavailable until a labeled dataset is trained. "
            "The text card will be skipped."
        )

    browser = CaptchaBrowser(args.browser, args.headless)
    try:
        browser.open(args.url)
        print("Opened {} ({})".format(args.url, browser.driver.title))
        if args.preview:
            try:
                if selected == ["text"]:
                    browser.watch_text_preview(
                        recognizer,
                        confidence_threshold=args.confidence,
                    )
                else:
                    browser.watch_slide_preview(
                        confidence_threshold=args.slide_confidence,
                        x_offset=args.slide_x_offset,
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
                    rotation_candidate_index=args.rotation_candidate_index,
                    confidence_threshold=args.confidence,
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
