"""Selenium adapter for the local three-card CAPTCHA demo."""

import os
import re
import select
import sys
import time
from typing import Optional

from selenium import webdriver
from selenium.common.exceptions import WebDriverException
from selenium.webdriver import ActionChains
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait

from captcha_solver.text_model import TextRecognizer
from captcha_solver.rotate_model import RotateRecognizer
from captcha_solver.vision import (
    SLIDE_CONFIDENCE_THRESHOLD,
    SLIDE_X_OFFSET,
    decode_image_data,
    estimate_rotation_candidates,
    locate_slide_piece,
)


_CARD_SCRIPT = r"""
const type = arguments[0];
const visible = (el) => {
  const style = window.getComputedStyle(el);
  return !!(el.getClientRects().length && style.display !== 'none' && style.visibility !== 'hidden');
};
const isDataImage = (img) => {
  const src = img.currentSrc || img.src || '';
  return src.startsWith('data:image/') && img.complete && img.naturalWidth > 0 && visible(img);
};
const dataImages = Array.from(document.images).filter(isDataImage);
const rotateImages = Array.from(document.querySelectorAll('.rotate-image')).filter((el) => {
  const rect = el.getBoundingClientRect();
  return visible(el) && rect.width >= 140 && rect.width <= 220 &&
    rect.height >= 140 && rect.height <= 220 &&
    /^url\(["']?data:image\//.test(window.getComputedStyle(el).backgroundImage);
});
const dimensions = (root) => Array.from(root.querySelectorAll('img')).filter(isDataImage)
  .map((img) => ({w: img.naturalWidth, h: img.naturalHeight}));
const hasSlider = (root) => Array.from(root.querySelectorAll(
  'input[type="range"], [role="slider"], [class*="slider"], [id*="slider"], [class*="track"], [id*="track"]'
)).some(visible);
const hasTextInput = (root) => Array.from(root.querySelectorAll(
  'input:not([type]), input[type="text"], textarea'
)).some(visible);
const matches = (root) => {
  const dims = dimensions(root);
  if (type === 'slide') {
    return dims.some((d) => d.w >= 250 && d.h >= 130) &&
           dims.some((d) => d.w <= 80 && d.h <= 80) && hasSlider(root);
  }
  if (type === 'rotate') {
    const hasRotationImage = Array.from(root.querySelectorAll('.rotate-image')).some((el) => {
      const rect = el.getBoundingClientRect();
      return visible(el) && rect.width >= 140 && rect.width <= 220 &&
        rect.height >= 140 && rect.height <= 220;
    });
    return hasRotationImage && hasSlider(root);
  }
  if (type === 'text') {
    return dims.some((d) => d.w >= 250 && d.h >= 60 && d.h <= 150) && hasTextInput(root);
  }
  return false;
};
let baseImages = dataImages;
if (type === 'slide') {
  baseImages = dataImages.filter((img) => img.naturalWidth >= 250 && img.naturalHeight >= 130);
} else if (type === 'rotate') {
  baseImages = rotateImages;
} else if (type === 'text') {
  baseImages = dataImages.filter((img) => img.naturalWidth >= 250 &&
    img.naturalHeight >= 60 && img.naturalHeight <= 150);
}
for (const base of baseImages) {
  let node = base.parentElement;
  let depth = 0;
  while (node && node !== document.body && depth < 14) {
    if (matches(node)) return node;
    node = node.parentElement;
    depth += 1;
  }
}
return null;
"""

_ROTATE_IMAGE_SCRIPT = r"""
const visible = (el) => {
  const style = window.getComputedStyle(el), rect = el.getBoundingClientRect();
  return !!(el.getClientRects().length && style.display !== 'none' && style.visibility !== 'hidden' &&
    rect.width > 0 && rect.height > 0);
};
const image = Array.from(arguments[0].querySelectorAll('.rotate-image')).find((el) => {
  const rect = el.getBoundingClientRect();
  return visible(el) && rect.width >= 140 && rect.width <= 220 &&
    rect.height >= 140 && rect.height <= 220;
});
if (!image) return null;
const background = window.getComputedStyle(image).backgroundImage;
const match = background.match(/^url\(["']?(data:image\/[^"')]+)["']?\)$/);
if (!match) return null;
const rect = image.getBoundingClientRect();
return {src: match[1], render_width: rect.width, render_height: rect.height};
"""

_TEXT_FINGERPRINT_SCRIPT = r"""
const image = Array.from(document.images).find((img) => {
  const src = img.currentSrc || img.src || '';
  return src.startsWith('data:image/') && img.complete && img.naturalWidth >= 250 &&
    img.naturalHeight >= 60 && img.naturalHeight <= 150;
});
if (!image) return null;
const src = image.currentSrc || image.src;
let hash = 2166136261;
for (let index = 0; index < src.length; index += 1) {
  hash = Math.imul(hash ^ src.charCodeAt(index), 16777619);
}
return [Math.round(performance.timeOrigin), src.length, hash >>> 0].join(':');
"""

_SLIDE_FINGERPRINT_SCRIPT = r"""
const visible = (img) => {
  const style = window.getComputedStyle(img), rect = img.getBoundingClientRect();
  return !!(img.complete && img.naturalWidth > 0 && rect.width > 0 && rect.height > 0 &&
    style.display !== 'none' && style.visibility !== 'hidden');
};
const background = Array.from(document.querySelectorAll('img.slide-background')).find(visible);
const piece = Array.from(document.querySelectorAll('img.slide-piece')).find(visible);
if (!background || !piece) return null;
const sources = (background.currentSrc || background.src) + '|' + (piece.currentSrc || piece.src);
let hash = 2166136261;
for (let index = 0; index < sources.length; index += 1) {
  hash = Math.imul(hash ^ sources.charCodeAt(index), 16777619);
}
return [sources.length, hash >>> 0].join(':');
"""

_ROTATE_FINGERPRINT_SCRIPT = r"""
const image = Array.from(document.querySelectorAll('.rotate-image')).find((el) => {
  const rect = el.getBoundingClientRect(), style = window.getComputedStyle(el);
  return !!(el.getClientRects().length && style.display !== 'none' && style.visibility !== 'hidden' &&
    rect.width >= 140 && rect.width <= 220 && rect.height >= 140 && rect.height <= 220);
});
if (!image) return null;
const source = window.getComputedStyle(image).backgroundImage;
if (!source.startsWith('url("data:image/') && !source.startsWith("url('data:image/") &&
    !source.startsWith('url(data:image/')) return null;
let hash = 2166136261;
for (let index = 0; index < source.length; index += 1) {
  hash = Math.imul(hash ^ source.charCodeAt(index), 16777619);
}
return [Math.round(performance.timeOrigin), source.length, hash >>> 0].join(':');
"""


class CaptchaBrowser:
    def __init__(self, browser_name: str = "firefox", headless: bool = False):
        browser_name = browser_name.lower()
        if browser_name == "firefox":
            from selenium.webdriver.firefox.options import Options

            options = Options()
            if headless:
                options.add_argument("-headless")
            self.driver = webdriver.Firefox(options=options)
        elif browser_name == "chrome":
            from selenium.webdriver.chrome.options import Options

            options = Options()
            if headless:
                options.add_argument("--headless=new")
            self.driver = webdriver.Chrome(options=options)
        elif browser_name == "safari":
            if headless:
                raise ValueError("Safari WebDriver does not support this script's headless option")
            self.driver = webdriver.Safari()
        else:
            raise ValueError("--browser must be firefox, chrome, or safari")

    def close(self) -> None:
        try:
            self.driver.quit()
        except WebDriverException:
            # The user may have closed the browser window directly.
            pass

    def open(self, url: str) -> None:
        self.driver.get(url)
        WebDriverWait(self.driver, 20).until(
            lambda driver: driver.execute_script("return document.readyState") == "complete"
        )

    def watch_text_preview(
        self,
        text_recognizer: TextRecognizer,
        confidence_threshold: float = 0.70,
        poll_interval: float = 0.5,
    ) -> None:
        print("开始监控文本验证码；检测到刷新或新图片时自动识别，不会提交答案。按 Ctrl+C 停止。")
        last_fingerprint = None
        while True:
            try:
                fingerprint = self.driver.execute_script(_TEXT_FINGERPRINT_SCRIPT)
            except WebDriverException:
                # A full refresh briefly invalidates the active document. If the
                # browser window itself was closed, stop the monitor cleanly.
                try:
                    self.driver.current_window_handle
                except WebDriverException:
                    print("浏览器窗口已关闭，停止监控。")
                    return
                time.sleep(poll_interval)
                continue

            if fingerprint and fingerprint != last_fingerprint:
                last_fingerprint = fingerprint
                print("检测到新的文本验证码，开始识别……")
                try:
                    status = self.solve(
                        "text",
                        text_recognizer=text_recognizer,
                        confidence_threshold=confidence_threshold,
                        dry_run=True,
                        preview_text=True,
                    )
                except Exception as exc:
                    status = "error: {}".format(exc)
                print("text: {}".format(status))
            time.sleep(poll_interval)

    def _browser_connected(self) -> bool:
        try:
            self.driver.current_window_handle
            return True
        except WebDriverException:
            return False

    def _wait_for_any_key(
        self, prompt: str, poll_interval: float, exit_label: str = "滑块识别"
    ) -> bool:
        """Wait for one key while still noticing if the user closes Firefox."""
        sys.stdout.write(prompt)
        sys.stdout.flush()

        use_raw_terminal = os.name == "posix" and sys.stdin.isatty()
        old_terminal_state = None
        terminal_fd = None
        if use_raw_terminal:
            import termios
            import tty

            terminal_fd = sys.stdin.fileno()
            old_terminal_state = termios.tcgetattr(terminal_fd)
            tty.setraw(terminal_fd)

        try:
            while True:
                if not self._browser_connected():
                    print("\nFirefox 已关闭，停止{}。".format(exit_label))
                    return False
                ready, _, _ = select.select([sys.stdin], [], [], poll_interval)
                if not ready:
                    continue
                key = sys.stdin.read(1)
                if not key or key in ("\x03", "\x04"):
                    return False
                return True
        finally:
            if old_terminal_state is not None:
                import termios

                termios.tcsetattr(terminal_fd, termios.TCSADRAIN, old_terminal_state)
            print()

    def _wait_for_slide_fingerprint(self, poll_interval: float) -> Optional[str]:
        while self._browser_connected():
            try:
                fingerprint = self.driver.execute_script(_SLIDE_FINGERPRINT_SCRIPT)
            except WebDriverException:
                if not self._browser_connected():
                    return None
                time.sleep(poll_interval)
                continue
            if fingerprint:
                return fingerprint
            time.sleep(poll_interval)
        return None

    def _wait_for_rotate_fingerprint(self, poll_interval: float) -> Optional[str]:
        while self._browser_connected():
            try:
                fingerprint = self.driver.execute_script(_ROTATE_FINGERPRINT_SCRIPT)
            except WebDriverException:
                if not self._browser_connected():
                    return None
                time.sleep(poll_interval)
                continue
            if fingerprint:
                return fingerprint
            time.sleep(poll_interval)
        return None

    def watch_slide_preview(
        self,
        confidence_threshold: float = SLIDE_CONFIDENCE_THRESHOLD,
        x_offset: int = SLIDE_X_OFFSET,
        dry_run: bool = False,
        poll_interval: float = 0.5,
    ) -> None:
        """Wait for keypresses, handle one slide challenge, and watch for refreshes."""
        print("等待页面中的滑动验证码就绪……")
        fingerprint = self._wait_for_slide_fingerprint(poll_interval)
        if not fingerprint:
            print("Firefox 已关闭，停止滑块识别。")
            return

        print("滑动验证码已就绪；不会自动识别。")
        while True:
            if not self._wait_for_any_key(
                "按任意键开始本轮识别（Ctrl+C 退出）：", poll_interval
            ):
                if self._browser_connected():
                    print("收到退出键，停止滑块识别。")
                return

            current_fingerprint = self._wait_for_slide_fingerprint(poll_interval)
            if not current_fingerprint:
                print("Firefox 已关闭，停止滑块识别。")
                return
            if current_fingerprint != fingerprint:
                fingerprint = current_fingerprint
                print("检测到新的滑动挑战，开始识别。")

            try:
                status = self.solve(
                    "slide",
                    slide_confidence_threshold=confidence_threshold,
                    slide_x_offset=x_offset,
                    dry_run=dry_run,
                )
            except WebDriverException:
                if not self._browser_connected():
                    print("Firefox 已关闭，停止滑块识别。")
                    return
                status = "error: Selenium 与页面交互失败"
            except Exception as exc:
                status = "error: {}".format(exc)
            print("slide: {}".format(status))

            print("等待滑动挑战刷新……")
            while self._browser_connected():
                try:
                    refreshed_fingerprint = self.driver.execute_script(
                        _SLIDE_FINGERPRINT_SCRIPT
                    )
                except WebDriverException:
                    if not self._browser_connected():
                        break
                    time.sleep(poll_interval)
                    continue
                if refreshed_fingerprint and refreshed_fingerprint != fingerprint:
                    fingerprint = refreshed_fingerprint
                    print("检测到滑动挑战已刷新。")
                    break
                time.sleep(poll_interval)
            else:
                print("Firefox 已关闭，停止滑块识别。")
                return

            if not self._browser_connected():
                print("Firefox 已关闭，停止滑块识别。")
                return

    def watch_rotate_preview(
        self,
        rotation_recognizer: Optional[RotateRecognizer],
        rotation_candidate_index: Optional[int] = None,
        confidence_threshold: float = 0.40,
        border_confidence_threshold: float = 0.15,
        dry_run: bool = False,
        poll_interval: float = 0.5,
    ) -> None:
        """Wait for a key per rotation challenge and monitor image refreshes."""
        print("等待页面中的旋转验证码就绪……")
        fingerprint = self._wait_for_rotate_fingerprint(poll_interval)
        if not fingerprint:
            print("Firefox 已关闭，停止旋转识别。")
            return

        print("旋转验证码已就绪；不会自动开始识别。")
        while True:
            if not self._wait_for_any_key(
                "按任意键开始本轮旋转识别（Ctrl+C 退出）：",
                poll_interval,
                exit_label="旋转识别",
            ):
                if self._browser_connected():
                    print("收到退出键，停止旋转识别。")
                return

            current_fingerprint = self._wait_for_rotate_fingerprint(poll_interval)
            if not current_fingerprint:
                print("Firefox 已关闭，停止旋转识别。")
                return
            if current_fingerprint != fingerprint:
                fingerprint = current_fingerprint
                print("检测到新的旋转挑战，开始识别。")

            try:
                status = self.solve(
                    "rotate",
                    rotation_recognizer=rotation_recognizer,
                    rotation_candidate_index=rotation_candidate_index,
                    rotation_confidence_threshold=confidence_threshold,
                    rotation_border_confidence_threshold=border_confidence_threshold,
                    dry_run=dry_run,
                )
            except WebDriverException:
                if not self._browser_connected():
                    print("Firefox 已关闭，停止旋转识别。")
                    return
                status = "error: Selenium 与页面交互失败"
            except Exception as exc:
                status = "error: {}".format(exc)
            print("rotate: {}".format(status))

            if dry_run:
                print("dry-run 未拖动滑块；如需下一轮，请在 Firefox 中刷新挑战。")
            print("等待旋转挑战刷新……")
            while self._browser_connected():
                try:
                    refreshed_fingerprint = self.driver.execute_script(
                        _ROTATE_FINGERPRINT_SCRIPT
                    )
                except WebDriverException:
                    if not self._browser_connected():
                        break
                    time.sleep(poll_interval)
                    continue
                if refreshed_fingerprint and refreshed_fingerprint != fingerprint:
                    fingerprint = refreshed_fingerprint
                    print("检测到旋转挑战已刷新。")
                    break
                time.sleep(poll_interval)
            else:
                print("Firefox 已关闭，停止旋转识别。")
                return

            if not self._browser_connected():
                print("Firefox 已关闭，停止旋转识别。")
                return

    def solve(
        self,
        challenge_type: str,
        text_recognizer: Optional[TextRecognizer] = None,
        rotation_recognizer: Optional[RotateRecognizer] = None,
        rotation_candidate_index: Optional[int] = None,
        confidence_threshold: float = 0.70,
        rotation_confidence_threshold: float = 0.40,
        rotation_border_confidence_threshold: float = 0.15,
        slide_confidence_threshold: float = SLIDE_CONFIDENCE_THRESHOLD,
        slide_x_offset: int = SLIDE_X_OFFSET,
        dry_run: bool = False,
        preview_text: bool = False,
    ) -> str:
        card = WebDriverWait(self.driver, 15).until(
            lambda driver: driver.execute_script(_CARD_SCRIPT, challenge_type)
        )
        images = self._data_images(card)

        if challenge_type == "slide":
            background = self._select_image(images, lambda item: item["width"] >= 250 and item["height"] >= 130)
            piece = self._select_image(images, lambda item: item["width"] <= 80 and item["height"] <= 80)
            piece_top = int(
                round(
                    (piece["top"] - background["top"])
                    * background["height"]
                    / float(max(1.0, background["render_height"]))
                )
            )
            result = locate_slide_piece(
                decode_image_data(background["src"]),
                decode_image_data(piece["src"]),
                piece_top=piece_top,
                x_offset=slide_x_offset,
            )
            print(
                "slide: target=({}, {}), piece_top={}, x_offset={}px, score={:.3f}, alternate={:.3f}, confidence={:.3f}".format(
                    result.x,
                    result.y,
                    piece_top,
                    slide_x_offset,
                    result.score,
                    result.alternate_score,
                    result.confidence,
                )
            )
            if result.score < 0.15 or result.confidence < slide_confidence_threshold:
                return "skipped: uncertain slide match"
            ratio = result.x / float(max(1, background["width"] - piece["width"]))
            if not dry_run:
                self._move_slider(card, ratio)
                # The slide card validates when the draggable knob is released;
                # it has no separate submit button.
                self._print_card_result(card)
            return (
                "dry-run: slide positioned"
                if dry_run
                else "dragged slide; page verification is triggered on release"
            )

        if challenge_type == "rotate":
            image = self.driver.execute_script(_ROTATE_IMAGE_SCRIPT, card)
            if not image:
                raise RuntimeError("Could not read the rotation image from its CSS background")
            pixels = decode_image_data(image["src"])
            result = estimate_rotation_candidates(pixels)
            print(
                "rotate: border orientation={:.1f}°, candidates={}°, confidence={:.3f}".format(
                    result.border_orientation_deg,
                    ", ".join("{:.1f}".format(value) for value in result.correction_candidates_deg)
                    or "none in slider range",
                    result.confidence,
                )
            )
            if result.confidence < rotation_border_confidence_threshold:
                return "skipped: uncertain rotation border estimate"
            if rotation_candidate_index is not None:
                if not 0 <= rotation_candidate_index < len(result.correction_candidates_deg):
                    return "skipped: rotation candidate index is out of range"
                correction = result.correction_candidates_deg[rotation_candidate_index]
            elif rotation_recognizer is not None:
                prediction = rotation_recognizer.predict(pixels, result)
                print(
                    "rotate: CNN correction={:.1f}°, confidence={:.3f}, candidate scores={}".format(
                        prediction.correction_deg,
                        prediction.confidence,
                        ", ".join("{:.3f}".format(score) for score in prediction.candidate_scores),
                    )
                )
                if prediction.confidence < rotation_confidence_threshold:
                    return "skipped: rotation CNN confidence below threshold"
                correction = prediction.correction_deg
            else:
                return "skipped: train a rotation CNN first"
            ratio = correction / 300.0
            if not dry_run:
                self._move_slider(card, ratio)
                # The rotate card validates the correction on pointerup.
                self._print_card_result(card)
            return (
                "dry-run: rotation correction {:.1f}°".format(correction)
                if dry_run
                else "dragged rotation slider; page verification is triggered on release"
            )

        if challenge_type == "text":
            if text_recognizer is None:
                return "skipped: train a text model first"
            image = self._select_image(images, lambda item: item["width"] >= 250 and item["height"] <= 150)
            text, confidence = text_recognizer.predict(decode_image_data(image["src"]))
            print("text: prediction={}, confidence={:.3f}".format(text, confidence))
            if confidence < confidence_threshold and not preview_text:
                return "skipped: OCR confidence below threshold"
            if preview_text:
                self._enter_text(card, text)
                self._show_text_preview(card, text, confidence, confidence < confidence_threshold)
                return "preview: prediction shown in browser; answer was not submitted"
            if not dry_run:
                self._enter_text(card, text)
                self._submit(card)
                self._print_card_result(card)
            return "dry-run: OCR prediction {}".format(text) if dry_run else "submitted OCR answer"

        raise ValueError("Unsupported CAPTCHA type: {}".format(challenge_type))

    def _data_images(self, card):
        return self.driver.execute_script(
            """
            return Array.from(arguments[0].querySelectorAll('img')).map((img) => {
                const rect = img.getBoundingClientRect();
                return {img, rect};
              })
              .filter(({img, rect}) => (img.currentSrc || img.src || '').startsWith('data:image/') &&
                img.complete && img.naturalWidth > 0 && img.naturalHeight > 0 &&
                rect.width > 0 && rect.height > 0)
              .map(({img, rect}) => ({element: img, width: img.naturalWidth, height: img.naturalHeight,
                render_width: rect.width, render_height: rect.height, left: rect.left, top: rect.top,
                src: img.currentSrc || img.src}));
            """,
            card,
        )

    @staticmethod
    def _select_image(images, predicate):
        for image in images:
            if predicate(image):
                return image
        raise RuntimeError("Could not find the expected challenge image in its card")

    def _move_slider(self, card, target_ratio: float) -> None:
        target_ratio = max(0.0, min(1.0, float(target_ratio)))
        controls = card.find_elements(By.CSS_SELECTOR, 'input[type="range"], [role="slider"]')
        if not controls:
            controls = card.find_elements(
                By.CSS_SELECTOR,
                '[class*="handle"], [id*="handle"], [class*="thumb"], [id*="thumb"], '
                '[class*="knob"], [id*="knob"]',
            )
        if not controls:
            raise RuntimeError("No visible slider handle found in the CAPTCHA card")
        control = next((item for item in controls if item.is_displayed()), None)
        if control is None:
            raise RuntimeError("Slider handle is not visible")
        bounds = control.rect
        width = int(bounds.get("width", 0))
        is_range = (control.tag_name or "").lower() == "input" and (
            (control.get_attribute("type") or "").lower() == "range"
        )
        control_is_track = is_range or width >= 80

        # Reset native ranges to their minimum. For custom thumb elements, start
        # from their current position and measure the containing horizontal track.
        try:
            control.send_keys(Keys.HOME)
        except WebDriverException:
            pass
        if control_is_track and width >= 24:
            track_width = width
            handle_width = 16
            start_offset = -width // 2 + handle_width // 2
        else:
            track = self.driver.execute_script(
                """
                const handle = arguments[0], root = arguments[1];
                const handleRect = handle.getBoundingClientRect();
                let node = handle.parentElement;
                while (node && root.contains(node)) {
                  const rect = node.getBoundingClientRect();
                  if (rect.width >= Math.max(handleRect.width * 3, 80) && rect.height < 80) return node;
                  node = node.parentElement;
                }
                return null;
                """,
                control,
                card,
            )
            track_width = int(track.rect.get("width", 0)) if track is not None else width
            handle_width = max(8, width)
            start_offset = 0
        if track_width < 24:
            raise RuntimeError("Slider track is too narrow to drag safely")
        drag_distance = int(round(max(0, track_width - handle_width) * target_ratio))
        steps = max(8, min(28, int(abs(drag_distance) / 7) + 1))
        actions = ActionChains(self.driver)
        if control_is_track and width >= 24:
            actions.move_to_element_with_offset(control, start_offset, 0).click_and_hold()
        else:
            actions.move_to_element(control).click_and_hold()
        moved = 0
        for index in range(1, steps + 1):
            progress = index / float(steps)
            eased = progress * progress * (3.0 - 2.0 * progress)
            position = int(round(drag_distance * eased))
            delta = position - moved
            if delta:
                actions.move_by_offset(delta, 0).pause(0.025)
            moved = position
        actions.release().perform()

    def _enter_text(self, card, text: str) -> None:
        candidates = card.find_elements(
            By.CSS_SELECTOR, 'input:not([type]), input[type="text"], textarea'
        )
        field = next((item for item in candidates if item.is_displayed() and item.is_enabled()), None)
        if field is None:
            raise RuntimeError("No text input found in the CAPTCHA card")
        field.clear()
        field.send_keys(text)

    def _show_text_preview(self, card, text: str, confidence: float, low_confidence: bool) -> None:
        self.driver.execute_script(
            """
            const card = arguments[0], text = arguments[1], confidence = arguments[2];
            const lowConfidence = arguments[3];
            const oldBadge = card.querySelector('[data-captcha-solver-preview="true"]');
            if (oldBadge) oldBadge.remove();
            const badge = document.createElement('div');
            badge.dataset.captchaSolverPreview = 'true';
            badge.textContent = '模型识别：' + text + '　置信度：' + (confidence * 100).toFixed(1) + '%' +
              (lowConfidence ? '　低置信度' : '') + '　未提交';
            badge.style.cssText = 'display:block;box-sizing:border-box;margin-top:8px;padding:8px 10px;' +
              'border:1px solid ' + (lowConfidence ? '#d99000' : '#228b5a') + ';border-radius:5px;' +
              'background:' + (lowConfidence ? '#fff8e7' : '#effaf4') + ';color:#222;' +
              'font:14px/1.4 -apple-system,BlinkMacSystemFont,sans-serif;';
            const field = card.querySelector('input:not([type]), input[type="text"], textarea');
            if (field && field.parentElement) field.parentElement.appendChild(badge);
            else card.appendChild(badge);
            """,
            card,
            text,
            confidence,
            low_confidence,
        )

    def _submit(self, card) -> None:
        buttons = card.find_elements(
            By.CSS_SELECTOR, 'button, input[type="submit"], [role="button"]'
        )
        submit_words = re.compile(r"提交|验证|确认|校验|submit|verify|confirm", re.IGNORECASE)
        for button in buttons:
            if not button.is_displayed() or not button.is_enabled():
                continue
            label = (button.text or button.get_attribute("value") or "").strip()
            if submit_words.search(label):
                button.click()
                return
        forms = card.find_elements(By.TAG_NAME, "form")
        if forms:
            forms[0].submit()
            return
        raise RuntimeError("Could not find a submit button in the CAPTCHA card")

    def _print_card_result(self, card) -> None:
        time.sleep(0.4)
        try:
            message = self.driver.execute_script(
                "return (arguments[0].innerText || '').trim()", card
            )
        except WebDriverException:
            message = "The card refreshed after submission."
        if message:
            print("page: {}".format(" ".join(message.split())[:240]))

