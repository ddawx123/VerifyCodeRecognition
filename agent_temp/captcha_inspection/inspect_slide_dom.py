"""Inspect the locally authorized slide CAPTCHA DOM for Selenium selectors."""

import json
import os
import sys

sys.path.insert(0, os.getcwd())
from captcha_solver.browser import CaptchaBrowser, _CARD_SCRIPT
from selenium.webdriver.support.ui import WebDriverWait


browser = CaptchaBrowser("firefox")
try:
    browser.open("http://127.0.0.1:8000")
    print("title:", browser.driver.title, "url:", browser.driver.current_url)
    print(
        "scripts:",
        json.dumps(
            browser.driver.execute_script(
                "return Array.from(document.scripts).map(s => ({src: s.src, inline: (s.textContent || '').slice(0, 500)}))"
            ),
            ensure_ascii=False,
            indent=2,
        ),
    )
    try:
        card = WebDriverWait(browser.driver, 15).until(
            lambda driver: driver.execute_script(_CARD_SCRIPT, "slide")
        )
    except Exception:
        card = None
    print("card found:", card is not None)
    script_details = browser.driver.execute_async_script(
        """
        const done = arguments[0];
        fetch('/static/js/captcha.js').then((response) => response.text()).then((text) => {
          const terms = ['slide-knob', 'pointerup', 'mouseup', 'validate', 'verify', 'submit'];
          const snippets = {};
          for (const term of terms) {
            const index = text.toLowerCase().indexOf(term);
            snippets[term] = index < 0 ? null : text.slice(Math.max(0, index - 180), index + 350);
          }
          done({length: text.length, snippets});
        }).catch((error) => done({error: String(error)}));
        """
    )
    print("slide script snippets:", json.dumps(script_details, ensure_ascii=False, indent=2))
    print(
        "page state:",
        json.dumps(
            browser.driver.execute_script(
                """
                return {text: (document.body.innerText || '').slice(0, 1200),
                  images: Array.from(document.images).map((img) => ({src: (img.currentSrc || img.src || '').slice(0, 50),
                    w: img.naturalWidth, h: img.naturalHeight, complete: img.complete,
                    rect: {w: Math.round(img.getBoundingClientRect().width), h: Math.round(img.getBoundingClientRect().height)}})),
                  controls: Array.from(document.querySelectorAll('input,button,a,[role], [onclick], [class*="slider"], [class*="track"]'))
                    .map((el) => ({tag: el.tagName.toLowerCase(), type: el.type || '', role: el.getAttribute('role') || '',
                      class: String(el.className || ''), text: (el.innerText || '').trim().slice(0, 50)})).slice(0, 80)};
                """
            ),
            ensure_ascii=False,
            indent=2,
        ),
    )
    if card is not None:
        nodes = browser.driver.execute_script(
            """
            const card = arguments[0];
            return Array.from(card.querySelectorAll('*')).filter((el) => {
              const style = getComputedStyle(el), rect = el.getBoundingClientRect();
              return el.getClientRects().length && style.display !== 'none' &&
                style.visibility !== 'hidden' && rect.width > 0 && rect.height > 0;
            }).map((el) => {
              const r = el.getBoundingClientRect(), s = getComputedStyle(el);
              return {tag: el.tagName.toLowerCase(), id: el.id || '', class: String(el.className || ''),
                role: el.getAttribute('role') || '', type: el.getAttribute('type') || '',
                aria: el.getAttribute('aria-label') || '', cursor: s.cursor,
                pointerEvents: s.pointerEvents, text: (el.innerText || '').trim().slice(0, 70),
                rect: {x: Math.round(r.x), y: Math.round(r.y), width: Math.round(r.width), height: Math.round(r.height)}};
            });
            """,
            card,
        )
        print(json.dumps(nodes, ensure_ascii=False, indent=2))
finally:
    browser.close()
