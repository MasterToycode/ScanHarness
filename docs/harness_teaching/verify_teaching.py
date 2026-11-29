"""Focused QA for the teaching page: interactions, links, layout, screenshots."""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
PAGE = HERE / "index.html"
SHOTS = HERE / "shots"
SHOTS.mkdir(exist_ok=True)

CHECKS: list[dict[str, object]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append({"name": name, "ok": bool(ok), "detail": detail})


def local_links() -> tuple[int, list[str]]:
    text = PAGE.read_text(encoding="utf-8")
    hrefs = re.findall(r'(?:href|src)="([^"]+)"', text)
    bad: list[str] = []
    checked = 0
    for value in hrefs:
        if value.startswith(("data:", "#", "http://", "https://", "mailto:")):
            continue
        if value.startswith("file:///"):
            path = Path(unquote(value.replace("file:///", "")))
        else:
            path = (HERE / value.split("#")[0]).resolve()
        checked += 1
        if not path.exists():
            bad.append(f"{value} -> {path}")
    return checked, bad


def main() -> None:
    text = PAGE.read_text(encoding="utf-8")
    check("html exists", PAGE.is_file(), str(PAGE))
    check("no unresolved placeholders", "__" not in re.sub(r"__[A-Z0-9_]+__", "", text), "")
    check("8 chapter sections", text.count('class="chapter"') == 8, str(text.count('class="chapter"')))
    check("26 bit buttons", text.count('class="bit-cell"') == 26, str(text.count('class="bit-cell"')))
    check("4 real images", text.count('class="gallery"') == 1 and text.count("<img src=\"data:image/png;base64,") == 4, "")
    check("no empty append markers", "APPEND_HERE" not in text, "")
    checked_links, bad_links = local_links()
    check("local links resolve", not bad_links, f"{checked_links} checked; bad={bad_links[:5]}")

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        desktop = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        page = desktop.new_page()
        errors: list[str] = []
        failed: list[str] = []
        page.on("console", lambda m: errors.append(m.text[:300]) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)[:300]))
        page.on("requestfailed", lambda r: failed.append(f"{r.url[:120]} ({r.failure})"))
        page.goto(PAGE.as_uri(), wait_until="load", timeout=60000)
        page.wait_for_timeout(500)
        page.evaluate("document.fonts.ready")

        check("title", "三张地图" in page.title(), page.title())
        check("h1 visible", page.locator("h1").is_visible(), page.locator("h1").inner_text()[:60])
        check("desktop no horizontal overflow", page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1"), "")
        check("no console errors", not errors, str(errors[:3]))
        check("no failed requests", not failed, str(failed[:3]))
        check("all images loaded", page.evaluate("[...document.images].every(i => i.complete && i.naturalWidth > 0)"), "")
        check("js status ready", page.locator("#js-status").inner_text().strip() == "交互已就绪", page.locator("#js-status").inner_text())
        page.locator('.hero-tools a[data-focus=".bit-layers"]').click()
        page.wait_for_timeout(120)
        check("jump bar highlights bit grid", page.locator(".bit-layers").evaluate("el => el.classList.contains('is-flash')"), "")

        # Bit grid interaction: default bit 21; click bit 18.
        check("bit default dirs", page.locator("#bit-dirs").inner_text() == "2097152", page.locator("#bit-dirs").inner_text())
        check("bit default done", page.locator("#bit-done").inner_text() == "0", page.locator("#bit-done").inner_text())
        page.locator('.bit-cell[data-bit="18"]').click()
        page.wait_for_timeout(80)
        check("bit 18 dirs", page.locator("#bit-dirs").inner_text() == "2359296", page.locator("#bit-dirs").inner_text())
        check("bit 18 popcount", page.locator("#bit-pop").inner_text() == "2", page.locator("#bit-pop").inner_text())
        check("bit 18 done", page.locator("#bit-done").inner_text() == "1", page.locator("#bit-done").inner_text())
        page.locator("#bit-reset").click()
        page.wait_for_timeout(80)
        check("bit reset", page.locator("#bit-dirs").inner_text() == "2097152", page.locator("#bit-dirs").inner_text())

        # Flat index calculator.
        page.locator("#calc-go").click()
        page.wait_for_timeout(80)
        calc_text = page.locator("#calc-out").inner_text()
        check("calculator flat 776301", "776301" in calc_text, calc_text)
        check("calculator center", "[-0.85, 0.01, 0.63]" in calc_text, calc_text)
        page.locator("#calc-ix").fill("0")
        page.locator("#calc-iy").fill("0")
        page.locator("#calc-iz").fill("0")
        page.locator("#calc-go").click()
        page.wait_for_timeout(80)
        check("calculator zero", "flat = 0" in page.locator("#calc-out").inner_text(), page.locator("#calc-out").inner_text())

        # Stepper.
        page.locator('.stepper-nav button[data-stage="5"]').click()
        page.wait_for_timeout(80)
        check("stepper active tab", page.locator('.stepper-nav button[aria-selected="true"]').inner_text().startswith("06"), page.locator('.stepper-nav button[aria-selected="true"]').inner_text())
        panel = page.locator("#stepper-panel").inner_text()
        check("stepper stage 6", "06 候选" in panel and "399" in panel, panel[:120])
        page.locator("#step-next").click()
        page.wait_for_timeout(80)
        check("stepper next", "07 VLM" in page.locator("#stepper-panel").inner_text(), page.locator("#stepper-panel").inner_text()[:120])
        page.locator("#step-prev").click()
        page.wait_for_timeout(80)
        check("stepper prev", "06 候选" in page.locator("#stepper-panel").inner_text(), "")

        # Theme toggle.
        before = page.evaluate("document.documentElement.dataset.theme")
        page.locator("#theme-toggle").click()
        page.wait_for_timeout(80)
        after = page.evaluate("document.documentElement.dataset.theme")
        check("theme toggles", before != after, f"{before} -> {after}")
        page.locator("#theme-toggle").click()
        page.wait_for_timeout(80)

        # Screenshots.
        page.screenshot(path=str(SHOTS / "desktop.png"), full_page=True)
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(150)
        page.screenshot(path=str(SHOTS / "desktop-early.png"))
        for section, name in (("maps", "maps"), ("arrays", "arrays"), ("decide", "decide"), ("vlm-in", "vlm"), ("recap", "recap")):
            page.evaluate("(id) => document.getElementById(id).scrollIntoView({block: 'start'})", section)
            page.wait_for_timeout(150)
            page.screenshot(path=str(SHOTS / f"{name}.png"))
        page.evaluate("document.querySelector('.gallery').scrollIntoView({block: 'start'})")
        page.wait_for_timeout(150)
        page.screenshot(path=str(SHOTS / "gallery.png"))
        desktop.close()

        mobile = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=1, is_mobile=True, has_touch=True)
        page = mobile.new_page()
        errors = []
        failed = []
        page.on("console", lambda m: errors.append(m.text[:300]) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)[:300]))
        page.on("requestfailed", lambda r: failed.append(f"{r.url[:120]} ({r.failure})"))
        page.goto(PAGE.as_uri(), wait_until="load", timeout=60000)
        page.wait_for_timeout(400)
        page.screenshot(path=str(SHOTS / "mobile.png"), full_page=True)
        check("mobile no horizontal overflow", page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1"), "")
        check("mobile no console errors", not errors, str(errors[:3]))
        check("mobile no failed requests", not failed, str(failed[:3]))
        check("mobile images loaded", page.evaluate("[...document.images].every(i => i.complete && i.naturalWidth > 0)"), "")
        mobile.close()

        # Width sweep.
        for width in (320, 375, 414, 768, 1280, 1920):
            ctx = browser.new_context(viewport={"width": width, "height": 900}, device_scale_factor=1)
            p = ctx.new_page()
            p.goto(PAGE.as_uri(), wait_until="load", timeout=60000)
            p.wait_for_timeout(150)
            overflow = p.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth + 1")
            check(f"width {width} no overflow", not overflow, "")
            if width in (320, 375, 414, 768):
                p.screenshot(path=str(SHOTS / f"width-{width}.png"))
            ctx.close()

        browser.close()

    report = {
        "ok": all(item["ok"] for item in CHECKS),
        "passed": sum(1 for item in CHECKS if item["ok"]),
        "total": len(CHECKS),
        "checks": CHECKS,
    }
    (HERE / "qa_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("ok", "passed", "total")}, ensure_ascii=False))
    for item in CHECKS:
        if not item["ok"]:
            print("FAIL", item["name"], item["detail"])
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
