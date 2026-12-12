from __future__ import annotations

from pathlib import Path

OUT = Path("docs/screenshots")
VIEWPORTS = ((1920, 1080), (1366, 768))
SCREENS = ("Overview", "AI Tutor", "Judge Console", "Evidence", "My Progress")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Playwright not installed; run manual check instead:")
        for w, h in VIEWPORTS:
            for theme in ("dark", "light"):
                for screen in SCREENS:
                    print(
                        f"  {w}x{h} [{theme}] -> {screen}: check overflow, overlap, contrast >=4.5:1, no horiz scroll"
                    )
        return

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        for w, h in VIEWPORTS:
            page.set_viewport_size({"width": w, "height": h})
            page.goto("http://localhost:8501", wait_until="networkidle")
            page.screenshot(path=str(OUT / f"overview_{w}x{h}.png"), full_page=True)
        browser.close()
    print(f"Saved screenshots to {OUT}")


if __name__ == "__main__":
    main()
