from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

OUT = Path("docs/screenshots")
PORT = 8765
BASE = f"http://localhost:{PORT}"
VIEWPORTS = ((1920, 1080), (1366, 768))
ROUTES = (
    ("overview", "overview"),
    ("tutor", "tutor"),
    ("judge_console", "judge_console"),
    ("evidence", "evidence"),
    ("my_progress", "my_progress"),
)


def _wait_health(timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE}/_stcore/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise RuntimeError("Streamlit did not become healthy on port 8765")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    from playwright.sync_api import sync_playwright

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app/streamlit_app.py",
            "--server.headless",
            "true",
            "--server.port",
            str(PORT),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    report: dict = {"viewports": {}, "flow_seconds": None}
    try:
        _wait_health()
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                executable_path="C:\\Program Files\\BraveSoftware\\Brave-Browser\\Application\\brave.exe"
            )
            for w, h in VIEWPORTS:
                vp_key = f"{w}x{h}"
                report["viewports"][vp_key] = {}
                page = browser.new_page(viewport={"width": w, "height": h})

                t0 = time.perf_counter()
                page.goto(f"{BASE}/?page=overview", wait_until="domcontentloaded")
                page.wait_for_timeout(1200)
                btn = page.get_by_role("button", name="Play Demo")
                if btn.count() > 0:
                    btn.first.click()
                    page.wait_for_timeout(1200)
                page.goto(f"{BASE}/?page=judge_console", wait_until="domcontentloaded")
                page.wait_for_timeout(1200)
                page.goto(f"{BASE}/?page=evidence", wait_until="domcontentloaded")
                page.wait_for_timeout(1200)
                if w == 1920:
                    report["flow_seconds"] = round(time.perf_counter() - t0, 2)

                for slug, qp in ROUTES:
                    page.goto(f"{BASE}/?page={qp}", wait_until="domcontentloaded")
                    page.wait_for_timeout(1200)
                    overflow = page.evaluate(
                        "document.documentElement.scrollWidth > window.innerWidth"
                    )
                    out_file = OUT / f"{slug}_{vp_key}.png"
                    page.screenshot(path=str(out_file), full_page=True)
                    report["viewports"][vp_key][slug] = {
                        "file": str(out_file).replace("\\", "/"),
                        "horizontal_overflow": bool(overflow),
                    }
                page.close()
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    (OUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("SCREENSHOTS_OK", json.dumps(report))


if __name__ == "__main__":
    main()
