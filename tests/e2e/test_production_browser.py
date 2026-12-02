"""
End-to-End Browser Verification against the compiled STATIC PRODUCTION BUILD (`vite preview`).
Verifies:
1. Production bundle loads cleanly with zero uncaught console or page errors.
2. Research Use Only designation is prominently visible.
3. Initial 4-channel synthetic analysis completes with cells & ADC puncta in single-cell table.
4. Interactive navigation across Dashboard, Image Import, Pixel Colocalization, Object Colocalization,
   Spatial Analysis, AI Pixel Classifier, Plate Results, Kinetics, Pharmacology, Export Center, and Settings.
5. Project save to browser IndexedDB succeeds and renders in Saved Browser Snapshots.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[2]
PREVIEW_URL = "http://127.0.0.1:4173/"


def main() -> None:
    proc = subprocess.Popen(
        ["npx", "vite", "preview", "--host", "127.0.0.1", "--port", "4173", "--strictPort"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    time.sleep(2.5)
    errors: list[str] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("pageerror", lambda exc: errors.append(f"PAGEERROR: {exc}"))
            page.on(
                "console",
                lambda msg: errors.append(f"CONSOLE_ERROR: {msg.text}")
                if msg.type == "error"
                else None,
            )

            page.goto(PREVIEW_URL, wait_until="networkidle", timeout=30000)
            page.wait_for_selector("text=ADC Trafficking Studio", timeout=15000)
            page.wait_for_selector("text=RESEARCH USE ONLY", timeout=10000)

            # Wait for initial auto-analysis to populate single-cell rows (C1..C5)
            page.wait_for_selector("text=Single Cells (5)", timeout=15000)
            assert page.locator("td:has-text('C1')").first.is_visible(), "Expected Cell C1 in single-cell table"

            # Verify interactive sections render cleanly
            for nav_id, expected_text in [
                ("nav-dashboard", "Apparent Internalization"),
                ("nav-import", "Image & External Data Import"),
                ("nav-pixel-coloc", "Pixel-Based Colocalization Engine"),
                ("nav-object-coloc", "Object-Based Puncta-Organelle Colocalization"),
                ("nav-spatial", "Spatial Distribution & Seeded Randomization Statistics"),
                ("nav-quantification", "Multi-Organelle Colocalization Matrix"),
                ("nav-plate-results", "96 / 384-Well Plate Heatmap"),
                ("nav-kinetics", "Trafficking Kinetics Modeling"),
                ("nav-pharmacology", "Dose-Response Pharmacology"),
                ("nav-pixel-classifier", "Browser-Native Pixel Classifier"),
                ("nav-export", "Export Center & Reproducible Project Packages"),
                ("nav-settings", "Local Computational Engine & Security Settings"),
            ]:
                page.click(f"#{nav_id}")
                page.wait_for_selector(f"text={expected_text}", timeout=10000)

            # Test saving project to IndexedDB in Export Center
            page.click("#nav-export")
            page.click("#btn-save-project")
            page.wait_for_selector("text=Saved Browser Snapshots (1)", timeout=10000)

            browser.close()

        assert len(errors) == 0, f"Browser runtime errors detected:\n" + "\n".join(errors)
        print("E2E_PRODUCTION_BUILD_PASSED: Zero console/page errors; all 12 core views & IndexedDB save verified.")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"E2E_FAILED: {e}", file=sys.stderr)
        sys.exit(1)
