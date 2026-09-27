"""Browser walk-through of the main workflow, for a node started with fresh data.

Needs the backend on :8000, the frontend on :5173 and Playwright (`pip install playwright`).
It is not part of the pytest suite because it needs both servers running.

    FEDXAI_DATA_DIR=/tmp/fedxai-demo uvicorn backend.app.main:app --port 8000
    (cd frontend && npm run build && npx vite preview --port 5173)
    python -m scripts.ui_smoke_test --screenshots /tmp/fedxai-shots
"""

import argparse
import os

from playwright.sync_api import sync_playwright


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:5173/")
    parser.add_argument("--password", default=os.getenv("FEDXAI_DEMO_PASSWORD", "fedxai-demo"))
    parser.add_argument("--screenshots", default=None)
    parser.add_argument("--chromium", default=os.getenv("CHROMIUM_PATH"), help="path to a Chromium binary")
    args = parser.parse_args()
    errors = []

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chromium) if args.chromium else p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("dialog", lambda d: d.accept())

        def shot(name):
            if args.screenshots:
                os.makedirs(args.screenshots, exist_ok=True)
                page.screenshot(path=os.path.join(args.screenshots, f"{name}.png"), full_page=True)

        def sign_in(username):
            page.goto(args.url)
            page.fill("input >> nth=0", username)
            page.fill("input[type=password]", args.password)
            page.click("button[type=submit]")
            page.wait_for_selector("text=Active progression model")

        def sign_out():
            page.click("text=Sign out")
            page.wait_for_selector("text=clinical node sign-in")

        # Site administrator: train both tasks, then activate the released versions.
        sign_in("admin")
        for task in ("progression", "staging"):
            page.click("nav >> text=Federated training")
            page.wait_for_selector("text=New training run")
            page.select_option("select >> nth=0", task)
            page.get_by_role("button", name="Start training").click()
            page.wait_for_selector("text=Release gate", timeout=180_000)
            shot(f"training_{task}")
        page.click("nav >> text=Model versions")
        page.wait_for_selector("text=Activate")
        while page.get_by_role("button", name="Activate").count():
            page.get_by_role("button", name="Activate").first.click()
            page.wait_for_timeout(800)
        shot("model_versions")
        sign_out()

        # Clinician: assess a patient, review, export, try a what-if.
        sign_in("dr.rao")
        page.click("nav >> text=Patients")
        page.wait_for_selector("text=P-1001")
        page.click("text=P-1003")
        page.get_by_role("button", name="Run assessment").click()
        page.wait_for_selector("text=In plain words", timeout=30_000)
        shot("assessment")
        page.get_by_role("button", name="Uncertain").click()
        page.wait_for_selector("text=review:")
        with page.expect_download() as download:
            page.click("text=Export report")
        print("report:", download.value.suggested_filename)
        page.click("text=Edit values")
        page.locator("label:has-text('Hippocampal volume') input").fill("4200")
        page.click("text=Preview result without saving")
        page.wait_for_selector("text=Nothing has been saved")
        page.click("text=Cancel")
        assert page.get_by_role("button", name="Start training").count() == 0
        page.click("nav >> text=Federated training")
        assert page.get_by_role("button", name="Start training").is_disabled()
        sign_out()

        # Site administrator: the audit chain verifies.
        sign_in("admin")
        page.click("nav >> text=Reports")
        page.click("text=Audit log")
        page.click("text=Verify chain")
        page.wait_for_selector("text=Chain intact")
        shot("audit")
        browser.close()

    if errors:
        raise SystemExit(f"Page errors: {errors}")
    print("UI walk-through passed.")


if __name__ == "__main__":
    main()
