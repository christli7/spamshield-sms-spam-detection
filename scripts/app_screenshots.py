"""Functional test + screenshots of the running Streamlit app (headless Chrome via Playwright).

    streamlit run app/app.py &      # in another terminal
    python scripts/app_screenshots.py
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://localhost:8501"
OUT = Path(__file__).resolve().parents[1] / "outputs/plots"


def wait_idle(page, ms=1500):
    page.wait_for_timeout(ms)
    page.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=30000)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    msg = sys.argv[1] if len(sys.argv) > 1 else (
        "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! "
        "Txt the word CLAIM to 81010 now. T&C apply")
    ham = "Hey are we still on for dinner tonight? I'll be there around 7, can you book a table?"
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1280, "height": 1500}, device_scale_factor=1.5)
        page.goto(URL)
        page.wait_for_selector("textarea", timeout=60000)
        wait_idle(page, 2500)
        page.screenshot(path=str(OUT / "app_home.png"))

        # spam message + explanation + baseline comparison
        page.get_by_text("Compare with TF-IDF baseline").click()
        wait_idle(page)
        box = page.locator("textarea").first
        box.fill(msg)
        box.press("Control+Enter")
        wait_idle(page)
        page.get_by_role("button", name="Analyse message").click()
        wait_idle(page, 2500)
        assert page.get_by_text("Likely SPAM").count() > 0, "spam verdict not shown"
        page.screenshot(path=str(OUT / "app_spam_result.png"), full_page=True)

        # feedback logging
        page.get_by_role("button", name="👍 Correct").click()
        wait_idle(page)
        assert page.get_by_text("feedback was saved").count() > 0, "feedback not saved"

        # legitimate message
        box.fill(ham)
        box.press("Control+Enter")
        wait_idle(page)
        page.get_by_role("button", name="Analyse message").click()
        wait_idle(page, 2500)
        assert page.get_by_text("Looks legitimate").count() > 0, "ham verdict not shown"
        page.screenshot(path=str(OUT / "app_ham_result.png"), full_page=True)

        # batch tab
        page.get_by_role("tab", name="Batch check (CSV)").click()
        wait_idle(page)
        page.locator("textarea").nth(1).fill("\n".join([
            msg, ham, "Your verification code is 482913. Do not share this code with anyone.",
            "Free ringtone! Reply TONE to 85069 now, 150p/msg",
            "Can you send me the slides from today's lecture?"]))
        page.locator("textarea").nth(1).press("Control+Enter")
        wait_idle(page)
        page.get_by_role("button", name="Classify all").click()
        wait_idle(page, 2500)
        assert page.get_by_text("Flagged as spam").count() > 0, "batch results missing"
        page.screenshot(path=str(OUT / "app_batch.png"), full_page=True)
        browser.close()
    print("app test passed; screenshots in", OUT)


if __name__ == "__main__":
    main()
