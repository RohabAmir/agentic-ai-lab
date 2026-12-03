"""Browser tests for the web UI against a live server.

Skipped unless Playwright is installed:

    pip install playwright && playwright install chromium
    pytest tests/e2e

Set PLAYWRIGHT_CHROMIUM_EXECUTABLE to use an existing Chromium binary instead.
"""

import os
import socket
import threading
import time
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
uvicorn = pytest.importorskip("uvicorn")

from ailab.api import Settings, create_app  # noqa: E402
from ailab.api.offline import OfflineLLM  # noqa: E402
from ailab.llm import stream_from_chat  # noqa: E402

CORPUS = Path(__file__).parents[2] / "examples" / "data" / "eval_v2" / "corpus"


class SlowOfflineLLM(OfflineLLM):
    """Offline answers, slowed down so the test can see tokens arrive one by one."""

    def stream_chat(self, messages, *, system=None, max_tokens=16000):
        for event in stream_from_chat(self, messages, system=system):
            if event.type == "text":
                time.sleep(0.1)
            yield event


@pytest.fixture(scope="module")
def server():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    app = create_app(llm=SlowOfflineLLM(), settings=Settings(seed_dir=str(CORPUS)))
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    thread.join(timeout=5)


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        exe = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE")
        try:
            b = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Chromium not installed: run `playwright install chromium`")
            raise
        yield b
        b.close()


@pytest.fixture
def page(browser, server):
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on(
        "dialog", lambda d: (errors.append("unexpected alert") if d.type == "alert" else None, d.accept())
    )
    page.goto(server + "/")
    page.wait_for_function("document.querySelector('#status').textContent.includes('documents')")
    yield page
    assert errors == [], errors
    page.close()


def test_streams_answer_with_clickable_citations(page):
    page.fill("#question", "How long do I have to request a refund?")
    page.click("#ask-btn")
    page.wait_for_function("document.querySelector('#answer').textContent.length > 0")
    first = len(page.text_content("#answer"))
    assert "streaming" in page.get_attribute("#answer", "class")
    page.wait_for_selector("#grounded:not([hidden])")
    assert len(page.text_content("#answer")) > first
    assert page.text_content("#grounded") == "Cites retrieved sources"
    assert page.locator("#sources li").count() == 4
    page.click(".cite")
    assert page.locator("#source-1.highlight").count() == 1
    assert page.is_hidden("#stop-btn")


def test_stop_button_cancels_the_stream(page):
    page.click(".chip >> nth=0")
    page.wait_for_function("document.querySelector('#answer').textContent.length > 0")
    page.click("#stop-btn")
    page.wait_for_selector("#notice:not([hidden])")
    assert page.text_content("#notice") == "Stopped."


def test_document_text_is_never_rendered_as_html(page):
    page.click("#tab-docs")
    page.fill("#doc-id", "xss-probe")
    page.fill("#doc-text", '<img src=x onerror="alert(1)"> XSS-probe document')
    page.click("#doc-form button[type=submit]")
    page.wait_for_selector("#toast.ok:not([hidden])")
    page.click("#tab-search")
    page.fill("#search-query", "XSS probe document")
    page.click("#search-form button[type=submit]")
    page.wait_for_function(
        "[...document.querySelectorAll('#search-results .source-text')]"
        ".some(p => p.textContent.includes('onerror'))"
    )
    assert page.locator("#search-results img").count() == 0
    page.click("#tab-docs")
    page.click('#doc-list button[aria-label="Delete xss-probe"]')
    page.wait_for_function(
        "![...document.querySelectorAll('#doc-list li')].some(li => li.textContent.includes('xss-probe'))"
    )


def test_triage_review_flow(page):
    page.click("#tab-triage")
    page.fill("#ticket-subject", "Locked out after enabling SSO")
    page.fill("#ticket-body", "Nobody on my team can log in. URGENT.")
    page.click("#triage-form button[type=submit]")
    page.wait_for_selector("#review:not([hidden])")
    assert page.text_content("#triage-status") == "Needs review"
    page.click("#reject-btn")
    page.wait_for_function("document.querySelector('#triage-status').textContent === 'Done'")
    assert "Engineering issue opened" in page.text_content("#triage-details")
    assert page.is_hidden("#review")  # regression: .row's display:flex used to override [hidden]


def test_fits_a_phone_screen(browser, server):
    page = browser.new_page(viewport={"width": 375, "height": 800})
    page.goto(server + "/")
    page.wait_for_function("document.querySelector('#status').textContent.includes('documents')")
    overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
    assert overflow <= 0
    page.close()
