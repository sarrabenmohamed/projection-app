"""Records short screen demos of Paralign as .webm files in demos/videos/.

Uses the real app with the embeddings already cached under data/ (no model or
Hugging Face access needed). Run:  .venv/bin/python demos/record_demos.py [name ...]
"""
import contextlib
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "videos"
SIZE = {"width": 1440, "height": 900}

CURSOR_JS = """
window.addEventListener('DOMContentLoaded', () => {
  const c = document.createElement('div');
  c.style.cssText = 'position:fixed;z-index:99999;pointer-events:none;width:18px;height:18px;border-radius:50%;'
    + 'background:rgba(255,80,40,.55);border:2px solid #fff;box-shadow:0 0 4px #000;transform:translate(-50%,-50%);left:-50px;top:-50px';
  document.body.appendChild(c);
  document.addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
  document.addEventListener('mousedown', () => { c.style.background = 'rgba(255,0,0,.9)'; }, true);
  document.addEventListener('mouseup', () => { c.style.background = 'rgba(255,80,40,.55)'; }, true);
});
"""


@contextlib.contextmanager
def server():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "server:app", "--port", str(port), "--log-level", "warning"], cwd=ROOT)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"{url}/dataset/info", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=10)


class Demo:
    def __init__(self, page, url):
        self.page, self.url = page, url

    def pause(self, ms=1200):
        self.page.wait_for_timeout(ms)

    def open(self):
        def expose(route):
            body = route.fetch().text().replace("new App().init();", "window.__app = new App(); window.__app.init();")
            route.fulfill(content_type="application/javascript", body=body)

        self.page.route("**/client-js/app.js", expose)
        self.page.goto(self.url)
        self.page.wait_for_function("window.__app && document.getElementById('status').textContent.length > 0")
        self.pause(1500)

    def settle(self, timeout=180000):
        self.page.wait_for_function("!document.getElementById('loading-overlay').classList.contains('visible')", timeout=timeout)

    def move_to(self, x, y, steps=25):
        self.page.mouse.move(x, y, steps=steps)

    def hover(self, selector, steps=25, dx=0, dy=0):
        b = self.page.locator(selector).first.bounding_box()
        self.move_to(b["x"] + b["width"] / 2 + dx, b["y"] + b["height"] / 2 + dy, steps)

    def click(self, selector):
        self.hover(selector)
        self.pause(250)
        self.page.mouse.down()
        self.page.mouse.up()
        self.pause(500)

    def type(self, selector, text, delay=70):
        self.click(selector)
        self.page.fill(selector, "")
        self.page.type(selector, text, delay=delay)

    def screen_of(self, point_id):
        return self.page.evaluate(
            """id => { const v = __app.view, d = v.pointLayer.points.find(p => p.id === id);
              const [x, y] = v.pointLayer._displayedPosition(d); const [sx, sy] = v.axes.transform.apply([x, y]);
              const r = v.canvas.getBoundingClientRect(); return [r.left + v.margin.left + sx, r.top + v.margin.top + sy]; }""",
            point_id,
        )

    def load_flores(self, langs, n, method=None):
        if method:
            self.page.select_option("#method-select", method)
        if not self.page.evaluate("document.getElementById('flores-controls').open"):
            self.click("#flores-controls summary")
        self.type("#flores-langs", langs, delay=25)
        self.page.fill("#flores-n", str(n))
        self.pause(500)
        self.click("#flores-load-button")
        self.settle()
        self.pause(1500)
        self.page.evaluate("document.getElementById('flores-controls').open = false")
        self.pause(800)

    def tour_points(self, ids, pause=900):
        for pid in ids:
            x, y = self.screen_of(pid)
            self.move_to(x, y, steps=30)
            self.pause(pause)


LANGS8 = "eng_Latn, deu_Latn, fra_Latn, spa_Latn, rus_Cyrl, zho_Hans, arb_Arab, jpn_Jpan"


def explore(d):
    d.load_flores(LANGS8, 100)
    d.page.select_option("#method-select", "umap")
    d.settle()
    d.pause(1500)
    d.tour_points(["eng_Latn-3", "deu_Latn-3", "rus_Cyrl-3", "jpn_Jpan-3"])
    d.page.select_option("#label-select", "lang")
    d.tour_points(["fra_Latn-10", "zho_Hans-10"])
    d.page.select_option("#color-mode-select", "family")
    d.pause(2000)
    d.page.select_option("#color-mode-select", "language")
    d.pause(1000)
    d.click("#fisheye-toggle")
    d.pause(800)
    x, y = d.screen_of("eng_Latn-5")
    d.move_to(x + 90, y + 40)
    d.pause(2500)
    d.move_to(x - 60, y - 40, steps=60)
    d.pause(2500)
    d.click("#fisheye-toggle")


def select_and_stats(d):
    d.load_flores(LANGS8, 100, method="umap")
    d.type(".dt-search", "lang=deu", delay=120)
    d.pause(1200)
    d.click(".dt-select-all")
    d.pause(2500)
    d.click(".dt-clear-selection")
    d.page.fill(".dt-search", "")
    d.page.evaluate("document.querySelector('.dt-search').dispatchEvent(new Event('input', {bubbles: true}))")
    d.pause(800)
    # Pin one sentence, then everything that translates it.
    d.click(".dt-scroll tbody tr:nth-child(2) .dt-pin-col input")
    d.pause(1000)
    d.click(".dt-scroll tbody tr:nth-child(2) .actions-menu-btn")
    d.pause(800)
    d.click(".actions-menu-dropdown.open .actions-menu-line:has-text('translations')")
    d.pause(3500)
    d.click(".dt-show-selected")
    d.pause(3500)
    d.click(".dt-show-selected")
    d.click(".dt-clear-selection")
    d.pause(800)
    box = d.page.locator("#projection canvas").bounding_box()
    d.move_to(box["x"] + box["width"] * 0.25, box["y"] + box["height"] * 0.3)
    d.page.mouse.move(box["x"] + box["width"] * 0.25, box["y"] + box["height"] * 0.3)
    d.page.mouse.down(button="right")
    d.page.mouse.move(box["x"] + box["width"] * 0.55, box["y"] + box["height"] * 0.65, steps=30)
    d.page.mouse.up(button="right")
    d.pause(3500)


def add_language_and_finetune(d):
    d.load_flores("eng_Latn, deu_Latn, fra_Latn, spa_Latn, rus_Cyrl", 100)
    d.pause(1500)
    d.click("#flores-controls summary")
    d.click("#flores-mode [data-mode=edit]")
    d.type("#flores-langs", "eng_Latn, deu_Latn, fra_Latn, spa_Latn, rus_Cyrl, tha_Thai, hin_Deva", delay=25)
    d.pause(1500)
    d.click("#flores-load-button")
    d.settle()
    d.pause(2500)
    d.page.evaluate("document.getElementById('flores-controls').open = false")
    d.pause(1500)
    d.page.evaluate("document.getElementById('finetune-button').scrollIntoView({block: 'center'})")
    d.pause(1500)
    d.page.evaluate("document.getElementById('finetune-button').click()")
    d.settle()
    d.pause(3000)
    d.page.evaluate("document.getElementById('training-report').scrollIntoView({block: 'center'})")
    d.pause(3000)


def tokens_and_3d(d):
    d.load_flores("eng_Latn, deu_Latn, fra_Latn, rus_Cyrl", 100, method="umap")
    d.click(".dt-scroll tbody tr:nth-child(3) .dt-pin-col input")
    d.pause(1000)
    d.click(".dt-scroll tbody tr:nth-child(3) .actions-menu-btn")
    d.click(".actions-menu-dropdown.open .actions-menu-line:has-text('oken')")
    d.settle()
    d.pause(3500)
    d.click("#view3d-toggle")
    d.settle()
    d.pause(2000)
    box = d.page.locator("#projection canvas").bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    d.move_to(cx, cy)
    d.page.mouse.down()
    for i in range(1, 41):
        d.page.mouse.move(cx + i * 6, cy + i * 1.5)
        d.page.wait_for_timeout(60)
    d.page.mouse.up()
    d.pause(2500)


SCENARIOS = {
    "01-load-and-explore": explore,
    "02-select-and-statistics": select_and_stats,
    "03-add-language-and-finetune": add_language_and_finetune,
    "04-tokens-and-3d": tokens_and_3d,
}


def main(names):
    OUT.mkdir(exist_ok=True)
    with server() as url, sync_playwright() as p:
        browser = p.chromium.launch()
        for name in names or SCENARIOS:
            tmp = OUT / f"_{name}"
            ctx = browser.new_context(viewport=SIZE, record_video_dir=str(tmp), record_video_size=SIZE)
            ctx.add_init_script(CURSOR_JS)
            page = ctx.new_page()
            page.set_default_timeout(20000)
            try:
                d = Demo(page, url)
                d.open()
                SCENARIOS[name](d)
                d.pause(1000)
            finally:
                video = page.video
                ctx.close()
                shutil.move(video.path(), OUT / f"{name}.webm")
                shutil.rmtree(tmp, ignore_errors=True)
            print("recorded", name)
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1:])
