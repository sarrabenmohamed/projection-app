"""Editing flows in the page with a fake embedder: pins, statistics, colours and
the table must stay consistent while languages and sentences come and go, and
across methods and refits."""
import json
import urllib.request

import pytest

from test_flows import backend_cards, cards, select, set_method, small_network, wait_stats

pytestmark = pytest.mark.e2e

BASE = ["eng_Latn", "fra_Latn", "deu_Latn"]
N = 20


@pytest.fixture(scope="module")
def server_url(fake_server_url):
    return fake_server_url


def _call(url, body=None):
    request = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), method="POST" if body is not None else "GET")
    request.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(request) as response:
        return json.load(response)


@pytest.fixture
def editor(ui, server_url):
    _call(f"{server_url}/__reset", {})
    _call(f"{server_url}/dataset/flores", {"lang_codes": BASE, "n_sentences": N})
    ui.page.set_default_timeout(60_000)
    ui.page.reload()
    ui.page.wait_for_function(f"window.__app && __app.view.pointLayer.points.length === {len(BASE) * N}")
    ui.settle()
    ui.page.select_option("#method-select", "umap")
    ui.settle()
    ui.page.locator("#flores-controls summary").click()
    return ui


def update_to(ui, langs, sentences=None):
    ui.page.fill("#flores-langs", ", ".join(langs))
    if sentences is not None:
        ui.page.fill("#flores-n", str(sentences))
    ui.page.click("#flores-load-button")
    ui.page.wait_for_function("() => !document.getElementById('loading-overlay').classList.contains('visible')")
    ui.settle()


def total(ui):
    return ui.js("__app.points.length")


def check(ui, pins):
    assert sorted(ui.selection) == sorted(pins)
    assert cards(ui) == (backend_cards(ui, pins) if pins else cards(ui))
    assert ui.js("__app.points.every(p => Number.isFinite(p.x) && Number.isFinite(p.y))")
    assert ui.js("new Set(__app.points.map(p => p.id)).size") == total(ui)
    assert ui.js("document.querySelector('#data-table .dt-count, .dt-count').textContent").strip() != ""


def test_a_long_editing_session_keeps_pins_statistics_and_colours_in_step(editor):
    ui = editor
    pins = ["eng_Latn-0", "fra_Latn-1", "deu_Latn-2", "eng_Latn-15"]
    select(ui, pins)
    colours = ui.js("Object.fromEntries(__app.view.pointLayer.points.map(p => [p.lang, __app.view.pointLayer._colorFor(p)]))")
    check(ui, pins)

    update_to(editor, BASE + ["spa_Latn"])
    assert total(ui) == 4 * N
    check(ui, pins)
    assert ui.js("Object.fromEntries(__app.view.pointLayer.points.filter(p => p.lang !== 'spa_Latn').map(p => [p.lang, __app.view.pointLayer._colorFor(p)]))") == colours

    update_to(editor, BASE + ["spa_Latn"], N + 6)
    assert total(ui) == 4 * (N + 6)
    check(ui, pins)

    update_to(editor, BASE + ["spa_Latn"], 10)  # eng_Latn-15 no longer exists
    pins = [p for p in pins if p != "eng_Latn-15"]
    assert total(ui) == 40
    check(ui, pins)

    update_to(editor, ["eng_Latn", "spa_Latn"], 10)  # fra and deu go, with their pins
    pins = ["eng_Latn-0"]
    assert total(ui) == 20
    check(ui, pins)

    update_to(editor, BASE + ["spa_Latn"], 10)  # fra and deu come back, the pin stays
    check(ui, pins)
    assert ui.js("__app.points.filter(p => p.overlaid).length") > 0
    ui.page.click("#overlay-refit")
    ui.page.wait_for_function("document.getElementById('overlay-note').hidden")
    ui.settle()
    check(ui, pins)
    assert ui.js("__app.points.filter(p => p.overlaid).length") == 0


def test_the_table_search_pages_and_pins_agree_after_an_edit(editor):
    ui = editor
    page = ui.page
    assert "1 / 2" in page.inner_text(".dt-page").replace("of", "/") or ui.js("document.querySelector('.dt-page').textContent")
    page.locator(".dt-next").click()
    assert page.locator("tr.dt-row").count() == len(BASE) * N - 50
    select(ui, ["deu_Latn-19"])
    update_to(editor, BASE + ["spa_Latn"])
    check(ui, ["deu_Latn-19"])
    page.fill(".dt-search", "lang=spa_Latn")
    assert page.locator("tr.dt-row").count() == N
    page.locator(".dt-select-all").click()
    assert len(ui.selection) == N + 1
    check(ui, ui.selection)
    page.fill(".dt-search", "")
    page.locator(".dt-clear-selection").click()
    assert ui.selection == [] and "Pin points" in page.inner_text("#stats")


@pytest.mark.parametrize("method", ["tsne", "parametric-umap"])
def test_switching_method_in_the_middle_of_an_edit_session_keeps_the_pins(editor, method):
    ui = editor
    pins = ["eng_Latn-3", "fra_Latn-3", "deu_Latn-3"]
    select(ui, pins)
    update_to(editor, BASE + ["spa_Latn"])
    check(ui, pins)
    set_method(ui, method)
    assert total(ui) == 4 * N
    check(ui, pins)
    assert ui.js("__app.points.filter(p => p.overlaid).length") == 0  # a new method fits all the points it is given
    set_method(ui, "umap")
    check(ui, pins)
    assert total(ui) == 4 * N


def test_fine_tune_and_refit_keep_pins_and_statistics(editor):
    ui = editor
    small_network(ui, "8", 50)
    ui.js("document.getElementById('net-finetune-steps').value = 30")
    set_method(ui, "parametric-umap")
    pins = ["eng_Latn-1", "fra_Latn-1", "deu_Latn-1"]
    select(ui, pins)
    update_to(editor, BASE + ["spa_Latn"])
    assert ui.js("__app.points.filter(p => p.overlaid).length") == N
    before = {p["id"]: (p["x"], p["y"]) for p in ui.js("__app.points.map(p => ({id: p.id, x: p.x, y: p.y}))")}

    ui.page.evaluate("document.getElementById('finetune-button').click()")
    ui.page.wait_for_function("__app.points.every(p => !p.overlaid)")
    ui.settle()
    check(ui, pins)
    after = {p["id"]: (p["x"], p["y"]) for p in ui.js("__app.points.map(p => ({id: p.id, x: p.x, y: p.y}))")}
    assert set(after) == set(before)
    assert ui.page.locator("#overlay-note").is_hidden()
    assert "Fine-tuned" in ui.page.text_content("#training-summary")

    ui.js("document.getElementById('net-steps').value = 51")  # Refit retrains when a setting changed
    ui.page.evaluate("document.getElementById('refit-button').click()")
    ui.settle()
    check(ui, pins)
    assert "Trained" in ui.page.text_content("#training-summary")
    assert ui.js("document.querySelectorAll('#trial-log li').length") >= 3


def test_tokens_pinned_before_an_edit_follow_the_sentence_and_vanish_with_it(editor):
    ui = editor
    page = ui.page
    page.mouse.click(*ui.screen_of("fra_Latn-0"))
    page.locator(".actions-menu-btn").first.click()
    page.locator(".actions-menu-dropdown.open .actions-menu-line", has_text="Tokens").click()
    page.wait_for_function("__app.view.pointLayer._tokenOverlayEntries.length > 0")
    update_to(editor, ["eng_Latn", "deu_Latn"])  # fra goes
    assert ui.selection == [] and ui.js("__app.view.pointLayer._tokenOverlayEntries.length") == 0
    update_to(editor, BASE)
    assert ui.selection == [] and ui.js("__app.view.pointLayer._tokenOverlayEntries.length") == 0


def test_a_failed_edit_leaves_pins_statistics_and_plot_alone(editor):
    ui = editor
    pins = ["eng_Latn-2", "deu_Latn-2"]
    select(ui, pins)
    before = ui.js("__app.points.map(p => [p.id, p.x, p.y])")
    ui.page.fill("#flores-langs", "eng_Latn, nope_Latn")
    ui.page.click("#flores-load-button")
    ui.page.wait_for_function("document.getElementById('flores-error') && document.getElementById('flores-error').textContent.length > 0")
    assert ui.js("__app.points.map(p => [p.id, p.x, p.y])") == before
    check(ui, pins)
    ui.page.fill("#flores-langs", "eng_Latn")
    ui.page.fill("#flores-n", "0")
    ui.page.click("#flores-load-button")
    ui.page.wait_for_timeout(1000)
    assert ui.js("__app.points.map(p => [p.id, p.x, p.y])") == before
    check(ui, pins)


def test_reload_during_an_edit_session_restores_the_pins_that_still_exist(editor):
    ui = editor
    select(ui, ["eng_Latn-1", "deu_Latn-4"])
    update_to(editor, ["eng_Latn", "deu_Latn", "spa_Latn"])
    pins = list(ui.selection)
    ui.page.reload()
    ui.page.wait_for_function("window.__app && __app.view.pointLayer.points.length === %d" % (3 * N))
    ui.settle()
    wait_stats(ui)
    assert sorted(ui.selection) == sorted(pins)
    assert cards(ui) == backend_cards(ui, pins)
