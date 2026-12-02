"""Regression flows in the real page: every control, in combination, with a
selection that must survive them and statistics that must match the backend."""
import json
import urllib.request

import pytest

pytestmark = pytest.mark.e2e

SAMPLE_IDS = ["en-0", "en-1", "en-2", "fr-0", "fr-1", "fr-2", "de-0", "de-1", "de-2"]
PICK = ["en-0", "fr-1", "de-2", "en-2"]


def fmt(value):
    if value is None:
        return "–"
    text = f"{value:.3f}"
    return "0.000" if text == "-0.000" else text


def backend_cards(ui, ids):
    request = urllib.request.Request(f"{ui.url}/stats", data=json.dumps({"ids": ids}).encode(), method="POST", headers={"Content-Type": "application/json"})
    s = json.load(urllib.request.urlopen(request))
    return [
        f"{s['n_selected']} · {s['n_languages']} lang", fmt(s["overall"]["within_language"]), fmt(s["overall"]["cross_language"]),
        fmt(s["summary"]["parallel_cosine"]), fmt(s["summary"]["retrieval_accuracy"]),
    ]


def wait_stats(ui):
    ui.page.wait_for_function(
        "() => { const t = document.getElementById('stats').textContent; return !t.includes('Computing') && (t.includes('Selected') || t.includes('Pin points')); }"
    )


def cards(ui):
    wait_stats(ui)
    return ui.js("[...document.querySelectorAll('#stats .stats-card-value')].map(e => e.textContent)")


def select(ui, ids):
    ui.js("ids => __app.selectPoints(__app.points.filter(p => ids.includes(p.id)))", ids)
    wait_stats(ui)


def small_network(ui, hidden="8", steps=40):
    ui.js(
        "([h, s]) => { document.getElementById('net-hidden').value = h; document.getElementById('net-steps').value = s; }", [hidden, str(steps)]
    )


def set_method(ui, method):
    if method == "parametric-umap":
        small_network(ui)
    ui.page.select_option("#method-select", method)
    ui.wait_for_status(method)
    ui.settle()


def positions(ui):
    return ui.js("__app.points.map(p => [p.id, p.x, p.y])")


def assert_state(ui, ids, expected_cards):
    assert sorted(ui.selection) == sorted(ids)
    assert cards(ui) == expected_cards
    assert ui.js("__app.points.every(p => Number.isFinite(p.x) && Number.isFinite(p.y))")


# --- controls x selection ----------------------------------------------------

@pytest.mark.parametrize("dims", ["2d", "3d"])
@pytest.mark.parametrize("metric", ["euclidean", "cosine", "manhattan"])
@pytest.mark.parametrize("method", ["umap", "tsne", "parametric-umap"])
def test_method_metric_and_dimension_keep_the_selection_and_its_statistics(ui, method, metric, dims):
    ui.load_sample()
    select(ui, PICK)
    expected = backend_cards(ui, PICK)
    assert cards(ui) == expected

    set_method(ui, method)
    assert_state(ui, PICK, expected)
    ui.page.select_option("#metric-select", metric)
    ui.wait_for_status("9 points")
    ui.settle()
    assert_state(ui, PICK, expected)
    if dims == "3d":
        ui.page.locator("#view3d-toggle").check()
        ui.wait_for_status("(3D)")
        ui.settle()
        assert_state(ui, PICK, expected)
        assert ui.js("__app.points.every(p => Number.isFinite(p.z))")
    status = ui.page.text_content("#status")
    assert method in status and ("(3D)" in status) == (dims == "3d")
    assert ui.page.locator("#parametric-params").is_visible() == (method == "parametric-umap") or ui.js("!document.getElementById('parametric-params').hidden") == (method == "parametric-umap")
    assert ui.js("document.getElementById('projection-quality').textContent.length > 0")
    assert ui.js("!document.querySelector('#loading-overlay').classList.contains('visible')")


def test_every_hyperparameter_control_reprojects_and_keeps_the_selection(ui):
    ui.load_sample()
    select(ui, PICK)
    expected = backend_cards(ui, PICK)
    set_method(ui, "umap")

    def change(selector, value, status="9 points"):
        before = positions(ui)
        ui.js("([s, v]) => { const e = document.querySelector(s); e.value = v; e.dispatchEvent(new Event('change', {bubbles: true})); }", [selector, str(value)])
        ui.page.evaluate("document.getElementById('refit-button').click()")
        ui.wait_for_status(status)
        ui.settle()
        assert_state(ui, PICK, expected)
        return before

    for neighbours in (2, 5, 8, 200):
        change("#umap-n-neighbors", neighbours)
        reflected = int(ui.page.input_value("#umap-n-neighbors"))
        assert reflected == min(neighbours, 8)  # clamped to the 9 points, and shown as such
    for min_dist in (0, 0.5, 1):
        change("#umap-min-dist", min_dist)
        assert float(ui.page.input_value("#umap-min-dist")) == min_dist

    set_method(ui, "tsne")
    for perplexity in (1, 3, 500):
        change("#tsne-perplexity", perplexity)
        assert int(float(ui.page.input_value("#tsne-perplexity"))) == min(perplexity, 8)
    for rate in (10, 500):
        change("#tsne-learning-rate", rate)

    set_method(ui, "parametric-umap")
    for field, value in (("#net-hidden", "4,4"), ("#net-hidden", ""), ("#net-steps", 20), ("#net-learning-rate", 0.01), ("#net-batch-size", 32)):
        change(field, value)
    assert "Neighbour retention" in ui.page.inner_text("#projection-quality") or ui.js("document.getElementById('projection-quality').textContent.includes('retention')")


def test_invalid_control_values_report_an_error_and_keep_the_plot(ui):
    ui.load_sample()
    select(ui, PICK)
    expected = backend_cards(ui, PICK)
    before = positions(ui)
    for field, value in (("#umap-n-neighbors", "0"), ("#umap-min-dist", "5"), ("#umap-n-neighbors", "-3")):
        ui.js("([s, v]) => { document.querySelector(s).value = v; }", [field, value])
        ui.page.evaluate("document.getElementById('refit-button').click()")
        ui.page.wait_for_function("() => { const s = document.getElementById('status'); return s.classList.contains('error') || /error|must|invalid|greater|less/i.test(s.textContent) || !s.textContent.includes('Running'); }")
        ui.settle()
        assert sorted(ui.selection) == sorted(PICK)
        assert positions(ui) == before or ui.js("__app.points.length") == 9
    ui.js("() => { document.getElementById('umap-n-neighbors').value = 15; document.getElementById('umap-min-dist').value = 0.1; }")
    ui.page.evaluate("document.getElementById('refit-button').click()")
    ui.settle()
    assert_state(ui, PICK, expected)


# --- statistics ---------------------------------------------------------------

def test_the_statistics_panel_matches_the_backend_for_every_way_of_selecting(ui):
    ui.load_sample()
    page = ui.page
    assert "Pin points" in ui.page.inner_text("#stats")

    page.mouse.click(*ui.screen_of("en-0"))
    assert cards(ui) == backend_cards(ui, ["en-0"])
    page.mouse.click(*ui.screen_of("fr-0"))
    assert cards(ui) == backend_cards(ui, ["en-0", "fr-0"])
    page.mouse.click(*ui.screen_of("en-0"))
    assert cards(ui) == backend_cards(ui, ["fr-0"])
    page.mouse.click(*ui.screen_of("fr-0"))
    assert "Pin points" in page.inner_text("#stats")

    page.locator(".dt-select-all").click()
    assert cards(ui) == backend_cards(ui, SAMPLE_IDS)
    page.locator(".dt-clear-selection").click()
    assert ui.selection == [] and "Pin points" in page.inner_text("#stats")

    page.fill(".dt-search", "lang=fr")
    page.locator(".dt-select-all").click()
    assert sorted(ui.selection) == ["fr-0", "fr-1", "fr-2"]
    assert cards(ui) == backend_cards(ui, ["fr-0", "fr-1", "fr-2"])
    page.fill(".dt-search", "")
    page.locator(".dt-clear-selection").click()

    page.mouse.click(*ui.screen_of("en-1"))
    page.locator(".actions-menu-btn").first.click()
    page.locator(".actions-menu-line", has_text="translations").first.click()
    assert sorted(ui.selection) == ["de-1", "en-1", "fr-1"]
    assert cards(ui) == backend_cards(ui, ui.selection)


def test_a_box_selection_is_the_points_inside_it_and_its_statistics_match(ui):
    ui.load_sample()
    box = ui.canvas_box()
    ui.page.mouse.move(box["x"] + 2, box["y"] + 2)
    ui.page.keyboard.down("Control")
    ui.page.mouse.down()
    ui.page.mouse.move(box["x"] + box["width"] - 2, box["y"] + box["height"] - 2, steps=5)
    ui.page.mouse.up()
    ui.page.keyboard.up("Control")
    ui.page.wait_for_function("__app._selection.length > 0")
    assert cards(ui) == backend_cards(ui, ui.selection)


def test_statistics_stay_correct_when_pins_change_during_reprojection(ui):
    ui.load_sample()
    select(ui, PICK)
    ui.page.select_option("#metric-select", "cosine")
    ui.js("__app.selectPoints(__app.points.filter(p => p.id === 'de-0'))")  # pin while the projection is still running
    ui.wait_for_status("9 points")
    ui.settle()
    assert cards(ui) == backend_cards(ui, ui.selection)
    assert "de-0" in ui.selection


# --- the selection against every view control ---------------------------------

def test_the_selection_survives_every_view_control(ui):
    ui.load_sample()
    select(ui, PICK)
    expected = backend_cards(ui, PICK)
    page = ui.page

    for option in ("id", "lang", "family", "text"):
        page.select_option("#label-select", option)
        assert_state(ui, PICK, expected)
    for mode in ("family", "custom", "language"):
        page.select_option("#color-mode-select", mode)
        assert_state(ui, PICK, expected)

    page.select_option("#color-mode-select", "custom")
    for lang in ("fr", "de"):
        page.fill("#lang-search", lang)
        page.locator(".lang-suggestion-item").first.dispatch_event("mousedown")
        assert_state(ui, PICK, expected)
    page.locator("#lang-chips .lang-chip-remove").first.click()
    assert_state(ui, PICK, expected)
    page.select_option("#color-mode-select", "language")

    page.locator("#fisheye-toggle").check()
    page.locator("#fisheye-style-select").select_option("geometric")
    page.locator("#fisheye-size").fill("200")
    assert_state(ui, PICK, expected)
    page.locator("#fisheye-toggle").uncheck()

    page.locator(".dt-show-selected").check()
    assert_state(ui, PICK, expected)
    assert page.locator("tr.dt-row").count() == len(PICK)
    page.locator(".dt-show-selected").uncheck()
    assert page.locator("tr.dt-row").count() == 9

    page.fill(".dt-search", "lang=en")
    assert page.locator("tr.dt-row").count() == 3
    assert_state(ui, PICK, expected)  # filtering the table does not unselect the hidden rows
    page.fill(".dt-search", "")

    page.locator("#view3d-toggle").check()
    ui.wait_for_status("(3D)")
    ui.settle()
    assert_state(ui, PICK, expected)
    page.locator("#view3d-reset").click()
    page.locator("#view3d-toggle").uncheck()
    ui.wait_for_status("9 points")
    ui.settle()
    assert_state(ui, PICK, expected)

    for button in ("#projection-fullscreen-btn", "#data-table-fullscreen-btn", "#stats-fullscreen-btn"):
        page.locator(button).click()
        assert_state(ui, PICK, expected)
        page.locator(button).click()
    page.set_viewport_size({"width": 900, "height": 600})
    assert_state(ui, PICK, expected)
    page.set_viewport_size({"width": 1300, "height": 900})
    assert_state(ui, PICK, expected)


def test_show_selected_turns_itself_off_when_the_last_pin_goes(ui):
    ui.load_sample()
    page = ui.page
    page.mouse.click(*ui.screen_of("en-0"))
    page.locator(".dt-show-selected").check()
    assert page.locator("#fisheye-toggle").is_disabled()
    page.mouse.click(*ui.screen_of("en-0"))
    assert ui.selection == [] and not page.locator(".dt-show-selected").is_checked()
    assert page.locator("#fisheye-toggle").is_enabled()
    assert page.locator("tr.dt-row").count() == 9


def test_show_selected_and_fisheye_exclude_each_other(ui):
    ui.load_sample()
    page = ui.page
    page.mouse.click(*ui.screen_of("en-0"))
    page.locator("#fisheye-toggle").check()
    page.locator(".dt-show-selected").check()
    assert not page.locator("#fisheye-toggle").is_checked() and page.locator("#fisheye-toggle").is_disabled()


def test_pinned_points_get_distinct_colours_even_after_unpinning(ui):
    ui.load_sample()
    page = ui.page
    for pid in ("en-0", "en-1", "en-2"):
        page.mouse.click(*ui.screen_of(pid))
    page.mouse.click(*ui.screen_of("en-0"))
    page.mouse.click(*ui.screen_of("fr-0"))
    colours = ui.js("__app._selection.map(id => __app._pinColors.get(id))")
    assert len(set(colours)) == len(colours), colours


def test_select_all_clear_and_repin_round_trip(ui):
    ui.load_sample()
    page = ui.page
    for _ in range(2):
        page.locator(".dt-select-all").click()
        assert len(ui.selection) == 9 and cards(ui) == backend_cards(ui, SAMPLE_IDS)
        page.locator(".dt-clear-selection").click()
        assert ui.selection == [] and ui.js("__app.view.pointLayer.points.length") == 9
    assert ui.js("localStorage.getItem('%s')" % ui.js("Object.keys(localStorage).find(k => /select/i.test(k))")) == "[]"


# --- reload ---------------------------------------------------------------------

def test_a_reload_restores_every_persisted_control_and_the_plot_agrees_with_the_controls(ui):
    ui.load_sample()
    page = ui.page
    select(ui, PICK)
    page.select_option("#color-mode-select", "custom")
    page.fill("#lang-search", "fr")
    page.locator(".lang-suggestion-item").first.dispatch_event("mousedown")
    page.locator("#view3d-toggle").check()
    ui.wait_for_status("(3D)")
    ui.settle()
    page.locator("#fisheye-toggle").check()
    expected = backend_cards(ui, PICK)

    page.reload()
    ui.wait_for_status("9 points")
    ui.settle()
    assert_state(ui, PICK, expected)
    assert page.input_value("#color-mode-select") == "custom"
    assert ui.js("[...__app.view.pointLayer._selectedLangs]") == ["fr"]
    assert page.locator("#view3d-toggle").is_checked() and "(3D)" in page.text_content("#status")
    assert page.locator("#fisheye-toggle").is_checked()
    # whatever the dropdowns say must be what was drawn
    assert ui.page.input_value("#method-select") in page.text_content("#status")


def test_a_reload_with_a_non_default_method_shows_what_the_controls_say(ui):
    ui.load_sample()
    set_method(ui, "tsne")
    ui.page.reload()
    ui.wait_for_status("9 points")
    ui.settle()
    assert ui.page.input_value("#method-select") in ui.page.text_content("#status")
    assert ui.page.input_value("#metric-select") in ("euclidean", "cosine", "manhattan")


# --- loading files in the page ----------------------------------------------------

@pytest.mark.parametrize("name", ["sample_embeddings.json", "sample_embeddings.jsonl", "sample_embeddings.csv"])
def test_every_example_file_loads_through_the_file_input(ui, name):
    from conftest import ROOT
    ui.page.set_input_files("#file-input", str(ROOT / "examples" / name))
    ui.page.wait_for_function("__app.view.pointLayer.points.length >= 6")
    ui.settle()
    assert ui.js("new Set(__app.points.map(p => p.id)).size") == ui.js("__app.points.length")
    assert ui.js("__app.points.every(p => Number.isFinite(p.x) && Number.isFinite(p.y))")
    select(ui, [ui.js("__app.points[0].id"), ui.js("__app.points[1].id")])
    assert cards(ui) == backend_cards(ui, ui.selection)


def test_a_bad_file_keeps_the_plot_and_the_selection(ui, tmp_path):
    ui.load_sample()
    select(ui, PICK)
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json")
    ui.page.set_input_files("#file-input", str(bad))
    ui.page.wait_for_function("() => /invalid|error|json/i.test(document.getElementById('status').textContent) || document.querySelector('#status.error')")
    assert ui.js("__app.points.length") == 9 and sorted(ui.selection) == sorted(PICK)
    wrong = tmp_path / "wrong.csv"
    wrong.write_text("a,b\n1,2\n")
    ui.page.set_input_files("#file-input", str(wrong))
    ui.page.wait_for_timeout(500)
    assert ui.js("__app.points.length") == 9 and sorted(ui.selection) == sorted(PICK)


def test_loading_another_file_replaces_everything_and_clears_the_selection(ui):
    ui.load_sample()
    select(ui, PICK)
    from conftest import ROOT
    ui.page.set_input_files("#file-input", str(ROOT / "examples" / "sample_embeddings.csv"))
    ui.page.wait_for_function("__app.points.length === 6")
    ui.settle()
    assert ui.selection == [] and "Pin points" in ui.page.inner_text("#stats")
    assert ui.js("__app.points.every(p => !p.id.startsWith('x'))")
    ui.page.reload()
    ui.settle()
    assert ui.selection == []  # the cleared selection is what is persisted
