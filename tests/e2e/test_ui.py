"""End-to-end checks of the flows that unit tests can't reach: they drive the
real page against the real backend with the 9-point sample dataset
(en/fr/de x 3 sentences)."""
import json

import pytest

pytestmark = pytest.mark.e2e


def test_default_colouring_is_per_language(ui):
    ui.load_sample()
    assert ui.page.input_value("#color-mode-select") == "language"
    assert sorted(ui.page.locator("#color-legend .legend-item").all_inner_texts()) == ["de", "en", "fr"]
    colours = ui.js("[...new Set(__app.view.pointLayer.points.map(d => __app.view.pointLayer._colorFor(d)))]")
    assert len(colours) == 3
    assert ui.page.locator("#lang-picker").is_hidden()


def test_colour_modes_switch_legend_and_picker(ui):
    ui.load_sample()
    ui.page.select_option("#color-mode-select", "family")
    assert ui.page.locator("#color-legend .legend-item").count() >= 2
    ui.page.select_option("#color-mode-select", "custom")
    assert ui.page.locator("#lang-picker").is_visible()
    assert ui.page.locator("#color-legend .legend-item").count() == 0


def test_clicking_a_point_pins_and_unpins_it(ui):
    ui.load_sample()
    x, y = ui.screen_of("en-0")
    ui.page.mouse.click(x, y)
    assert ui.selection == ["en-0"]
    ui.page.mouse.click(x, y)
    assert ui.selection == []


def test_clicking_a_table_row_toggles_its_pin(ui):
    ui.load_sample()
    ui.page.locator("tr.dt-row").nth(0).locator("td").nth(3).click()
    assert len(ui.selection) == 1


def test_search_filters_the_table(ui):
    ui.load_sample()
    ui.page.fill(".dt-search", "lang=fr")
    assert ui.page.locator("tr.dt-row").count() == 3


def test_right_drag_selects_the_points_in_the_box(ui):
    ui.load_sample()
    ids = ["en-0", "fr-0"]
    (x0, y0), (x1, y1) = (ui.screen_of(i) for i in ids)
    left, right = min(x0, x1) - 15, max(x0, x1) + 15
    top, bottom = min(y0, y1) - 15, max(y0, y1) + 15
    expected = ui.js(
        """([l, t, r, b]) => __app.view.pointLayer.points.filter(d => {
            const [x, y] = __app.view.pointLayer._displayedPosition(d);
            const [sx, sy] = __app.view.axes.transform.apply([x, y]);
            const box = __app.view.canvas.getBoundingClientRect(), m = __app.view.margin;
            const cx = box.left + m.left + sx, cy = box.top + m.top + sy;
            return cx >= l && cx <= r && cy >= t && cy <= b;
        }).map(d => d.id)""",
        [left, top, right, bottom],
    )
    assert set(ids) <= set(expected)
    ui.page.mouse.move(left, top)
    ui.page.mouse.down(button="right")
    ui.page.mouse.move(right, bottom, steps=5)
    ui.page.mouse.up(button="right")
    assert sorted(ui.selection) == sorted(expected)


def test_reprojecting_keeps_selection_and_colouring(ui):
    ui.load_sample()
    ui.page.select_option("#color-mode-select", "custom")
    ui.page.fill("#lang-search", "fr")
    ui.page.locator(".lang-suggestion-item").first.dispatch_event("mousedown")
    x, y = ui.screen_of("en-1")
    ui.page.mouse.click(x, y)
    ui.page.select_option("#metric-select", "cosine")
    ui.wait_for_status("9 points")
    ui.settle()
    assert ui.selection == ["en-1"]
    assert ui.js("[...__app.view.pointLayer._selectedLangs]") == ["fr"]


def test_3d_view_rotates_and_still_hit_tests(ui):
    ui.load_sample()
    ui.page.mouse.click(*ui.screen_of("de-1"))
    ui.page.locator("#view3d-toggle").check()
    ui.wait_for_status("(3D)")
    ui.settle()
    assert ui.js("__app.view.pointLayer.dims") == 3
    assert ui.selection == ["de-1"]

    box = ui.canvas_box()
    yaw = ui.js("__app.view.pointLayer._yaw")
    ui.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    ui.page.mouse.down()
    ui.page.mouse.move(box["x"] + box["width"] / 2 + 150, box["y"] + box["height"] / 2 + 40, steps=6)
    ui.page.mouse.up()
    assert ui.js("__app.view.pointLayer._yaw") != yaw
    assert ui.selection == ["de-1"]  # a rotate-drag is not a click

    ui.page.mouse.move(*ui.screen_of("en-0"))
    assert ui.js("__app.view._hoveredId") == "en-0"

    ui.page.locator("#view3d-reset").click()
    assert ui.js("__app.view.pointLayer._yaw") == pytest.approx(0.6)
    ui.page.locator("#view3d-toggle").uncheck()
    ui.wait_for_status("umap")
    ui.settle()
    assert ui.js("__app.view.pointLayer.dims") == 2


def test_a_page_reload_keeps_the_colour_mode_and_chosen_languages(ui):
    ui.load_sample()
    ui.page.select_option("#color-mode-select", "family")
    ui.page.reload()
    ui.settle()
    assert ui.page.input_value("#color-mode-select") == "family"
    assert ui.js("__app.view.pointLayer._colorMode") == "family"

    ui.page.select_option("#color-mode-select", "custom")
    ui.page.fill("#lang-search", "de")
    ui.page.locator("#lang-suggestions > *").first.click()
    chosen = ui.js("__app.langFilter.getSelected()")
    assert len(chosen) == 1
    ui.page.reload()
    ui.settle()
    assert ui.page.input_value("#color-mode-select") == "custom"
    assert ui.js("__app.langFilter.getSelected()") == chosen
    assert ui.js("[...__app.view.pointLayer._selectedLangs]") == chosen
    assert ui.page.locator("#lang-chips .lang-chip").count() == 1


def test_a_page_reload_keeps_the_3d_view(ui):
    ui.load_sample()
    ui.page.locator("#view3d-toggle").check()
    ui.wait_for_status("(3D)")
    ui.page.reload()
    ui.wait_for_status("(3D)")
    ui.settle()
    assert ui.js("__app.view.pointLayer.dims") == 3
    assert ui.page.locator("#view3d-toggle").is_checked()
    assert ui.page.locator("#view3d-options").is_visible()

    ui.page.locator("#view3d-toggle").uncheck()
    ui.wait_for_status("umap")
    ui.page.reload()
    ui.settle()
    assert ui.js("__app.view.pointLayer.dims") == 2


def test_3d_drag_outside_the_box_pans_instead_of_rotating(ui):
    ui.load_sample()
    ui.page.locator("#view3d-toggle").check()
    ui.wait_for_status("(3D)")
    ui.settle()
    assert ui.js("__app.view.pointLayer.boxHull().length") >= 4

    box = ui.canvas_box()
    yaw = ui.js("__app.view.pointLayer._yaw")
    pan = ui.js("__app.view.axes.transform.x")
    ui.page.mouse.move(box["x"] + 8, box["y"] + 8)
    ui.page.mouse.down()
    ui.page.mouse.move(box["x"] + 60, box["y"] + 40, steps=5)
    ui.page.mouse.up()
    assert ui.js("__app.view.pointLayer._yaw") == yaw
    assert ui.js("__app.view.axes.transform.x") != pan


def test_fisheye_hit_tests_at_displaced_positions(ui):
    ui.load_sample()
    ui.page.locator("#fisheye-toggle").check()
    box = ui.canvas_box()
    cx, cy = ui.js("[__app.view._lensCenter.x, __app.view._lensCenter.y]")
    ui.page.mouse.move(box["x"] + 5, box["y"] + 5)  # draw once with the lens on
    near = ui.js(
        """([cx, cy]) => __app.view.pointLayer.points.map(d => {
            const [x, y] = __app.view.pointLayer._displayedPosition(d);
            return [d.id, Math.hypot(x - cx, y - cy)];
        }).sort((a, b) => a[1] - b[1])[0][0]""",
        [cx, cy],
    )
    ui.page.mouse.move(*ui.screen_of(near))
    assert ui.js("__app.view._hoveredId") == near


def test_tokens_overlay_follows_the_pinned_sentence(ui):
    ui.load_sample()
    ui.page.mouse.click(*ui.screen_of("en-0"))
    row = ui.page.locator("tr.dt-row").first
    row.locator(".actions-menu-btn").click()
    ui.page.locator(".actions-menu-dropdown.open .actions-menu-line", has_text="Tokens").click()
    ui.page.wait_for_function("__app.view.pointLayer._tokenOverlayEntries.length > 0")
    ui.page.locator("#view3d-toggle").check()
    ui.wait_for_status("(3D)")
    ui.settle()
    assert ui.js("__app.view.pointLayer._tokenOverlayEntries.length") == 0  # a refit drops them


def test_select_translations_pins_the_whole_group(ui):
    ui.load_sample()
    ui.page.mouse.click(*ui.screen_of("en-0"))
    ui.page.locator("tr.dt-row").first.locator(".actions-menu-btn").click()
    ui.page.locator(".actions-menu-dropdown.open .actions-menu-line", has_text="translations").click()
    assert sorted(ui.selection) == ["de-0", "en-0", "fr-0"]
    assert ui.page.locator(".dt-show-selected").is_checked()


def test_flores_error_is_shown_in_the_sidebar(ui):
    ui.page.route("**/dataset/flores", lambda r: r.fulfill(
        status=400, content_type="application/json", body=json.dumps({"detail": "unknown language zzz"})))
    ui.page.locator("#flores-controls summary").click()
    ui.page.click("#flores-load-button")
    ui.page.wait_for_selector("#flores-error:not([hidden])")
    assert "unknown language zzz" in ui.page.inner_text("#flores-error")


def test_cancel_stops_a_running_flores_load(ui):
    pending, cancels = [], []
    ui.page.route("**/dataset/flores/cancel", lambda r: (cancels.append(1), r.fulfill(
        status=200, content_type="application/json", body='{"cancelled": true}')))
    ui.page.route("**/dataset/flores", lambda r: pending.append(r) if r.request.url.endswith("/flores") else r.fallback())
    ui.page.locator("#flores-controls summary").click()
    ui.page.click("#flores-load-button")
    ui.page.wait_for_selector("#loading-cancel:not([hidden])")
    ui.page.click("#loading-cancel")
    ui.page.wait_for_function("!document.getElementById('loading-overlay').classList.contains('visible')")
    assert cancels == [1]
    assert "cancelled" in ui.page.inner_text("#status")
    assert ui.page.locator("#flores-load-button").is_enabled()
    for route in pending:
        route.abort()


def test_canvas_follows_the_window_size(ui):
    ui.load_sample()
    ui.page.set_viewport_size({"width": 1300, "height": 1200})
    ui.page.wait_for_function(
        "() => { const r = document.querySelector('#projection').getBoundingClientRect();"
        " return document.querySelector('#projection canvas').getBoundingClientRect().height === r.height; }"
    )
    assert ui.js("document.querySelector('#projection canvas').getBoundingClientRect().bottom") == ui.js(
        "document.querySelector('#projection').getBoundingClientRect().bottom"
    )


def test_tokens_action_is_disabled_on_tsne_instead_of_switching_to_umap(ui):
    ui.load_sample()
    ui.page.select_option("#method-select", "tsne")
    ui.wait_for_status("tsne")
    ui.settle()
    ui.page.mouse.click(*ui.screen_of("de-1"))
    ui.page.locator(".actions-menu-btn").first.click()
    line = ui.page.locator(".actions-menu-line", has_text="Tokens")
    assert "actions-menu-disabled" in line.get_attribute("class")
    assert ui.js("document.getElementById('method-select').value") == "tsne"


def test_a_page_reload_keeps_the_fisheye_lens(ui):
    ui.load_sample()
    ui.page.locator("#fisheye-toggle").check()
    ui.page.locator("#fisheye-size").fill("150")
    ui.page.select_option("#fisheye-style-select", "geometric")
    ui.page.reload()
    ui.settle()
    assert ui.page.locator("#fisheye-toggle").is_checked()
    assert ui.js("__app.view._lensCenter !== null")
    assert ui.js("__app.view._fisheyeRadius") == 150
    assert ui.js("__app.view._fisheyeStyle") == "geometric"
    assert ui.page.locator("#fisheye-options").is_visible()

    ui.page.locator("#fisheye-toggle").uncheck()
    ui.page.reload()
    ui.settle()
    assert not ui.page.locator("#fisheye-toggle").is_checked()
    assert ui.js("__app.view._lensCenter") is None


def test_a_page_reload_keeps_the_selection(ui):
    ui.load_sample()
    ids = ui.js("__app.points.slice(0, 3).map(p => p.id)")
    ui.js("ids => __app.selectPoints(__app.points.filter(p => ids.includes(p.id)))", ids)
    chosen = ui.selection
    assert len(chosen) == 3
    ui.page.reload()
    ui.settle()
    assert ui.selection == chosen

    ui.js("__app.clearSelection()")
    ui.page.reload()
    ui.settle()
    assert ui.selection == []


def test_a_zoomed_view_keeps_its_points_in_place_when_a_panel_is_collapsed(ui):
    ui.load_sample()
    box = ui.canvas_box()
    ui.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    ui.page.mouse.wheel(0, -400)
    ui.settle()
    assert ui.js("__app.view.axes.transform.k") > 1
    point = ui.js("__app.points[0].id")
    before = ui.screen_of(point)

    ui.page.locator('[data-collapse="data-table-panel"]').click()
    ui.page.wait_for_function("document.getElementById('projection').clientHeight > %d" % (box["height"] + 20))
    after = ui.screen_of(point)
    assert abs(after[0] - before[0]) < 1 and abs(after[1] - before[1]) < 1


def test_arrow_keys_and_wasd_pan_the_view_but_not_while_typing(ui):
    ui.load_sample()
    ui.page.locator("#view3d-toggle").check()
    ui.wait_for_status("(3D)")
    ui.settle()
    x, y = ui.js("[__app.view.axes.transform.x, __app.view.axes.transform.y]")

    ui.page.keyboard.press("ArrowRight")
    assert ui.js("__app.view.axes.transform.x") < x
    ui.page.keyboard.press("d")
    ui.page.keyboard.press("s")
    assert ui.js("__app.view.axes.transform.y") < y

    ui.page.keyboard.press("ArrowLeft")
    ui.page.keyboard.press("a")
    ui.page.keyboard.press("ArrowDown")
    ui.page.keyboard.press("w")
    ui.page.keyboard.press("ArrowUp")
    ui.page.keyboard.press("s")
    ui.page.keyboard.press("w")
    ui.page.select_option("#color-mode-select", "custom")
    x_now = ui.js("__app.view.axes.transform.x")
    ui.page.locator("#lang-search").focus()
    ui.page.keyboard.type("dd")
    assert ui.js("__app.view.axes.transform.x") == x_now


def test_a_touchpad_pinch_does_not_zoom_the_page_but_a_mouse_ctrl_wheel_does(ui):
    ui.load_sample()
    result = ui.js(
        """() => {
            const fire = deltaY => {
                const e = new WheelEvent('wheel', { ctrlKey: true, deltaY, cancelable: true, bubbles: true });
                document.getElementById('sidebar').dispatchEvent(e);
                return e.defaultPrevented;
            };
            return [fire(-2.5), fire(-100)];
        }"""
    )
    assert result == [True, False]


def _use_small_network(ui, hidden="8", steps=60):
    ui.js(
        "([h, s]) => { document.getElementById('net-hidden').value = h; document.getElementById('net-steps').value = s;"
        " }",
        [hidden, str(steps)],
    )


def test_parametric_umap_trains_the_chosen_network_and_logs_each_trial(ui):
    ui.load_sample()
    _use_small_network(ui)
    ui.page.select_option("#method-select", "parametric-umap")
    ui.wait_for_status("parametric-umap")
    ui.settle()

    assert ui.js("!document.getElementById('parametric-params').hidden")
    assert "60 steps" in ui.page.text_content("#training-summary") and "(8)" in ui.page.text_content("#training-summary")
    assert "Neighbour retention" in ui.page.inner_text("#projection-quality")
    assert ui.js("document.querySelectorAll('#loss-curve polyline').length") == 1
    assert ui.js("document.querySelectorAll('#trial-log li').length") == 2  # the default network trained at page load comes first

    ui.js("document.getElementById('net-hidden').value = '4,4'")
    ui.page.evaluate("document.getElementById('refit-button').click()")
    ui.page.wait_for_function("document.querySelectorAll('#trial-log li').length === 3")
    assert "(4,4)" in ui.page.text_content("#training-summary")


def test_the_network_settings_are_only_shown_for_parametric_umap(ui):
    ui.load_sample()
    assert ui.js("document.getElementById('parametric-params').hidden")
    ui.page.select_option("#method-select", "tsne")
    ui.wait_for_status("tsne")
    ui.settle()
    assert ui.js("document.getElementById('parametric-params').hidden && document.getElementById('umap-params').hidden")


def test_tokens_action_works_on_parametric_umap(ui):
    ui.load_sample()
    _use_small_network(ui)
    ui.page.select_option("#method-select", "parametric-umap")
    ui.wait_for_status("parametric-umap")
    ui.settle()
    ui.page.mouse.click(*ui.screen_of("de-1"))
    ui.page.locator(".actions-menu-btn").first.click()
    line = ui.page.locator(".actions-menu-line", has_text="Tokens")
    assert "actions-menu-disabled" not in (line.get_attribute("class") or "")

