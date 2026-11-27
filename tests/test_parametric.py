import numpy as np
import pytest
from fastapi.testclient import TestClient

import server
from backend.dataset import DatasetStore
from backend.parametric import NetworkSettings
from backend.projection import Projector
from backend.quality import neighbour_overlap
from backend.umap_import import umap
from tests.test_projection import FLORES, LANGS, _dataset, _edit

SMALL = NetworkSettings.parse("16,16", steps=150, batch_size=64)


@pytest.fixture
def store():
    store = DatasetStore()
    store.replace(_dataset(LANGS[:2]), FLORES)
    return store


@pytest.fixture
def projector(store):
    return Projector(store)


def _by_id(result):
    return {p["id"]: p for p in result["points"]}


def test_settings_default_and_parse():
    assert NetworkSettings.parse() == NetworkSettings()
    parsed = NetworkSettings.parse(" 128, 64 ", steps=10, learning_rate=0.01, batch_size=32)
    assert parsed.hidden == (128, 64) and parsed.hidden_text == "128,64" and parsed.steps == 10
    assert NetworkSettings.parse("").hidden == ()  # a linear map


@pytest.mark.parametrize("hidden", ["a,b", "0", "5000", "1,2,3,4,5,6,7"])
def test_settings_reject_bad_layer_lists(hidden):
    with pytest.raises(ValueError):
        NetworkSettings.parse(hidden)


def test_the_first_projection_trains_a_network_and_reports_it(projector):
    result = projector.project("parametric-umap", "euclidean", network=SMALL)

    assert result["method"] == "parametric-umap"
    assert len(result["points"]) == 60 and result["n_overlaid"] == 0
    assert result["params"]["hidden"] == "16,16" and result["params"]["steps"] == 150
    training = result["training"]
    assert training["steps"] == 150 and training["n_parameters"] > 0
    assert 0 < len(training["losses"]) <= 60 and training["final_loss"] == training["losses"][-1]
    assert 0 <= result["knn_overlap"] <= 1


def test_the_same_request_reuses_the_network(projector, monkeypatch):
    fits = []
    real_fit = umap.UMAP.fit
    monkeypatch.setattr(umap.UMAP, "fit", lambda self, X, *a, **k: (fits.append(len(X)), real_fit(self, X, *a, **k))[1])

    first = projector.project("parametric-umap", "euclidean", network=SMALL)
    second = projector.project("parametric-umap", "euclidean", network=SMALL)

    assert fits == [60] and second["fit_id"] == first["fit_id"]
    assert _by_id(second) == _by_id(first)


@pytest.mark.parametrize("changed", [NetworkSettings.parse("8", steps=150, batch_size=64), NetworkSettings.parse("16,16", steps=120, batch_size=64)])
def test_changing_the_network_trains_a_new_one(projector, changed):
    first = projector.project("parametric-umap", "euclidean", network=SMALL)
    second = projector.project("parametric-umap", "euclidean", network=changed)
    assert second["fit_id"] != first["fit_id"]


def test_refit_trains_again(projector):
    first = projector.project("parametric-umap", "euclidean", network=SMALL)
    assert projector.project("parametric-umap", "euclidean", network=SMALL, refit=True)["fit_id"] != first["fit_id"]


def test_added_points_are_placed_by_the_network_and_nothing_moves(projector, store):
    before = projector.project("parametric-umap", "euclidean", network=SMALL)
    _edit(store, LANGS[:3])
    after = projector.project("parametric-umap", "euclidean", network=SMALL)

    assert after["fit_id"] == before["fit_id"] and after["n_overlaid"] == 30
    old, new = _by_id(before), _by_id(after)
    assert all(new[i]["x"] == old[i]["x"] and new[i]["y"] == old[i]["y"] for i in old)
    assert {i for i, p in new.items() if p.get("overlaid")} == {f"fra_Latn-{i}" for i in range(30)}


def test_fine_tuning_folds_the_added_points_in_and_keeps_the_old_ones_close(projector, store):
    before = projector.project("parametric-umap", "euclidean", network=SMALL)
    _edit(store, LANGS[:3])
    after = projector.project("parametric-umap", "euclidean", network=SMALL, fine_tune=True, fine_tune_steps=100, keep_weight=10)

    assert after["n_overlaid"] == 0 and after["fit_id"] != before["fit_id"]
    assert after["training"]["kind"] == "fine-tuned" and after["training"]["steps"] == 100
    old, new = _by_id(before), _by_id(after)
    spread = np.std([[p["x"], p["y"]] for p in before["points"]])
    shift = np.mean([np.hypot(new[i]["x"] - old[i]["x"], new[i]["y"] - old[i]["y"]) for i in old])
    assert shift < 0.5 * spread


def test_fine_tuning_without_new_points_changes_nothing(projector):
    first = projector.project("parametric-umap", "euclidean", network=SMALL)
    again = projector.project("parametric-umap", "euclidean", network=SMALL, fine_tune=True)
    assert again["fit_id"] == first["fit_id"] and again["training"]["kind"] == "trained"


def test_three_dimensional_networks_output_three_coordinates(projector):
    result = projector.project("parametric-umap", "euclidean", n_components=3, network=SMALL)
    assert all({"x", "y", "z"} <= set(p) for p in result["points"])


def test_tokens_are_mapped_by_the_network(store):
    store.replace(_dataset(LANGS[:2], tokens=True), FLORES)
    projector = Projector(store)
    projector.project("parametric-umap", "euclidean", network=SMALL)

    tokens = projector.project_tokens("eng_Latn-0", "euclidean", method="parametric-umap", network=SMALL)["tokens"]

    assert [t["token"] for t in tokens] == ["t0", "t1", "t2"]
    assert all(np.isfinite(t["x"]) and np.isfinite(t["y"]) for t in tokens)


def test_neighbour_overlap_is_one_for_a_layout_that_is_the_data():
    data = np.random.default_rng(0).normal(size=(40, 2))
    assert neighbour_overlap(data, data, "euclidean") == 1.0
    assert neighbour_overlap(data, np.random.default_rng(1).normal(size=(40, 2)), "euclidean") < 0.5


def test_every_method_reports_its_neighbour_overlap(projector):
    assert 0 <= projector.project("umap", "euclidean")["knn_overlap"] <= 1
    assert 0 <= projector.project("tsne", "euclidean")["knn_overlap"] <= 1


def test_the_endpoint_trains_and_validates():
    server.store.replace(_dataset(LANGS[:2]), FLORES)
    client = TestClient(server.app)

    ok = client.get("/project?method=parametric-umap&hidden=8,8&steps=100&batch_size=32")
    assert ok.status_code == 200 and ok.json()["params"]["hidden"] == "8,8"
    assert client.get("/project?method=parametric-umap&hidden=banana").status_code == 400
    assert client.get("/project?method=parametric-umap&steps=0").status_code == 422
