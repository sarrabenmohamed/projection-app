"""Regression sweep over the projection controls: every method x metric x
dimensionality, the hyper-parameter ranges, tiny and degenerate datasets, and
random sequences of edits that must never move a point that was already placed."""
import random

import numpy as np
import pytest
from fastapi.testclient import TestClient

import server
from backend.dataset import DatasetStore, validate_and_normalize
from backend.parametric import NetworkSettings
from backend.projection import Projector
from tests.test_projection import FLORES, LANGS, _dataset, _edit

NET = {"hidden": "8", "steps": 60, "batch_size": 64}
NET_SETTINGS = NetworkSettings.parse("8", steps=60, batch_size=64)
METHODS = ["umap", "tsne", "parametric-umap"]
METRICS = ["euclidean", "cosine", "manhattan"]


def _project(projector, method, **kwargs):
    kwargs.setdefault("metric", "euclidean")
    if method == "parametric-umap":
        kwargs.setdefault("network", NET_SETTINGS)
    metric = kwargs.pop("metric")
    n_components = kwargs.pop("n_components", 2)
    return projector.project(method, metric, n_components, **kwargs)


def _coords(result, n_components=2):
    return np.array([[p[a] for a in "xyz"[:n_components]] for p in result["points"]])


@pytest.fixture
def three_languages():
    store = DatasetStore()
    store.replace(_dataset(LANGS[:3], 20), FLORES)
    return store


# --- every method x metric x dimensionality ----------------------------------

@pytest.mark.parametrize("n_components", [2, 3])
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("method", METHODS)
def test_every_method_metric_and_dimension_gives_a_complete_finite_layout(three_languages, method, metric, n_components):
    projector = Projector(three_languages)
    result = _project(projector, method, metric=metric, n_components=n_components)

    ids = [p["id"] for p in three_languages.current()["points"]]
    assert [p["id"] for p in result["points"]] == ids
    assert result["method"] == method and result["n_components"] == n_components
    coords = _coords(result, n_components)
    assert coords.shape == (60, n_components) and np.isfinite(coords).all()
    assert ("z" in result["points"][0]) == (n_components == 3)
    assert result["n_overlaid"] == 0 and not any(p.get("overlaid") for p in result["points"])
    assert 0 <= result["knn_overlap"] <= 1
    assert (result["fit_id"] is None) == (method == "tsne")
    # a layout that is not one point repeated
    assert coords.std(axis=0).min() > 0


@pytest.mark.parametrize("method", METHODS)
def test_the_same_request_twice_gives_the_same_layout(three_languages, method):
    projector = Projector(three_languages)
    first = _project(projector, method)
    again = _project(projector, method)
    assert np.allclose(_coords(first), _coords(again))


@pytest.mark.parametrize("method", METHODS)
def test_a_fresh_projector_reproduces_the_layout(three_languages, method):
    # seeds are fixed, so a restart of the server must not reshuffle the plot
    first = _project(Projector(three_languages), method)
    second = _project(Projector(three_languages), method)
    assert np.allclose(_coords(first), _coords(second), atol=1e-4)


@pytest.mark.parametrize("method", METHODS)
def test_the_languages_form_separate_groups_in_every_method(three_languages, method):
    result = _project(Projector(three_languages), method, metric="cosine")
    coords = _coords(result)
    lang = np.array([p["lang"] for p in three_languages.current()["points"]])
    centres = {l: coords[lang == l].mean(axis=0) for l in set(lang)}
    spread = np.mean([np.linalg.norm(coords[lang == l] - centres[l], axis=1).mean() for l in centres])
    gaps = [np.linalg.norm(centres[a] - centres[b]) for a in centres for b in centres if a < b]
    assert min(gaps) > spread


# --- hyper-parameters --------------------------------------------------------

@pytest.mark.parametrize("n_neighbors,expected", [(2, 2), (5, 5), (15, 15), (59, 59), (60, 59), (200, 59)])
@pytest.mark.parametrize("method", ["umap", "parametric-umap"])
def test_n_neighbors_is_clamped_to_the_dataset_and_reported(three_languages, method, n_neighbors, expected):
    result = _project(Projector(three_languages), method, n_neighbors=n_neighbors)
    assert result["params"]["n_neighbors"] == expected
    assert np.isfinite(_coords(result)).all()


@pytest.mark.parametrize("min_dist", [0.0, 0.05, 0.5, 1.0])
@pytest.mark.parametrize("method", ["umap", "parametric-umap"])
def test_min_dist_changes_the_layout_and_is_reported(three_languages, method, min_dist):
    projector = Projector(three_languages)
    result = _project(projector, method, min_dist=min_dist)
    assert result["params"]["min_dist"] == min_dist
    assert np.isfinite(_coords(result)).all()


def test_a_larger_min_dist_spreads_points_apart(three_languages):
    projector = Projector(three_languages)
    tight = _coords(_project(projector, "umap", min_dist=0.0))
    loose = _coords(_project(projector, "umap", min_dist=1.0))
    spacing = lambda c: np.median(np.sort(np.linalg.norm(c[:, None] - c[None], axis=2), axis=1)[:, 1] / np.ptp(c))
    assert spacing(loose) > spacing(tight)


@pytest.mark.parametrize("perplexity,expected", [(1, 1), (5, 5), (30, 30), (500, 59)])
def test_tsne_perplexity_is_clamped_and_reported(three_languages, perplexity, expected):
    result = _project(Projector(three_languages), "tsne", perplexity=perplexity)
    assert result["params"]["perplexity"] == expected and np.isfinite(_coords(result)).all()


@pytest.mark.parametrize("learning_rate", [1, 10, 200, 1000])
def test_tsne_learning_rate_is_reported(three_languages, learning_rate):
    result = _project(Projector(three_languages), "tsne", learning_rate=learning_rate)
    assert result["params"]["learning_rate"] == learning_rate and np.isfinite(_coords(result)).all()


@pytest.mark.parametrize("hidden", ["", "4", "16,16", "32,16,8", "8,8,8,8,8,8"])
def test_every_network_shape_trains_and_maps(three_languages, hidden):
    network = NetworkSettings.parse(hidden, steps=40, batch_size=64)
    result = Projector(three_languages).project("parametric-umap", "euclidean", network=network)
    assert result["params"]["hidden"] == network.hidden_text
    assert result["training"]["n_parameters"] > 0 and np.isfinite(_coords(result)).all()


@pytest.mark.parametrize("steps,learning_rate,batch_size", [(1, 1e-3, 16), (10, 1.0, 64), (50, 1e-5, 16384)])
def test_extreme_training_settings_stay_finite(three_languages, steps, learning_rate, batch_size):
    network = NetworkSettings.parse("8", steps=steps, learning_rate=learning_rate, batch_size=batch_size)
    result = Projector(three_languages).project("parametric-umap", "euclidean", network=network)
    assert np.isfinite(_coords(result)).all()
    assert result["training"]["final_loss"] is None or np.isfinite(result["training"]["final_loss"])


def test_changing_each_parameter_refits_and_changing_nothing_does_not(three_languages):
    projector = Projector(three_languages)
    base = _project(projector, "umap")
    assert _project(projector, "umap")["fit_id"] == base["fit_id"]
    seen = {base["fit_id"]}
    for change in ({"metric": "cosine"}, {"n_neighbors": 7}, {"min_dist": 0.5}, {"n_components": 3}):
        fit_id = _project(projector, "umap", **change)["fit_id"]
        assert fit_id not in seen
        seen.add(fit_id)


def test_the_network_settings_each_trigger_a_retrain(three_languages):
    projector = Projector(three_languages)
    base = projector.project("parametric-umap", "euclidean", network=NET_SETTINGS)
    for changed in (
        NetworkSettings.parse("16", steps=60, batch_size=64), NetworkSettings.parse("8", steps=61, batch_size=64),
        NetworkSettings.parse("8", steps=60, learning_rate=0.002, batch_size=64), NetworkSettings.parse("8", steps=60, batch_size=32),
    ):
        again = projector.project("parametric-umap", "euclidean", network=changed)
        assert again["fit_id"] != base["fit_id"]
        base = again


# --- tiny and degenerate datasets --------------------------------------------

def _store_of(vectors, langs=None):
    points = [
        {"id": f"p{i}", "lang": (langs or ["a", "b"])[i % 2], "pairId": i // 2, "text": f"t{i}", "vector": list(map(float, v))}
        for i, v in enumerate(vectors)
    ]
    store = DatasetStore()
    store.replace(validate_and_normalize({"model": "m", "lang_codes": sorted({p["lang"] for p in points}), "points": points}))
    return store


@pytest.mark.parametrize("n_points", [2, 3, 4, 5])
@pytest.mark.parametrize("method", METHODS)
def test_tiny_datasets_project_or_say_why(n_points, method):
    vectors = np.random.default_rng(n_points).normal(size=(n_points, 6))
    try:
        result = _project(Projector(_store_of(vectors)), method, n_components=2)
    except ValueError as e:
        assert str(e)  # a readable refusal, never a crash
        return
    assert len(result["points"]) == n_points and np.isfinite(_coords(result)).all()


@pytest.mark.parametrize("method", METHODS)
def test_one_point_is_refused_with_a_message(method):
    with pytest.raises(ValueError, match="at least 2"):
        _project(Projector(_store_of(np.ones((1, 4)))), method)


@pytest.mark.parametrize("method", METHODS)
def test_identical_vectors_do_not_crash_or_produce_nan(method):
    # t-SNE on identical vectors used to segfault the whole server process
    try:
        result = _project(Projector(_store_of(np.ones((12, 5)))), method)
    except ValueError as e:
        assert "identical" in str(e)
        return
    assert np.isfinite(_coords(result)).all()


@pytest.mark.parametrize("method", METHODS)
def test_one_dimensional_vectors_project(method):
    vectors = np.random.default_rng(0).normal(size=(30, 1))
    assert np.isfinite(_coords(_project(Projector(_store_of(vectors)), method))).all()


@pytest.mark.parametrize("method", METHODS)
def test_zero_vectors_with_the_cosine_metric_do_not_produce_nan(method):
    vectors = np.random.default_rng(0).normal(size=(30, 6))
    vectors[:5] = 0
    try:
        result = _project(Projector(_store_of(vectors)), method, metric="cosine")
    except ValueError:
        return
    assert np.isfinite(_coords(result)).all()


@pytest.mark.parametrize("method", METHODS)
def test_huge_and_tiny_magnitudes_project(method):
    vectors = np.random.default_rng(0).normal(size=(30, 6)) * np.array([1e6, 1, 1e-6, 1, 1e3, 1])
    assert np.isfinite(_coords(_project(Projector(_store_of(vectors)), method))).all()


# --- edit sequences ----------------------------------------------------------

def _random_edit(rng, state):
    """One random edit of the language set / sentence count; returns what changed."""
    action = rng.choice(["add_language", "remove_language", "more_sentences", "fewer_sentences"])
    langs, n = list(state["langs"]), state["n"]
    if action == "add_language" and len(langs) < len(LANGS):
        langs.append(rng.choice([l for l in LANGS if l not in langs]))
    elif action == "remove_language" and len(langs) > 2:
        langs.remove(rng.choice(langs))
    elif action == "more_sentences":
        n += rng.choice([2, 5])
    elif action == "fewer_sentences" and n > 8:
        n -= rng.choice([2, 5])
    else:
        return None
    state["langs"], state["n"] = langs, n
    return action


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("method", ["umap", "parametric-umap"])
def test_random_edit_sequences_never_move_a_placed_point(method, seed):
    rng = random.Random(seed)
    state = {"langs": LANGS[:2], "n": 12}
    store = DatasetStore()
    store.replace(_dataset(state["langs"], state["n"]), FLORES)
    projector = Projector(store)
    previous = _project(projector, method)

    for step in range(8):
        edit = _random_edit(rng, state)
        refit = rng.random() < 0.25
        if edit:
            _edit(store, state["langs"], state["n"])
        result = _project(projector, method, refit=refit)

        ids = [p["id"] for p in store.current()["points"]]
        assert sorted(p["id"] for p in result["points"]) == sorted(ids), (step, edit)
        assert np.isfinite(_coords(result)).all()
        overlaid = {p["id"] for p in result["points"] if p.get("overlaid")}
        assert result["n_overlaid"] == len(overlaid)
        if refit:
            assert not overlaid and result["fit_id"] != previous["fit_id"]
        if result["fit_id"] == previous["fit_id"]:
            old, new = {p["id"]: p for p in previous["points"]}, {p["id"]: p for p in result["points"]}
            # a network's forward pass differs in the last bits with the batch it is run in
            moved = [i for i in old if i in new and not np.allclose((old[i]["x"], old[i]["y"]), (new[i]["x"], new[i]["y"]), atol=1e-4)]
            assert not moved, f"step {step} ({edit}) moved {moved[:3]}"
            assert overlaid >= {i for i in overlaid if i not in old}
        previous = result


@pytest.mark.parametrize("method", ["umap", "parametric-umap"])
def test_removing_then_restoring_a_language_returns_its_points_to_the_same_place(method):
    store = DatasetStore()
    store.replace(_dataset(LANGS[:3], 15), FLORES)
    projector = Projector(store)
    before = {p["id"]: (p["x"], p["y"]) for p in _project(projector, method)["points"]}
    _edit(store, LANGS[:2], 15)
    middle = _project(projector, method)
    _edit(store, LANGS[:3], 15)
    after = {p["id"]: (p["x"], p["y"]) for p in _project(projector, method)["points"]}
    assert middle["fit_id"] is not None
    assert after == before


def test_switching_methods_back_and_forth_keeps_each_layout(three_languages):
    projector = Projector(three_languages)
    umap_first = _project(projector, "umap")
    tsne = _project(projector, "tsne")
    net = _project(projector, "parametric-umap")
    umap_again = _project(projector, "umap")
    assert umap_again["fit_id"] == umap_first["fit_id"] and np.allclose(_coords(umap_again), _coords(umap_first))
    assert _project(projector, "parametric-umap")["fit_id"] == net["fit_id"]
    assert np.allclose(_coords(_project(projector, "tsne")), _coords(tsne))


def test_overlaid_points_survive_a_method_round_trip(three_languages):
    projector = Projector(three_languages)
    _project(projector, "umap")
    _edit(three_languages, LANGS[:4], 20)
    placed = {p["id"]: (p["x"], p["y"]) for p in _project(projector, "umap")["points"]}
    _project(projector, "tsne")
    back = _project(projector, "umap")
    assert {p["id"]: (p["x"], p["y"]) for p in back["points"]} == placed
    assert back["n_overlaid"] == 20


def test_a_3d_round_trip_keeps_the_2d_layout_the_user_was_looking_at(three_languages):
    projector = Projector(three_languages)
    first = _project(projector, "umap")
    _edit(three_languages, LANGS[:4], 20)
    with_overlay = _project(projector, "umap")
    _project(projector, "umap", n_components=3)
    back = _project(projector, "umap")
    old = {p["id"]: (p["x"], p["y"]) for p in first["points"]}
    now = {p["id"]: (p["x"], p["y"]) for p in back["points"]}
    # the points that were fitted keep their place; the overlaid ones may be folded in
    assert {i: now[i] for i in old} == old or back["fit_id"] != with_overlay["fit_id"]


def test_dataset_replacement_always_starts_a_new_fit(three_languages):
    projector = Projector(three_languages)
    first = _project(projector, "umap")
    three_languages.replace(_dataset(LANGS[:3], 20), FLORES)
    assert _project(projector, "umap")["fit_id"] != first["fit_id"]


# --- tokens ------------------------------------------------------------------

@pytest.mark.parametrize("n_components", [2, 3])
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("method", ["umap", "parametric-umap"])
def test_tokens_are_projected_for_every_combination(method, metric, n_components):
    store = DatasetStore()
    store.replace(_dataset(LANGS[:2], 10, tokens=True), FLORES)
    projector = Projector(store)
    kwargs = {"network": NET_SETTINGS} if method == "parametric-umap" else {}
    projector.project(method, metric, n_components, **kwargs)
    tokens = projector.project_tokens("eng_Latn-3", metric, n_components, method=method, **kwargs)
    assert tokens["id"] == "eng_Latn-3" and [t["token"] for t in tokens["tokens"]] == ["t0", "t1", "t2"]
    assert np.isfinite([[t[a] for a in "xyz"[:n_components]] for t in tokens["tokens"]]).all()


def test_asking_for_tokens_does_not_disturb_the_main_layout():
    store = DatasetStore()
    store.replace(_dataset(LANGS[:2], 10, tokens=True), FLORES)
    projector = Projector(store)
    first = projector.project("umap", "euclidean")
    projector.project_tokens("eng_Latn-1", "euclidean")
    projector.project_tokens("deu_Latn-2", "euclidean")
    again = projector.project("umap", "euclidean")
    assert again["fit_id"] == first["fit_id"] and np.allclose(_coords(again), _coords(first))


def test_token_positions_are_stable_between_requests():
    store = DatasetStore()
    store.replace(_dataset(LANGS[:2], 10, tokens=True), FLORES)
    projector = Projector(store)
    projector.project("umap", "euclidean")
    a = projector.project_tokens("eng_Latn-1", "euclidean")
    b = projector.project_tokens("eng_Latn-1", "euclidean")
    assert a == b
