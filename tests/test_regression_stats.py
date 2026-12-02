"""The statistics panel against an independent brute-force computation, plus the
properties it must keep (order, duplicates, offsets and scale don't matter)."""
import copy
import itertools

import numpy as np
import pytest
from fastapi.testclient import TestClient

import server
from backend.dataset import validate_and_normalize

LANGS = ["en", "de", "fr", "ja"]


def make_dataset(n=8, dim=10, seed=0, langs=LANGS, drop=(), no_pair=()):
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(n, dim))
    offsets = {l: rng.normal(size=dim) * 2 for l in langs}
    points = []
    for l in langs:
        for i in range(n):
            if (l, i) in drop:
                continue
            p = {"id": f"{l}-{i}", "lang": l, "text": f"{l} {i}", "vector": (shared[i] + offsets[l] + rng.normal(size=dim) * 0.5 + 5).tolist()}
            if (l, i) not in no_pair:
                p["pairId"] = i
            points.append(p)
    return {"model": "m", "lang_codes": list(langs), "points": points}


def brute_force(dataset, ids):
    pts = {p["id"]: p for p in dataset["points"]}
    centre = np.mean([p["vector"] for p in dataset["points"]], axis=0)
    sel = [pts[i] for i in dict.fromkeys(ids)]

    def unit(p):
        v = np.array(p["vector"]) - centre
        return v / max(np.linalg.norm(v), 1e-12)

    def cos(a, b):
        return float(unit(a) @ unit(b))

    within = [cos(a, b) for a, b in itertools.combinations(sel, 2) if a["lang"] == b["lang"]]
    cross = [cos(a, b) for a, b in itertools.combinations(sel, 2) if a["lang"] != b["lang"]]
    langs = sorted({p["lang"] for p in sel})
    pairs = []
    for la, lb in itertools.combinations(langs, 2):
        A = [p for p in sel if p["lang"] == la]
        B = [p for p in sel if p["lang"] == lb]
        first_a, first_b = {}, {}
        for p in A:
            if p.get("pairId") is not None:
                first_a.setdefault(p["pairId"], p)
        for p in B:
            if p.get("pairId") is not None:
                first_b.setdefault(p["pairId"], p)
        common = sorted(set(first_a) & set(first_b), key=str)
        par = [cos(first_a[k], first_b[k]) for k in common]
        parallel_keys = {(first_a[k]["id"], first_b[k]["id"]) for k in common}
        other = [cos(a, b) for a in A for b in B if (a["id"], b["id"]) not in parallel_keys]
        retrieval = None
        if len(common) >= 2:
            S = np.array([[cos(first_a[i], first_b[j]) for j in common] for i in common])
            hits = 0
            for r in range(len(common)):
                row_best = max(S[r, c] for c in range(len(common)) if c != r)
                col_best = max(S[c, r] for c in range(len(common)) if c != r)
                hits += S[r, r] > row_best and S[r, r] > col_best
            retrieval = hits / len(common)
        pairs.append({"a": la, "b": lb, "n_parallel": len(common), "parallel_cosine": np.mean(par) if par else None,
                      "non_parallel_cosine": np.mean(other) if other else None, "retrieval_accuracy": retrieval})
    return {
        "n_selected": len(sel), "n_languages": len(langs),
        "within": np.mean(within) if within else None, "cross": np.mean(cross) if cross else None,
        "pairs": pairs,
    }


@pytest.fixture
def client():
    return TestClient(server.app)


def load(dataset):
    server.store.replace(validate_and_normalize(copy.deepcopy(dataset)))


def stats(client, ids):
    res = client.post("/stats", json={"ids": ids})
    assert res.status_code == 200, res.text
    return res.json()


def assert_matches(result, expected):
    assert result["n_selected"] == expected["n_selected"] and result["n_languages"] == expected["n_languages"]
    for got, want in ((result["overall"]["within_language"], expected["within"]), (result["overall"]["cross_language"], expected["cross"])):
        assert (got is None) == (want is None)
        if want is not None:
            assert got == pytest.approx(want, abs=1e-9)
    assert len(result["language_pairs"]) == len(expected["pairs"])
    for got, want in zip(result["language_pairs"], expected["pairs"]):
        assert (got["a"], got["b"], got["n_parallel"]) == (want["a"], want["b"], want["n_parallel"])
        for key in ("parallel_cosine", "non_parallel_cosine", "retrieval_accuracy"):
            assert (got[key] is None) == (want[key] is None), key
            if want[key] is not None:
                assert got[key] == pytest.approx(want[key], abs=1e-9), key
    for key, pair_key in (("parallel_cosine", "parallel_cosine"), ("non_parallel_cosine", "non_parallel_cosine"), ("retrieval_accuracy", "retrieval_accuracy")):
        values = [p[pair_key] for p in expected["pairs"] if p[pair_key] is not None]
        got = result["summary"][key]
        assert (got is None) == (not values)
        if values:
            assert got == pytest.approx(np.mean(values), abs=1e-9)


def subsets(dataset, seed):
    rng = np.random.default_rng(seed)
    ids = [p["id"] for p in dataset["points"]]
    yield "all", ids
    yield "one language", [i for i in ids if i.startswith("en-")]
    yield "one sentence in every language", [i for i in ids if i.endswith("-3")]
    yield "two languages", [i for i in ids if i.split("-")[0] in ("en", "ja")]
    for k in (2, 3, 7, 15):
        yield f"random {k}", list(rng.choice(ids, size=k, replace=False))


@pytest.mark.parametrize("seed", range(3))
def test_every_kind_of_selection_matches_the_brute_force_numbers(client, seed):
    dataset = make_dataset(seed=seed)
    load(dataset)
    for name, ids in subsets(dataset, seed):
        assert_matches(stats(client, ids), brute_force(dataset, ids)), name


def test_missing_pair_ids_and_unbalanced_languages_match(client):
    dataset = make_dataset(drop={("de", 2), ("de", 5), ("ja", 0), ("ja", 1), ("ja", 2)}, no_pair={("fr", 4), ("en", 7)})
    load(dataset)
    for name, ids in subsets(dataset, 5):
        assert_matches(stats(client, ids), brute_force(dataset, ids))


def test_duplicate_pair_ids_inside_a_language_match(client):
    dataset = make_dataset()
    for p in dataset["points"]:
        if p["lang"] == "en" and p["id"] in ("en-5", "en-6"):
            p["pairId"] = 1
    load(dataset)
    ids = [p["id"] for p in dataset["points"]]
    assert_matches(stats(client, ids), brute_force(dataset, ids))


def test_the_order_of_the_ids_and_repeats_do_not_matter(client):
    dataset = make_dataset()
    load(dataset)
    ids = [p["id"] for p in dataset["points"] if p["lang"] in ("en", "fr", "de")]
    base = stats(client, ids)
    shuffled = list(np.random.default_rng(1).permutation(ids))
    for variant in (ids[::-1], shuffled, ids + ids[:5]):
        other = stats(client, variant)
        assert other["languages"] == base["languages"] and other["n_selected"] == base["n_selected"]
        assert other["overall"] == pytest.approx(base["overall"], abs=1e-9)
        assert other["summary"] == pytest.approx(base["summary"], abs=1e-9)
        assert [p["retrieval_accuracy"] for p in other["language_pairs"]] == [p["retrieval_accuracy"] for p in base["language_pairs"]]


def test_a_shared_offset_and_the_scale_of_the_vectors_do_not_change_the_numbers(client):
    dataset = make_dataset()
    load(dataset)
    ids = [p["id"] for p in dataset["points"]]
    base = stats(client, ids)
    moved = copy.deepcopy(dataset)
    for p in moved["points"]:
        p["vector"] = (np.array(p["vector"]) * 37.0 + 1000.0).tolist()
    load(moved)
    other = stats(client, ids)
    assert other["overall"] == pytest.approx(base["overall"], abs=1e-9)
    assert other["summary"] == pytest.approx(base["summary"], abs=1e-9)


def test_numbers_are_in_range_and_counts_add_up(client):
    dataset = make_dataset(n=6)
    load(dataset)
    ids = [p["id"] for p in dataset["points"]]
    result = stats(client, ids)
    assert result["n_selected"] == len(ids) == sum(l["count"] for l in result["languages"])
    assert [l["lang"] for l in result["languages"]] == sorted(LANGS)
    for value in (*result["overall"].values(), *result["summary"].values()):
        assert value is None or -1 - 1e-9 <= value <= 1 + 1e-9
    assert len(result["language_pairs"]) == 6
    for pair in result["language_pairs"]:
        assert pair["n_parallel"] == 6 and 0 <= pair["retrieval_accuracy"] <= 1


def test_translations_are_closer_than_other_pairs_when_the_data_says_so(client):
    dataset = make_dataset(n=10)
    load(dataset)
    result = stats(client, [p["id"] for p in dataset["points"]])
    assert result["summary"]["parallel_cosine"] > result["summary"]["non_parallel_cosine"]
    assert result["summary"]["retrieval_accuracy"] > 1 / 10  # chance level


def test_one_point_and_one_language_have_no_pair_numbers(client):
    dataset = make_dataset()
    load(dataset)
    single = stats(client, ["en-0"])
    assert single["overall"] == {"within_language": None, "cross_language": None} and single["language_pairs"] == []
    mono = stats(client, ["en-0", "en-1", "en-2"])
    assert mono["overall"]["cross_language"] is None and mono["overall"]["within_language"] is not None
    assert mono["summary"] == {"parallel_cosine": None, "non_parallel_cosine": None, "retrieval_accuracy": None}


def test_a_single_translation_pair_has_cosines_but_no_retrieval_accuracy(client):
    dataset = make_dataset()
    load(dataset)
    result = stats(client, ["en-3", "de-3"])
    pair = result["language_pairs"][0]
    assert pair["n_parallel"] == 1 and pair["parallel_cosine"] is not None
    assert pair["non_parallel_cosine"] is None and pair["retrieval_accuracy"] is None


def test_the_dataset_mean_not_the_selection_mean_is_the_centre(client):
    dataset = make_dataset()
    load(dataset)
    ids = ["en-0", "en-1", "de-0", "de-1"]
    assert_matches(stats(client, ids), brute_force(dataset, ids))


def test_a_point_sitting_on_the_dataset_mean_gives_zero_not_nan(client):
    dataset = make_dataset()
    centre = np.mean([p["vector"] for p in dataset["points"]], axis=0)
    dataset["points"].append({"id": "mean", "lang": "en", "pairId": 99, "text": "m", "vector": centre.tolist()})
    # the extra point moves the mean; make it exact for the new dataset
    for _ in range(50):
        centre = np.mean([p["vector"] for p in dataset["points"]], axis=0)
        dataset["points"][-1]["vector"] = centre.tolist()
    load(dataset)
    result = stats(client, ["mean", "en-0", "de-0"])
    for value in result["overall"].values():
        assert value is None or np.isfinite(value)


def test_identical_vectors_give_finite_numbers(client):
    dataset = {"model": "m", "lang_codes": ["a", "b"], "points": [
        {"id": f"{l}{i}", "lang": l, "pairId": i, "text": "t", "vector": [1.0, 2.0, 3.0]} for l in "ab" for i in range(4)]}
    load(dataset)
    result = stats(client, [p["id"] for p in dataset["points"]])
    for value in (*result["overall"].values(), *result["summary"].values()):
        assert value is None or np.isfinite(value)


def test_numeric_and_string_ids_both_select(client):
    dataset = make_dataset(n=3, langs=["en", "de"])
    load(dataset)
    first = stats(client, ["en-0", "de-0"])
    assert first["n_selected"] == 2
    server.store.replace(validate_and_normalize({"model": "m", "lang_codes": ["a"], "points": [
        {"id": 1, "lang": "a", "text": "x", "vector": [1, 2]}, {"id": 2, "lang": "a", "text": "y", "vector": [2, 1]}, {"id": 3, "lang": "a", "text": "z", "vector": [0, 5]}]}))
    assert stats(client, [1, 2])["n_selected"] == 2
    assert stats(client, ["1", "2"])["n_selected"] == 2


def test_the_selection_can_be_the_whole_of_a_large_dataset(client):
    dataset = make_dataset(n=120, dim=32)
    load(dataset)
    ids = [p["id"] for p in dataset["points"]]
    assert_matches(stats(client, ids), brute_force(dataset, ids))


def test_bad_requests_are_refused_with_the_right_status(client):
    load(make_dataset(n=3))
    assert client.post("/stats", json={"ids": []}).status_code == 400
    assert client.post("/stats", json={"ids": ["nope"]}).status_code == 404
    assert client.post("/stats", json={"ids": ["en-0", "nope"]}).status_code == 404
    assert client.post("/stats", json={}).status_code == 422
    assert client.post("/stats", json={"ids": "en-0"}).status_code == 422


def test_stats_follow_the_dataset_after_it_is_replaced(client):
    first = make_dataset(n=4, seed=1)
    load(first)
    before = stats(client, [p["id"] for p in first["points"]])
    second = make_dataset(n=4, seed=2)
    load(second)
    after = stats(client, [p["id"] for p in second["points"]])
    assert before != after
    assert_matches(after, brute_force(second, [p["id"] for p in second["points"]]))
