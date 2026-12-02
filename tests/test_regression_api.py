"""Whole-API flows: every upload format through every endpoint, the control
combinations over HTTP, bad input that must never take the server down, and
edit sessions whose points, layout and statistics have to stay consistent."""
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import server
from backend import projection
from tests.test_server_editing import CODES, _edit, _vector, builds  # noqa: F401 (builds is a fixture)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
NET = "hidden=8&steps=40&batch_size=64"


@pytest.fixture
def client():
    return TestClient(server.app)


def upload(client, name, fmt):
    res = client.post(f"/dataset/upload?format={fmt}", content=(EXAMPLES / name).read_text())
    assert res.status_code == 200, res.text
    return res.json()


FORMATS = [("sample_embeddings.json", "json"), ("sample_embeddings.jsonl", "jsonl"), ("sample_embeddings.csv", "csv")]


@pytest.mark.parametrize("name,fmt", FORMATS)
def test_every_upload_format_works_through_every_endpoint(client, name, fmt):
    summary = upload(client, name, fmt)
    assert summary["n_points"] == (9 if fmt == "json" else 6)
    points = client.get("/points").json()
    ids = [p["id"] for p in points["points"]]
    assert len(ids) == summary["n_points"] and len(set(ids)) == len(ids)
    for method in ("umap", "tsne", "parametric-umap"):
        for n_components in (2, 3):
            res = client.get(f"/project?method={method}&n_components={n_components}&metric=cosine&n_neighbors=4&perplexity=3&{NET}")
            assert res.status_code == 200, (method, res.text)
            assert [p["id"] for p in res.json()["points"]] == ids
    stats = client.post("/stats", json={"ids": ids}).json()
    assert stats["n_selected"] == len(ids) and stats["n_languages"] == len({p["lang"] for p in points["points"]})


def test_jsonl_and_csv_samples_describe_the_same_points(client):
    seen = []
    for name, fmt in FORMATS[1:]:
        upload(client, name, fmt)
        seen.append({p["id"]: (p["lang"], p["text"]) for p in client.get("/points").json()["points"]})
    assert seen[0] == seen[1]


@pytest.mark.parametrize("method", ["umap", "tsne", "parametric-umap"])
@pytest.mark.parametrize("metric", ["euclidean", "cosine", "manhattan"])
def test_the_projection_endpoint_for_every_method_and_metric(client, method, metric):
    upload(client, *FORMATS[0])
    res = client.get(f"/project?method={method}&metric={metric}&n_neighbors=3&perplexity=2&{NET}")
    assert res.status_code == 200
    body = res.json()
    assert body["method"] == method and np.isfinite([[p["x"], p["y"]] for p in body["points"]]).all()
    assert 0 <= body["knn_overlap"] <= 1


@pytest.mark.parametrize("query", [
    "method=pca", "metric=hamming", "n_components=1", "n_components=4", "n_neighbors=0", "n_neighbors=201", "min_dist=-0.1",
    "min_dist=1.1", "perplexity=0", "perplexity=501", "learning_rate=0", "steps=0", "steps=100001", "net_learning_rate=0",
    "net_learning_rate=2", "batch_size=15", "batch_size=16385", "hidden=a,b", "hidden=0", "hidden=1,2,3,4,5,6,7",
    "hidden=99999", "n_neighbors=abc", "refit=maybe", "fine_tune_steps=0", "keep_weight=-1",
])
def test_out_of_range_controls_are_refused_not_crashed(client, query):
    upload(client, *FORMATS[0])
    assert client.get(f"/project?method=parametric-umap&{query}").status_code in (400, 422)
    assert client.get("/dataset/info").json()["loaded"]  # the server and dataset are still fine


def test_degenerate_uploads_are_answered_not_crashed(client):
    identical = "id,lang,v0,v1\n" + "\n".join(f"p{i},{'ab'[i % 2]},1,2" for i in range(10))
    assert client.post("/dataset/upload?format=csv", content=identical).status_code == 200
    for method in ("umap", "tsne", "parametric-umap"):
        res = client.get(f"/project?method={method}&{NET}")
        assert res.status_code in (200, 400), (method, res.text)
    assert client.get("/dataset/info").status_code == 200

    two = "id,lang,v0,v1\na,en,1,2\nb,de,3,5\n"
    assert client.post("/dataset/upload?format=csv", content=two).status_code == 200
    for method in ("umap", "tsne", "parametric-umap"):
        assert client.get(f"/project?method={method}&{NET}").status_code in (200, 400)
    one = "id,lang,v0,v1\na,en,1,2\n"
    assert client.post("/dataset/upload?format=csv", content=one).status_code == 200
    for method in ("umap", "tsne", "parametric-umap"):
        assert client.get(f"/project?method={method}&{NET}").status_code == 400


@pytest.mark.parametrize("body,fmt", [
    ("", "json"), ("not json", "json"), ('{"points": []}', "json"), ('{"points": [{"id": "a"}]}', "json"),
    ("id,lang\na,en\n", "csv"), ("a,b\n1,2\n", "csv"), ('{"a":1}\n[1,2]\n', "jsonl"), ("x", "xml"),
    ('{"points": [{"id": "a", "lang": "en", "vector": [1, "x"]}]}', "json"),
    ('{"points": [{"id": "a", "lang": "en", "vector": [1, 2]}, {"id": "a", "lang": "en", "vector": [1, 2]}]}', "json"),
    ('{"points": [{"id": "a", "lang": "en", "vector": [1, 2]}, {"id": "b", "lang": "en", "vector": [1]}]}', "json"),
    ('{"points": [{"id": "a", "lang": "en", "vector": [1, NaN]}, {"id": "b", "lang": "en", "vector": [1, 2]}]}', "json"),
    ('{"points": [{"id": "a", "lang": "en", "vector": [1, 1e999]}, {"id": "b", "lang": "en", "vector": [1, 2]}]}', "json"),
])
def test_bad_uploads_are_refused_and_keep_the_loaded_dataset(client, body, fmt):
    upload(client, *FORMATS[0])
    res = client.post(f"/dataset/upload?format={fmt}", content=body)
    assert res.status_code == 400, res.text
    assert client.get("/dataset/info").json()["n_points"] == 9


def test_non_utf8_uploads_are_refused(client):
    upload(client, *FORMATS[0])
    assert client.post("/dataset/upload", content=b"\xff\xfe\x00bad").status_code == 400


def test_a_byte_order_mark_and_windows_line_endings_are_tolerated(client):
    text = "\ufeffid,lang,pairId,text,v0,v1\r\na,en,0,x,1,2\r\nb,de,0,y,3,4\r\nc,en,1,z,5,1\r\n"
    assert client.post("/dataset/upload?format=csv", content=text.encode("utf-8")).status_code == 200
    assert client.get("/dataset/info").json()["n_points"] == 3


def test_unicode_text_and_ids_survive_the_round_trip(client):
    points = [{"id": f"日本語-{i}", "lang": "ja", "pairId": i, "text": f"文 {i} 🙂 \"quoted\" <b>x</b>", "vector": [i, i % 3, 1.5]} for i in range(6)]
    assert client.post("/dataset/upload", content=json.dumps({"lang_codes": ["ja"], "points": points})).status_code == 200
    got = client.get("/points").json()["points"]
    assert [p["id"] for p in got] == [p["id"] for p in points] and [p["text"] for p in got] == [p["text"] for p in points]
    assert client.get("/project/tokens/日本語-0").status_code == 400  # no tokens, but a clean answer
    assert client.post("/stats", json={"ids": [p["id"] for p in points]}).status_code == 200


def test_ids_with_slashes_and_spaces_can_still_ask_for_tokens(client):
    points = [{"id": f"a b/{i}", "lang": "en", "text": "t", "vector": [i, 1.0, i % 2],
               "tokenVectors": [{"token": "x", "vector": [i, 2.0, 1]}, {"token": "y", "vector": [1, i, 2.0]}]} for i in range(8)]
    client.post("/dataset/upload", content=json.dumps({"lang_codes": ["en"], "points": points}))
    res = client.get("/project/tokens/a%20b%2F3")
    assert res.status_code == 200 and res.json()["id"] == "a b/3"


def test_points_and_projection_always_name_the_same_points(client):
    upload(client, *FORMATS[0])
    listed = [p["id"] for p in client.get("/points").json()["points"]]
    for method in ("umap", "tsne"):
        assert [p["id"] for p in client.get(f"/project?method={method}&perplexity=2").json()["points"]] == listed


# --- editing sessions --------------------------------------------------------

def _ids(client):
    return [p["id"] for p in client.get("/points").json()["points"]]


@pytest.fixture
def session(builds):  # noqa: F811
    client = TestClient(server.app)
    assert client.post("/dataset/flores", json={"lang_codes": CODES[:2], "n_sentences": 10}).status_code == 200
    builds.clear()
    return client


@pytest.mark.parametrize("method", ["umap", "parametric-umap"])
def test_an_edit_session_keeps_points_listed_projected_and_counted_consistently(session, method):
    query = f"method={method}&{NET}"
    first = session.get(f"/project?{query}").json()
    layout = {p["id"]: (p["x"], p["y"]) for p in first["points"]}

    steps = [(CODES[:3], 10), (CODES[:3], 14), (CODES[:2], 14), (CODES[:4], 12), (CODES[1:4], 12), (CODES[:3], 6)]
    for codes, n in steps:
        res = _edit(session, codes, n)
        assert res.status_code == 200, res.text
        ids = _ids(session)
        assert len(ids) == len(codes) * n and len(set(ids)) == len(ids)
        body = session.get(f"/project?{query}").json()
        assert sorted(p["id"] for p in body["points"]) == sorted(ids)
        assert body["n_overlaid"] == sum(1 for p in body["points"] if p.get("overlaid"))
        if body["fit_id"] == first["fit_id"]:
            for p in body["points"]:
                if p["id"] in layout:
                    assert np.allclose((p["x"], p["y"]), layout[p["id"]], atol=1e-4), p["id"]
        stats = session.post("/stats", json={"ids": ids}).json()
        assert stats["n_selected"] == len(ids) and stats["n_languages"] == len(codes)
        assert sorted(l["lang"] for l in stats["languages"]) == sorted(codes)
        assert all(l["count"] == n for l in stats["languages"])


def test_statistics_of_the_same_points_do_not_change_when_unrelated_languages_come_and_go(session):
    ids = [f"eng_Latn-{i}" for i in range(6)] + [f"deu_Latn-{i}" for i in range(6)]
    before = session.post("/stats", json={"ids": ids}).json()
    _edit(session, CODES[:2], 10)  # no change
    same = session.post("/stats", json={"ids": ids}).json()
    assert same == before
    _edit(session, CODES[:3], 10)  # the dataset mean moves, so the numbers may too, but stay valid
    moved = session.post("/stats", json={"ids": ids}).json()
    assert moved["n_selected"] == 12 and all(-1 <= moved["overall"][k] <= 1 for k in moved["overall"])
    _edit(session, CODES[:2], 10)
    assert session.post("/stats", json={"ids": ids}).json() == before  # back to the same dataset, the same numbers


def test_removed_points_are_gone_from_everywhere(session):
    _edit(session, CODES[:1], 10)
    assert all(i.startswith("eng_Latn") for i in _ids(session))
    assert session.post("/stats", json={"ids": ["deu_Latn-0"]}).status_code == 404
    assert session.get("/project/tokens/deu_Latn-0").status_code == 404


@pytest.mark.parametrize("n_components", [2, 3])
def test_tokens_follow_added_points_in_both_dimensions(session, n_components):
    session.get(f"/project?n_components={n_components}")
    _edit(session, CODES[:3], 10)
    session.get(f"/project?n_components={n_components}")
    res = session.get(f"/project/tokens/fra_Latn-4?n_components={n_components}")
    assert res.status_code == 200 and len(res.json()["tokens"]) == 3
    assert all(("z" in t) == (n_components == 3) for t in res.json()["tokens"])


def test_fine_tuning_over_http_folds_the_new_points_in(session):
    base = f"method=parametric-umap&{NET}"
    first = session.get(f"/project?{base}").json()
    _edit(session, CODES[:3], 10)
    mapped = session.get(f"/project?{base}").json()
    assert mapped["n_overlaid"] == 10 and mapped["fit_id"] == first["fit_id"]
    tuned = session.get(f"/project?{base}&fine_tune=true&fine_tune_steps=30&keep_weight=5").json()
    assert tuned["n_overlaid"] == 0 and tuned["fit_id"] != mapped["fit_id"] and tuned["training"]["kind"] == "fine-tuned"
    assert tuned["params"]["fine_tune_steps"] == 30 and tuned["params"]["keep_weight"] == 5
    again = session.get(f"/project?{base}").json()
    assert again["fit_id"] == tuned["fit_id"] and again["n_overlaid"] == 0


def test_fine_tuning_is_ignored_by_the_other_methods(session):
    for method in ("umap", "tsne"):
        assert session.get(f"/project?method={method}&fine_tune=true").status_code == 200


def test_refit_and_fine_tune_together_refit(session):
    base = f"method=parametric-umap&{NET}"
    first = session.get(f"/project?{base}").json()
    _edit(session, CODES[:3], 10)
    body = session.get(f"/project?{base}&refit=true&fine_tune=true").json()
    assert body["training"]["kind"] == "trained" and body["fit_id"] != first["fit_id"] and body["n_overlaid"] == 0


def test_loading_a_new_dataset_resets_every_cache(session):
    first = session.get("/project").json()
    session.post("/dataset/flores", json={"lang_codes": CODES[:2], "n_sentences": 10})
    second = session.get("/project").json()
    assert second["fit_id"] != first["fit_id"] and second["n_overlaid"] == 0


def test_a_changing_dataset_never_serves_the_previous_one(client):
    upload(client, *FORMATS[0])
    client.get("/project")
    points = [{"id": f"x{i}", "lang": "xx", "pairId": i, "text": "t", "vector": [i, 1, 2]} for i in range(8)]
    client.post("/dataset/upload", content=json.dumps({"lang_codes": ["xx"], "points": points}))
    body = client.get("/project").json()
    assert sorted(p["id"] for p in body["points"]) == sorted(p["id"] for p in points)
