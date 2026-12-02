# Paralign

A D3/canvas viewer for exploring high-dimensional embeddings in 2D or 3D
(Parametric UMAP, UMAP or t-SNE). Built around FLORES-200 parallel sentence
embeddings, but accepts any embeddings file. A single FastAPI process computes
the projections and serves the plain-JS frontend.

## Run

```bash
make run     # creates .venv, installs requirements, starts the app
make test    # backend and browser tests
```

Opens http://localhost:8500 (`make run PORT=9000`, `make run OPEN=0`). Requires Python 3.9+.

For FLORES-200 loading, log in to Hugging Face once
(`.venv/bin/python -c "from huggingface_hub import login; login()"` or set
`HF_TOKEN`) and accept the terms at https://huggingface.co/datasets/facebook/flores.
Skip this if you only upload your own embeddings.

## Data

The app starts empty. Either:

- **Upload** a JSON, JSONL or CSV/TSV file (click "?" for the format). Try
  `examples/sample_embeddings.json` (toy data, no Hugging Face access needed).
- **Embed FLORES-200**: choose languages, sentences per language, model and
  pooling (`mean` | `max` | `cls`). Embeddings are cached under `data/`, so
  only what is new is embedded.

**Edit loaded** adds or removes languages or sentences. New points are placed
into the existing layout, so nothing moves and your selection stays. Their
positions are approximate; **Refit** fits everything again. **Load new**
replaces the dataset.

## Features

- **Methods**: Parametric UMAP (default; a PyTorch network, so new points are
  placed by a forward pass, with optional **Fine-tune on new points**), UMAP
  and t-SNE (no out-of-sample step: it always refits). Cosine, euclidean or
  manhattan metric. The *neighbour retention* line shows how many of each
  point's 10 nearest neighbours the plot keeps.
- **Selection**: pin points via the table or plot, right-drag (or Ctrl+drag)
  for an area, *Select all* after a search, *Show selected* to isolate them.
  *Select translations* pins every point sharing a `pairId`; *Tokens* overlays
  a sentence's token embeddings (not with t-SNE).
- **Statistics panel**: cosine statistics of the selection in the full
  embedding space, centred on the dataset mean: within vs. across languages,
  translation similarity and retrieval accuracy (needs `pairId`).
- **Views**: colour by language, language family or chosen languages;
  hover labels; fisheye lens; 3D with rotate, pan and zoom; collapsible and
  resizable panels; data-table search (`id=`, `lang=`, `text=`, `pairid=`).

Language families come from `resources/language_families.json`
([Glottolog](https://github.com/glottolog/glottolog-cldf), CC BY 4.0;
rebuild with `python3 backend/build_language_families.py`). For your own
codes, add a `lang_families` map or a per-point `family` to the upload.

## Development

`make test` runs the backend tests and the browser tests in `tests/e2e/`
(run `.venv/bin/playwright install chromium` once, or they are skipped).
Frontend files are served as-is; restart `make run` after editing
`server.py` or `backend/`. Use `?backend=http://host:port` to point the page
at another backend.

## Troubleshooting

- **"Can't reach the backend"**: start `make run`.
- **Address already in use**: `lsof -ti:8500 -sTCP:LISTEN`, then `kill <pid>`, or use another `PORT`.
- **"Could not load FLORES-200"**: do the Hugging Face login above, or upload a file.
