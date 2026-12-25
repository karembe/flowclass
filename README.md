# flowclass

Supervised classification of network flows (NFStream + scikit-learn) to detect cyber attacks.

## Install

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
UV_CACHE_DIR=.uv-cache uv sync --locked
```

## Test

```bash
UV_CACHE_DIR=.uv-cache uv run --locked pytest -q
```

Set `FLOWCLASS_REQUIRE_DATA=1` to also require `DATASET.zip` to be present.

## Configuration

Paths and parameters are in `flowclass/config.py`.
The cache folder defaults to `.hq/data` and can be changed with `FLOWCLASS_CACHE_DIR`.
