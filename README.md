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

## Extract the flows

Place `DATASET.zip` at the root of the repository, then run:

```bash
UV_CACHE_DIR=.uv-cache uv run --locked python -m flowclass.extract
```

Captures are unpacked one at a time and deleted after use. Finished traces are reused on the next run.

- `--traces 1,6`: only these traces
- `--max-mb 100`: only the first 100 MB of each trace, kept in a separate `samples` folder
- `--force`: rebuild finished traces

A finished file is never deleted, only replaced by a complete new version. The `flows` folder can therefore hold
files that are no longer valid. Always get the files from `flowclass.extract.current_flow_files`, never by listing
the folder: it returns only the files that match the archive and the settings, and names the traces to extract again. A
SHA-256 checksum stored in each file is verified on every use, so a file with damaged rows is never returned.

## Configuration

Paths and parameters are in `flowclass/config.py`.
The cache folder defaults to `.hq/data` and can be changed with `FLOWCLASS_CACHE_DIR`.
