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

Set `FLOWCLASS_REQUIRE_DATA=1` to also require `DATASET.zip` and, once `results/dataset_audit.json` exists, the tables
made by `python -m flowclass.build`. Without it, the tests on real data are skipped when these files are absent.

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

## Label the flows

After the extraction, run:

```bash
UV_CACHE_DIR=.uv-cache uv run --locked python -m flowclass.label
```

It accepts the same `--traces` and `--max-mb` options and prints the counts. A flow is an attack (label 1) when a
`TRAIN.gt` row has the same 5-tuple, in either direction, and their time intervals overlap. A row that overlaps no flow
may use a 1 second tolerance. `TRAIN.gt` only lists attacks, so label 0 means "not listed": these flows are unverified
negatives.

For samples, use the same options for extraction and labelling.

```sh
UV_CACHE_DIR=.uv-cache uv run --locked python -m flowclass.extract --traces 1 --max-mb 100
UV_CACHE_DIR=.uv-cache uv run --locked python -m flowclass.label --traces 1 --max-mb 100
```

With `--traces` or `--max-mb`, the match rate counts only rows fully covered by packet timestamps,
including packets that produce no flow. A clipped row can still label a flow. On the 100 MB trace 1
sample, 63 of 63 covered rows matched (100%). One more row ends past the sample boundary. The result
was 64 exact flows, 0 tolerance-only flows and 0 ambiguous flows.

To inspect individual flows in Python, call `flowclass.label.run(archive_path, cache_root, [1], max_mb=100)`.
In the returned `flows` table, use `flow_id` to join back to the extracted data. Check `refused_neighbour`
for negatives excluded by the overlap rule and `unlabelled_attacker` for negatives with an endpoint in
the attacker network. The latter compares the flow start with the last attack end time.
The `unmatched_rows` table includes every unmatched row. Filter it by `inside_coverage` to inspect
only the misses that affected the rate.

## Build the dataset

One command extracts, labels, splits and computes the fan features of the 51 distinct traces:

```bash
UV_CACHE_DIR=.uv-cache uv run --locked python -m flowclass.build
```

It writes `flows.parquet`, `splits.parquet` and `fan_views.parquet` in the cache folder, and the measured audit in
`results/dataset_audit.json`. The next run reuses the extracted traces. The build stops if a packet is unexplained or
if a memory or disk limit is passed.

- `--sample`: only the first 100 MB of traces 1 and 6, for a quick try. `--sample 50 --traces 2,3` changes both.
  The tables and the audit of a sample stay in its own `samples` folder
- `--force`: extract the traces again

The three tables carry the same build id, computed from their inputs and their content. Load them with
`flowclass.build.open_build()`: it refuses damaged, outdated or mixed tables. In the audit, `full` is every flow and
`covered` is the flows that start before the last annotation of `TRAIN.gt`. Peak memory adds the resident memory of all
the processes, so memory shared between them is counted more than once.

## Run the experiments

After the build, run these steps in this order:

```bash
UV_CACHE_DIR=.uv-cache uv run --locked python -m flowclass.experiments cv
UV_CACHE_DIR=.uv-cache uv run --locked python -m flowclass.experiments ablation
UV_CACHE_DIR=.uv-cache uv run --locked python -m flowclass.experiments test
UV_CACHE_DIR=.uv-cache uv run --locked python -m flowclass.figures
```

- `cv` compares k-NN, Naive Bayes, Random Forest and the MLP on the five folds and chooses their settings
- `ablation` removes one group of features at a time
- `test` trains on the 80% and measures once on the 20% test set
- `figures` draws the curves and studies the errors

`--jobs 8` gives more processor cores to an `experiments` step. The results are written in `results`.

## Build the report and the zip

```bash
UV_CACHE_DIR=.uv-cache uv run --locked python -m flowclass.deliver
```

It needs `pdflatex`. The tables of the report are written from the files in `results`. The build stops if a section
is longer than the assignment allows. The zip is written in `dist`.

## Configuration

Paths and parameters are in `flowclass/config.py`.
The cache folder defaults to `.hq/data` and can be changed with `FLOWCLASS_CACHE_DIR`.
