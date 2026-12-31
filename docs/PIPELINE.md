# Pipeline reference

How to rebuild every number of this project from the raw captures. To only scan a capture, the
[README](../README.md) is enough.

You need Linux, at least 4 CPU cores, `DATASET.zip` (11.3 GB, see [Data](../README.md#data)) at the root of the
repository, and about 1.3 GB of free disk.

## Extract the flows

Place `DATASET.zip` at the root of the repository, then run:

```bash
uv run --locked python -m flowclass.extract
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
uv run --locked python -m flowclass.label
```

It accepts the same `--traces` and `--max-mb` options and prints the counts. A flow is an attack (label 1) when a
`TRAIN.gt` row has the same 5-tuple, in either direction, and their time intervals overlap. A row that overlaps no flow
may use a 1 second tolerance. `TRAIN.gt` only lists attacks, so label 0 means "not listed": these flows are unverified
negatives.

For samples, use the same options for extraction and labelling.

```bash
uv run --locked python -m flowclass.extract --traces 1 --max-mb 100
uv run --locked python -m flowclass.label --traces 1 --max-mb 100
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
uv run --locked python -m flowclass.build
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
uv run --locked python -m flowclass.experiments cv
uv run --locked python -m flowclass.experiments ablation
uv run --locked python -m flowclass.experiments test
uv run --locked python -m flowclass.figures
```

- `cv` compares k-NN, Naive Bayes, Random Forest and the MLP on the five folds and chooses their settings
- `ablation` removes one group of features at a time
- `test` trains on the 80% and measures once on the 20% test set
- `figures` draws the curves and studies the errors

`--jobs 8` gives more processor cores to an `experiments` step. The results are written in `results`.

## Train the published detector

```bash
uv run --locked flowclass train --jobs 8
```

It trains the general Random Forest on the 80% of the annotated period, measures it on the 20% test set, and writes
`models/random_forest.joblib` with its card `models/random_forest.json`. A test checks that the measures of the card
are the ones in `results/test_results.json`.

## Build the report

```bash
uv run --locked python -m flowclass.report
```

It needs `pdflatex`. The tables are made from the files in `results`. The PDF is written in `build/report`.

## Tests on the real data

`FLOWCLASS_REQUIRE_DATA=1 uv run --locked pytest -q` also requires `DATASET.zip` and the built tables. Without it,
these tests are skipped when the files are absent.

## Configuration

Paths and parameters are in `flowclass/config.py`. The tables are saved in `data`, change it with
`FLOWCLASS_CACHE_DIR`.
