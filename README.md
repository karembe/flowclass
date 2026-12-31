<div align="center">

# flowclass

### Finds cyber attacks in a network capture from the shape of its flows, without reading the packet contents

[![CI](https://github.com/karembe/flowclass/actions/workflows/ci.yml/badge.svg)](https://github.com/karembe/flowclass/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![NFStream](https://img.shields.io/badge/NFStream-6.6-2A78D6)
[![License](https://img.shields.io/badge/License-GPL--3.0--or--later-blue)](LICENSE)

</div>

flowclass turns a `pcap` file into flows, gives each flow an attack score with a trained Random Forest, and lists the
suspicious ones. The trained model is in the repository, so it works right after the install.

It is also a complete experiment: 91 million packets, 994,117 labelled flows, four classifiers compared, and a test
set that was used once. Every number below comes from the files in [`results`](results).

## Contents

- [Quick start](#quick-start)
- [Results](#results)
- [Can you trust these numbers?](#can-you-trust-these-numbers)
- [How it works](#how-it-works)
- [Data](#data)
- [Project layout](#project-layout)
- [Tests](#tests)
- [Limits](#limits)
- [Authors and license](#authors-and-license)

## Quick start

You need Linux, at least 2 CPU cores and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/karembe/flowclass.git
cd flowclass
uv sync --locked
uv run flowclass scan capture.pcap
```

Output on a 1 GB capture of the dataset (about 20 seconds on an Intel i7-11850H):

```text
$ uv run flowclass scan trace.pcap --limit 4 --threshold 0.9
 score       src_ip  src_port         dst_ip  dst_port  protocol application  packets  bytes
   1.0 175.45.176.2     34347 149.171.126.10        80         6        HTTP      260 288603
   1.0 175.45.176.1     21975 149.171.126.10        25         6        SMTP       54  23962
   1.0 175.45.176.2     65427 149.171.126.14        21         6 FTP_CONTROL       46   3620
   1.0 175.45.176.0     34133 149.171.126.19        25         6        SMTP       64  35745
... and 670 more, use --limit or --format csv
23019 flows, 674 alerts above 0.9
```

| Option | Effect |
|---|---|
| `--threshold 0.9` | fewer alerts, more of them correct (default: 0.5) |
| `--format csv` or `json` | output for another program, with the start time of each flow |
| `--all` | every flow with its score, not only the alerts |
| `--output alerts.csv` | write to a file |

It reads `pcap` and `pcapng` files captured on Ethernet, on Linux `any` interfaces, or as raw IP.

## Results

General models on the 20% test set, for the period where the attacks are annotated (33,324 flows, 1,587 attacks):

| Model | Precision | Recall | F1 | False positive rate | PR AUC |
|---|---:|---:|---:|---:|---:|
| **Random Forest** (the published model) | **0.878** | 0.893 | **0.886** | **0.6%** | **0.961** |
| Multinomial Naive Bayes | 0.634 | **0.989** | 0.773 | 2.9% | 0.669 |

Models trained on HTTP only, the application with the most attacks:

| Model | Precision | Recall | F1 | False positive rate | PR AUC |
|---|---:|---:|---:|---:|---:|
| **Random Forest** | **0.907** | 0.872 | **0.889** | **1.3%** | **0.969** |
| MLP | 0.858 | 0.846 | 0.852 | 2.1% | 0.946 |
| k-NN | 0.884 | 0.819 | 0.851 | 1.6% | 0.938 |
| Multinomial Naive Bayes | 0.692 | **0.988** | 0.814 | 6.6% | 0.768 |

![ROC curves on the test set](results/figures/roc_curves.png)

What we learned:

- **One general model is enough.** On HTTP, FTP, SMTP and IMAP, its F1 is within 0.006 of a model trained on that
  application alone.
- **Fan-in and fan-out matter most.** Without them, F1 falls from 0.880 to 0.860 for Random Forest and from 0.764 to
  0.689 for Naive Bayes (cross validation).
- **Accuracy is useless here.** Only 0.8% of the flows are attacks, so a program that never raises an alert is right
  99.2% of the time.

Cross validation, ablation, SSH, DNS and the other applications are in [`results`](results) and in the
[report](report/report.tex).

## Can you trust these numbers?

They are honest for this dataset. They do not predict what happens on your network.

- **No leakage by design.** Flows of the same connection stay in the same part of the split. Fan features only count
  training flows as history. The code refuses to give a test flow during cross validation.
- **Every packet is accounted for.** The build stops if a packet is neither in a flow nor in a known category.
- **The model partly recognises the laboratory.** All of its 196 false alarms on the test set come from the attacker
  network, and none from the 30,185 flows of normal machines. Some may be real attacks missing from the labels. Inside
  the attacker network alone its ROC AUC is still 0.961, so it learned more than an address range.

## How it works

```mermaid
flowchart LR
    pcap([pcap / pcapng]) --> flows["Flows<br/>NFStream"]
    flows --> features["61 features<br/>volume, sizes, timing,<br/>TCP flags, fan-in / fan-out"]
    features --> model["Random Forest<br/>200 trees"]
    model --> alerts([Scored alerts])

    truth([Ground truth]) --> labels[Labels]
    flows --> labels
    labels --> split["80/20 split<br/>and five folds"]
    split --> compare["Compare four models"]
    compare -->|best settings| model
```

A flow groups the packets exchanged by two machines on the same ports. flowclass describes it with 57 values from
NFStream and four fan features: how many addresses each machine contacted, and was contacted by, during the last 60
seconds. Addresses, ports, dates and application names are shown in the output but never given to the model.

The published model learned from Linux cooked captures. Other captures are rewritten in that format before the
extraction, so packet sizes keep the same meaning. On a 1 GB capture of 23,019 flows converted to Ethernet and back,
all the NFStream features are identical.

## Data

The captures match the public [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) dataset, made in a
laboratory with a traffic generator. We used 51 distinct captures and a list of 7,931 attack records (`TRAIN.gt`)
provided by our course. This archive (`DATASET.zip`, 11.3 GB) is not redistributed here.

You do not need it to scan captures or to run the tests. You need it to rebuild the results: see the
[pipeline reference](docs/PIPELINE.md).

## Project layout

```text
flowclass/          the Python package
  detect.py         the scan and train commands
  convert.py        rewrites other captures in the training format
  packets.py        independent packet counter that checks NFStream
  extract.py        pcap to flows
  label.py          flows matched with the ground truth
  splits.py fan.py  leak-free split and fan features
  build.py          all the data steps in one command
  models.py         the four classifiers and their settings
  experiments.py    cross validation, ablation, final test
  figures.py        curves and error study
  report.py         builds the PDF report
models/             the trained Random Forest and its card
results/            measured results and figures
report/             LaTeX source of the report
docs/PIPELINE.md    how to rebuild everything
tests/              automatic tests
```

## Tests

```bash
uv run --locked pytest -q
```

They run on small captures generated with known content. With fewer than 4 CPU cores, set
`FLOWCLASS_NFSTREAM_WORKERS=1` first.

## Limits

- **This is a research project, not a production IDS.** It was never tested on another dataset or on a real network.
- Training and test flows come from the same days and the same attack campaign. New attacks would be harder.
- `TRAIN.gt` only lists attacks. The other flows are "not listed", not proven normal.
- SSH, DNS and ICMP have too few attacks to conclude anything about them.
- It reads finished capture files, not live traffic.
- The model is a `joblib` file, a format that can run code when loaded. flowclass checks its SHA-256 against the card
  next to it, which detects a damaged file, not a malicious pair. Only use `--model` with files you trust.

## Authors and license

Abdelkrim Bellagnech and Achraf Achemlal, ENSIBS, December 2026. Supervised flow classification project of the IA&DI
course by P-F. Marteau.

Copyright (C) 2026 Abdelkrim Bellagnech and Achraf Achemlal. Released under the
[GNU General Public License v3.0 or later](LICENSE): you can use, study, change and share it, and any version you
distribute must stay under the same license with its source code.

The license covers our code and model. The dataset keeps the terms of its authors. If you use it, cite N. Moustafa and
J. Slay, *UNSW-NB15: a comprehensive data set for network intrusion detection systems*, MilCIS 2015,
[doi:10.1109/MilCIS.2015.7348942](https://doi.org/10.1109/MilCIS.2015.7348942).
