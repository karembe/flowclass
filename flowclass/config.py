"""Central configuration: paths, NFStream timeouts, fan window, seed and resource limits."""

import os
from pathlib import Path

# Repository root: this file lives in <root>/flowclass/config.py
REPO_ROOT = Path(__file__).resolve().parent.parent

# Private dataset zip (never committed, never modified)
DATASET_ZIP = REPO_ROOT / "DATASET.zip"

# Cache for small results; can be moved with the FLOWCLASS_CACHE_DIR variable
CACHE_DIR = Path(os.environ.get("FLOWCLASS_CACHE_DIR", REPO_ROOT / ".hq" / "data"))

# NFStream flow timeouts, in seconds, as required by the assignment
IDLE_TIMEOUT = 60
ACTIVE_TIMEOUT = 120

# Measured results that are committed; only a build of the whole dataset may write here
RESULTS_DIR = REPO_ROOT / "results"
DATASET_AUDIT = RESULTS_DIR / "dataset_audit.json"

# Default sample used to try the build quickly: these traces, and this many megabytes of each
SAMPLE_TRACES = (1, 6)
SAMPLE_MB = 100

# Size T in seconds of the sliding window used for fan-in and fan-out features
FAN_WINDOW_SECONDS = 60

# Fixed seed so that every split and every model is reproducible
RANDOM_SEED = 42

# Attacker network used to recognise malicious sources
ATTACKER_NETWORK = "175.45.176.0/24"

# Resource limits for the whole project
DISK_BUDGET_BYTES = 25 * 1024**3
MEMORY_LIMIT_BYTES = 8 * 1024**3

# Number of NFStream worker processes; fixed because nDPI keeps some state per worker, so another
# number changes a few application names. Three workers need a machine with four cores.
NFSTREAM_WORKERS = 3

# Flows kept in memory before they are written to disk
FLOW_BATCH_ROWS = 20_000

# Increase this number whenever the columns, the manifest or their meaning change: old caches are rebuilt
FLOW_SCHEMA_VERSION = 4

# Same rule for the three tables written by flowclass/build.py
BUILD_SCHEMA_VERSION = 1
