"""All the settings of the project."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# The dataset, we never modify it
DATASET_ZIP = REPO_ROOT / "DATASET.zip"

# We save the intermediate results here
CACHE_DIR = Path(os.environ.get("FLOWCLASS_CACHE_DIR", REPO_ROOT / "data"))

# NFStream timeouts, in seconds
IDLE_TIMEOUT = 60
ACTIVE_TIMEOUT = 120

# Our measured results
RESULTS_DIR = REPO_ROOT / "results"
DATASET_AUDIT = RESULTS_DIR / "dataset_audit.json"

# The trained detector used by the scanner
MODEL_FILE = REPO_ROOT / "models" / "random_forest.joblib"

# Small sample to try the build quickly
SAMPLE_TRACES = (1, 6)
SAMPLE_MB = 100

# Time window for fan-in and fan-out, in seconds
FAN_WINDOW_SECONDS = 60

# We fix the seed to always get the same results
RANDOM_SEED = 42

# Network of the attackers
ATTACKER_NETWORK = "175.45.176.0/24"

# Limits so we don't fill the computer
DISK_BUDGET_BYTES = 25 * 1024**3
MEMORY_LIMIT_BYTES = 8 * 1024**3

# We use 3 workers for every published result, because another number can change some application names
NFSTREAM_WORKERS = int(os.environ.get("FLOWCLASS_NFSTREAM_WORKERS", "3"))

# We write the flows to disk in groups of this size
FLOW_BATCH_ROWS = 20_000

# We increase this when the format of the saved files changes
FLOW_SCHEMA_VERSION = 4

BUILD_SCHEMA_VERSION = 1
