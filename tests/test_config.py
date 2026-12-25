"""Check the configuration values the assignment requires."""

from flowclass import config


def test_assignment_parameters():
    """Timeouts, window, network and limits match the assignment and the plan."""
    assert config.IDLE_TIMEOUT == 60
    assert config.ACTIVE_TIMEOUT == 120
    assert config.FAN_WINDOW_SECONDS == 60
    assert config.ATTACKER_NETWORK == "175.45.176.0/24"
    assert config.DISK_BUDGET_BYTES == 25 * 1024**3
    assert config.MEMORY_LIMIT_BYTES == 8 * 1024**3


def test_cache_defaults_to_hq_data(monkeypatch):
    """Without the environment variable the cache folder is .hq/data in the repository."""
    monkeypatch.delenv("FLOWCLASS_CACHE_DIR", raising=False)
    import importlib

    reloaded = importlib.reload(config)
    assert reloaded.CACHE_DIR == reloaded.REPO_ROOT / ".hq" / "data"
    importlib.reload(config)


def test_cache_dir_can_be_overridden(monkeypatch, tmp_path):
    """The FLOWCLASS_CACHE_DIR variable moves the cache folder."""
    monkeypatch.setenv("FLOWCLASS_CACHE_DIR", str(tmp_path))
    import importlib

    reloaded = importlib.reload(config)
    assert reloaded.CACHE_DIR == tmp_path
    monkeypatch.delenv("FLOWCLASS_CACHE_DIR")
    importlib.reload(config)
