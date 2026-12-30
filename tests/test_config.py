"""Tests of the settings."""

from flowclass import config


def test_assignment_parameters():
    assert config.IDLE_TIMEOUT == 60
    assert config.ACTIVE_TIMEOUT == 120
    assert config.FAN_WINDOW_SECONDS == 60
    assert config.ATTACKER_NETWORK == "175.45.176.0/24"
    assert config.DISK_BUDGET_BYTES == 25 * 1024**3
    assert config.MEMORY_LIMIT_BYTES == 8 * 1024**3


def test_cache_defaults_to_hq_data(monkeypatch):
    monkeypatch.delenv("FLOWCLASS_CACHE_DIR", raising=False)
    import importlib

    reloaded = importlib.reload(config)
    assert reloaded.CACHE_DIR == reloaded.REPO_ROOT / ".hq" / "data"
    importlib.reload(config)


def test_cache_dir_can_be_overridden(monkeypatch, tmp_path):
    monkeypatch.setenv("FLOWCLASS_CACHE_DIR", str(tmp_path))
    import importlib

    reloaded = importlib.reload(config)
    assert reloaded.CACHE_DIR == tmp_path
    monkeypatch.delenv("FLOWCLASS_CACHE_DIR")
    importlib.reload(config)
