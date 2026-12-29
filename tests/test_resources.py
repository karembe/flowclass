"""Check the measured peaks with a real child process and a file that no longer exists at the end."""

import multiprocessing
import time

import pytest

from flowclass import resources
from flowclass.resources import ResourceMonitor

MEGABYTE = 1_000_000


def _hold_memory(ready, leave):
    """Child process: fill 200 MB, then wait."""
    block = bytearray(b"x") * (200 * MEGABYTE)
    ready.set()
    leave.wait(10)
    del block


def test_peaks_include_child_processes_and_deleted_files(tmp_path):
    context = multiprocessing.get_context("fork")
    ready, leave = context.Event(), context.Event()
    with ResourceMonitor(tmp_path) as monitor:
        time.sleep(3 * resources.SAMPLING_SECONDS)
        before = monitor.peaks()["peak_memory_bytes"]
        child = context.Process(target=_hold_memory, args=(ready, leave))
        child.start()
        assert ready.wait(10)
        (tmp_path / "folder").mkdir()
        temporary = tmp_path / "folder" / "capture"
        temporary.write_bytes(bytes(3 * MEGABYTE))
        time.sleep(5 * resources.SAMPLING_SECONDS)
        temporary.unlink()
        leave.set()
        child.join()
    peaks = monitor.peaks()
    assert peaks["peak_memory_bytes"] >= before + 200 * MEGABYTE
    assert peaks["peak_disk_bytes"] == 3 * MEGABYTE
    assert not monitor._observer.is_alive()


def test_a_dead_observer_is_reported(tmp_path):
    with ResourceMonitor(tmp_path) as monitor:
        monitor._observer.kill()
        monitor._observer.join()
        with pytest.raises(RuntimeError, match="observer"):
            monitor.peaks()
