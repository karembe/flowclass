"""Measure the peak memory of a whole process tree and the peak size of a folder."""

import multiprocessing
import os
import time
from pathlib import Path

import psutil

# Time between two measures. A peak shorter than this can be missed.
SAMPLING_SECONDS = 0.1


def tree_memory(root: psutil.Process, ignored_pid: int) -> int:
    """Add the resident memory of a process and all its descendants, except the observer itself.

    Pages shared by several processes are counted once per process, so the sum is never too low.
    """
    total = 0
    for process in [root, *root.children(recursive=True)]:
        if process.pid != ignored_pid:
            try:
                total += process.memory_info().rss
            except psutil.NoSuchProcess:
                # It ended between the listing and the measure
                continue
    return total


def folder_bytes(folder: Path) -> int:
    """Add the sizes of the files of a folder while other processes create and delete some."""
    total = 0
    for parent, _, names in os.walk(folder):
        for name in names:
            try:
                total += os.lstat(os.path.join(parent, name)).st_size
            except FileNotFoundError:
                continue
    return total


def _observe(watched_pid: int, folder: Path, memory, disk, stop) -> None:
    """Body of the observer process: keep the largest values until told to stop."""
    root = psutil.Process(watched_pid)
    # A changed parent means that the watched process died without saying goodbye
    while os.getppid() == watched_pid:
        stopping = stop.is_set()
        memory.value = max(memory.value, tree_memory(root, os.getpid()))
        disk.value = max(disk.value, folder_bytes(folder))
        if stopping:
            return
        stop.wait(SAMPLING_SECONDS)


class ResourceMonitor:
    """Context manager that watches this process, its descendants and one folder.

    The observer is a process, not a thread: NFStream forks this process, and forking is only safe
    without extra threads.
    """

    def __init__(self, folder: Path):
        self._folder = folder

    def __enter__(self) -> "ResourceMonitor":
        context = multiprocessing.get_context("fork")
        self._memory = context.Value("q", 0)
        self._disk = context.Value("q", 0)
        self._stop = context.Event()
        self._started = time.monotonic()
        self._observer = context.Process(
            target=_observe, args=(os.getpid(), self._folder, self._memory, self._disk, self._stop), daemon=True
        )
        self._observer.start()
        return self

    def __exit__(self, *_error) -> None:
        self._stop.set()
        self._observer.join(timeout=10)
        if self._observer.is_alive():
            self._observer.kill()
            self._observer.join()

    def peaks(self) -> dict:
        """Return the largest values seen so far. Refuse to answer if the observer has failed."""
        if not self._observer.is_alive() and self._observer.exitcode != 0:
            raise RuntimeError("the resource observer stopped: the peaks are unknown")
        return {
            "peak_memory_bytes": self._memory.value,
            "peak_disk_bytes": self._disk.value,
            "seconds": round(time.monotonic() - self._started, 1),
        }
