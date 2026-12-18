"""Progress reporting for long runs, written to a file.

Notebooks executed by nbconvert buffer cell output until the render finishes, so
printing progress shows nothing while it matters. Writing to a file sidesteps
that: follow it with ``just progress <name>``.
"""

from __future__ import annotations

import time
from pathlib import Path

from cell_mining.config import settings


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.0f}m{seconds % 60:02.0f}s"
    return f"{seconds / 3600:.0f}h{seconds % 3600 / 60:02.0f}m"


class FileProgress:
    """Callable progress reporter: ``progress(done, total)``.

    Rate-limited, so passing it to a tight loop is fine. Also prints, which
    lands in the notebook for the record.
    """

    def __init__(self, name: str, *, min_interval: float = 5.0) -> None:
        settings.progress_dir.mkdir(parents=True, exist_ok=True)
        self.path = settings.progress_dir / f"{name}.log"
        self.min_interval = min_interval
        self.start = time.monotonic()
        self.last = 0.0
        self._write(f"started {time.strftime('%H:%M:%S')}", mode="w")

    def _write(self, line: str, mode: str = "a") -> None:
        with self.path.open(mode) as fh:
            fh.write(line + "\n")

    def __call__(self, done: int, total: int) -> None:
        now = time.monotonic()
        final = done >= total
        if not final and now - self.last < self.min_interval:
            return
        self.last = now

        elapsed = now - self.start
        share = done / total if total else 1.0
        eta = f" eta {_duration(elapsed / share - elapsed)}" if 0 < share < 1 else ""
        line = f"{time.strftime('%H:%M:%S')}  {share:5.1%}  {done:,}/{total:,}  elapsed {_duration(elapsed)}{eta}"
        self._write(line)
        print(line, flush=True)
        if final:
            self._write(f"done in {_duration(elapsed)}")


def logger(name: str, **kwargs: float) -> FileProgress:
    """Shorthand for ``FileProgress(name)``."""
    return FileProgress(name, **kwargs)


def path_for(name: str) -> Path:
    return settings.progress_dir / f"{name}.log"
