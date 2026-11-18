"""Thread-safe observation of an inference transaction, independent of its lock."""
from __future__ import annotations

from contextlib import contextmanager
import threading
import time
import uuid


class InferenceProgress:
    """Stage/iteration completion, never a prediction of remaining wall time."""

    def __init__(self):
        self._mutex = threading.Lock()
        self._started = None
        self._elapsed = 0.
        self._state = dict(operation_id=None, operation=None, status="idle",
                           stage="idle", fraction=0., current=None, total=None,
                           error=None)

    @contextmanager
    def operation(self, name, operation_id=None):
        if operation_id is not None and (
                not isinstance(operation_id, str) or not 1 <= len(operation_id) <= 128
                or not operation_id.isascii() or not operation_id.isprintable()):
            raise ValueError("progress_id must be 1-128 printable ASCII characters.")
        with self._mutex:
            if self._state["status"] == "running":
                raise RuntimeError("An inference transaction is already running.")
            self._started = time.perf_counter()
            self._elapsed = 0.
            self._state = dict(operation_id=operation_id or uuid.uuid4().hex,
                               operation=name, status="running", stage="validate",
                               fraction=0., current=None, total=None, error=None)
        try:
            yield self.report
        except Exception as exc:
            self._finish("failed", error=str(exc))
            raise
        else:
            self._finish("completed")

    def report(self, stage, fraction, *, current=None, total=None):
        with self._mutex:
            if self._state["status"] != "running":
                return
            self._state.update(
                stage=str(stage),
                fraction=max(self._state["fraction"], min(.99, max(0., float(fraction)))),
                current=None if current is None else int(current),
                total=None if total is None else int(total))

    def _finish(self, status, error=None):
        with self._mutex:
            self._elapsed = time.perf_counter() - self._started
            self._state.update(status=status, error=error, current=None, total=None)
            if status == "completed":
                self._state.update(stage="completed", fraction=1.)

    def snapshot(self):
        # The session's inference mutex is deliberately never acquired here.
        with self._mutex:
            elapsed = (time.perf_counter() - self._started
                       if self._state["status"] == "running" else self._elapsed)
            return dict(self._state, elapsed_seconds=elapsed,
                        basis="completed stages and BP iterations; not a time estimate")
