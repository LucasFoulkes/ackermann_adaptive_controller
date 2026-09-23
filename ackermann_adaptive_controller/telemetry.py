"""Bounded background disk I/O; telemetry failures never escape control callbacks."""
import copy
import os
from pathlib import Path
import queue
import tempfile
import threading
import yaml


class BackgroundIO:
    def __init__(self, capacity=128):
        self.queue = queue.Queue(maxsize=capacity)
        self.error = ''
        self.dropped = 0
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, name='robot-telemetry', daemon=True)
        self.thread.start()

    def submit(self, function, *args):
        if self.stopping.is_set():
            self.dropped += 1
            return False
        try:
            self.queue.put_nowait((function, copy.deepcopy(args)))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _run(self):
        while not self.stopping.is_set() or not self.queue.empty():
            try:
                function, args = self.queue.get(timeout=.1)
            except queue.Empty:
                continue
            try:
                function(*args)
            except Exception as exc:
                self.error = f'{type(exc).__name__}: {exc}'
            finally:
                self.queue.task_done()

    def close(self, timeout=2.0):
        self.stopping.set()
        self.thread.join(timeout=timeout)


def save_model(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as file:
            yaml.safe_dump(state, file)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class ModelStore:
    """Persist meaningful model changes, coalescing pending snapshots.

    Learning calls consider() on accepted updates. The existing background
    worker writes the newest snapshot; failed writes remain eligible for retry.
    There is no periodic rewrite of unchanged state.
    """
    def __init__(self, io, path):
        self.io, self.path = io, path
        self.saved = None
        self.pending = None
        self.queued = False
        self.lock = threading.Lock()

    @staticmethod
    def meaningful(state):
        # Evidence counts and candidate fits advance each sample. Persist them
        # with a changed accepted model, without making them disk-write triggers.
        ignored = {'n_lat', 'n_lon', 'spans', 'lon_candidate', 'sigma_v', 'tick'}
        return {k: v for k, v in state.items() if k not in ignored}

    @classmethod
    def equal(cls, a, b):
        if type(a) is not type(b):
            return False
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(cls.equal(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(cls.equal(x, y) for x, y in zip(a, b))
        if isinstance(a, float):
            import math
            return math.isclose(a, b, rel_tol=0.01, abs_tol=0.0001)
        return a == b

    def consider(self, state, force=False):
        snapshot = copy.deepcopy(state)
        with self.lock:
            # A new snapshot can also cancel a queued change that reverted.
            self.pending = snapshot
            if self.queued:
                return
            if not force and self.saved is not None and self.equal(
                    self.meaningful(snapshot), self.meaningful(self.saved)):
                self.pending = None
                return
            self.queued = True
            if not self.io.submit(self._write):
                self.queued = False

    def _write(self):
        # Coalesce a short burst of learning updates off the control thread.
        # This is triggered by changes, not a periodic save timer.
        threading.Event().wait(0.1)
        with self.lock:
            snapshot = self.pending
            self.pending = None
        try:
            if snapshot is not None and (self.saved is None or not self.equal(
                    self.meaningful(snapshot), self.meaningful(self.saved))):
                save_model(self.path, snapshot)
                with self.lock:
                    self.saved = snapshot
        finally:
            with self.lock:
                self.queued = False
                again = self.pending
            if again is not None:
                self.consider(again)


class TrackingLog:
    """Five-column motion log; old schemas rotate instead of being mixed."""
    HEADER = 'stamp,desired_linear,actual_linear,desired_angular,actual_angular\n'

    def __init__(self, path):
        import uuid
        self.file = None
        if not path:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            with path.open(errors='replace') as old:
                if old.readline() != self.HEADER:
                    path.rename(path.with_name(path.name + '.' + uuid.uuid4().hex + '.csv'))
        new = not path.exists()
        self.file = path.open('a', buffering=1)
        if new:
            self.file.write(self.HEADER)
        # Session boundary without additional logged fields or model data.
        self.file.write('\n')

    def write(self, stamp, desired, actual):
        if self.file is None:
            return
        def number(value):
            return '' if value is None else f'{value:.6f}'
        self.file.write(','.join(number(v) for v in (
            stamp, desired[0], actual[0], desired[1], actual[1])) + '\n')

    def close(self):
        if self.file is not None:
            self.file.close()
