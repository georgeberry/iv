"""Single-writer coordination for remote state trees.

Heartbeat expiry is diagnostic, never permission to steal a lock: the current
multi-object publisher cannot fence a paused writer's in-flight uploads.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import socket
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext

from .errors import ConfigError, StateError


class LockBusy(StateError):
    """A different invocation owns the state tree; CLI exit status 75."""


def _blob(root):
    if not str(root).startswith('gs://'):
        raise ConfigError('Remote write coordination currently requires a gs:// state tree.')
    key = hashlib.sha256(str(root).rstrip('/').encode()).hexdigest()
    return root.client.client.bucket(root.bucket).blob(f'.iv-locks/{key}.json')


def lock_status(root):
    from google.api_core.exceptions import NotFound
    blob = _blob(root)
    try:
        # download returns one coherent version of the JSON; status is read-only.
        return json.loads(blob.download_as_bytes(timeout=10, retry=None))
    except NotFound:
        return None


def unlock(root, owner):
    """Operator must first stop the old process, including outstanding uploads."""
    from google.api_core.exceptions import NotFound
    blob = _blob(root)
    try:
        blob.reload(timeout=10, retry=None)
        generation = int(blob.generation)
        record = json.loads(blob.download_as_bytes(if_generation_match=generation,
                                                   timeout=10, retry=None))
        if record['owner'] != owner:
            raise StateError('Lock owner changed; refusing to unlock another writer.')
        blob.delete(if_generation_match=generation, timeout=10, retry=None)
    except NotFound:
        raise StateError('No writer lock exists.') from None


class WriterLock:
    def __init__(self, root, report=None, *, heartbeat_seconds=30, runtime_scope=nullcontext):
        self.root, self.report = root, report
        self.runtime_scope = runtime_scope
        self.owner = str(uuid.uuid4())
        self.blob = _blob(root)
        self.generation = None
        self.failed = None
        self.mutex = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        self.interval = heartbeat_seconds
        self.record = dict(owner=self.owner, root=str(root).rstrip('/'),
                           host=socket.gethostname(), pid=os.getpid(),
                           execution=os.environ.get('CLOUD_RUN_EXECUTION'),
                           acquired_at=time.time(), heartbeat_at=time.time())

    def acquire(self, wait_seconds=0):
        from google.api_core.exceptions import PreconditionFailed
        deadline = time.monotonic() + wait_seconds
        while True:
            try:
                self.blob.upload_from_string(json.dumps(self.record), content_type='application/json',
                                             if_generation_match=0, timeout=10, retry=None)
                self.generation = int(self.blob.generation)
                break
            except PreconditionFailed:
                if time.monotonic() >= deadline:
                    raise LockBusy(f'State tree busy: {self.root}. Another writer holds the lock. '
                                   'Use `iv lock-status`; retry after it finishes. '
                                   'An old heartbeat is not permission to steal the lock.') from None
                if self.report:
                    self.report(f'writer lock · waiting for {self.root}')
                time.sleep(min(5, max(0, deadline - time.monotonic())))
        if self.report:
            self.report(f'writer lock · acquired {self.owner} for {self.root}')
        self.thread = threading.Thread(target=self._heartbeat, name='iv-writer-heartbeat', daemon=True)
        self.thread.start()

    def _heartbeat(self):
        while not self.stop.wait(self.interval):
            try:
                with self.runtime_scope(), self.mutex:
                    self.record['heartbeat_at'] = time.time()
                    self.blob.upload_from_string(json.dumps(self.record), content_type='application/json',
                                                 if_generation_match=self.generation, timeout=10, retry=None)
                    self.generation = int(self.blob.generation)
            except Exception as exc:
                self.failed = exc
                self.stop.set()

    def raise_if_failed(self):
        if self.failed:
            raise StateError(f'Writer lock heartbeat failed; refusing publication: {self.failed}')

    def check(self):
        self.raise_if_failed()
        with self.runtime_scope(), self.mutex:
            try:
                self.blob.reload(if_generation_match=self.generation, timeout=10, retry=None)
            except Exception as exc:
                raise StateError(f'Writer lock ownership cannot be verified; refusing publication: {exc}') from exc

    def release(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
        # Do not erase the diagnostic lock after an ambiguous heartbeat failure.
        if self.failed:
            return
        try:
            self.blob.delete(if_generation_match=self.generation, timeout=10, retry=None)
        except Exception as exc:
            raise StateError(f'Could not release writer lock {self.owner}; inspect `iv lock-status`: {exc}') from exc


@contextmanager
def writer_lock(root, report=None, *, runtime_scope=nullcontext):
    from .paths import is_remote
    if not is_remote(root):
        yield None
        return
    try:
        wait_seconds = float(os.environ.get('IV_LOCK_WAIT_SECONDS', '0'))
    except ValueError as exc:
        raise ConfigError('IV_LOCK_WAIT_SECONDS must be a finite nonnegative number.') from exc
    if not math.isfinite(wait_seconds) or wait_seconds < 0:
        raise ConfigError('IV_LOCK_WAIT_SECONDS must be a finite nonnegative number.')
    lock = WriterLock(root, report, runtime_scope=runtime_scope)
    lock.acquire(wait_seconds)
    try:
        yield lock
    finally:
        lock.release()
