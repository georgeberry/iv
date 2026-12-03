import json
import threading
from types import SimpleNamespace

import pytest
from google.api_core.exceptions import NotFound, PreconditionFailed
from iv import locking
from iv.errors import StateError


class Store:
    def __init__(self):
        self.mutex = threading.Lock()
        self.value = None
        self.generation = 0


class Blob:
    def __init__(self, store):
        self.store, self.generation = store, None

    def upload_from_string(self, value, *, if_generation_match, **kwargs):
        with self.store.mutex:
            current = self.store.generation if self.store.value is not None else 0
            if current != if_generation_match:
                raise PreconditionFailed('generation changed')
            self.store.generation += 1
            self.generation = self.store.generation
            self.store.value = value

    def reload(self, *, if_generation_match=None, **kwargs):
        with self.store.mutex:
            if self.store.value is None:
                raise NotFound('absent')
            if if_generation_match is not None and self.store.generation != if_generation_match:
                raise PreconditionFailed('generation changed')
            self.generation = self.store.generation

    def download_as_bytes(self, *, if_generation_match=None, **kwargs):
        self.reload(if_generation_match=if_generation_match)
        return self.store.value.encode()

    def delete(self, *, if_generation_match, **kwargs):
        with self.store.mutex:
            if self.store.value is None:
                raise NotFound('absent')
            if self.store.generation != if_generation_match:
                raise PreconditionFailed('generation changed')
            self.store.value = None


@pytest.fixture
def store(monkeypatch):
    value = Store()
    monkeypatch.setattr(locking, '_blob', lambda root: Blob(value))
    return value


def test_competing_writer_never_steals_even_an_old_heartbeat(store):
    first = locking.WriterLock('gs://bucket/nba')
    first.acquire()
    try:
        record = json.loads(store.value)
        record['heartbeat_at'] = 0
        store.value = json.dumps(record)
        second = locking.WriterLock('gs://bucket/nba')
        with pytest.raises(locking.LockBusy):
            second.acquire()
        first.check()
    finally:
        first.release()
    second.acquire()
    second.release()
    assert store.value is None


def test_heartbeat_renews_and_release_is_generation_safe(store):
    first = locking.WriterLock('gs://bucket/nba', heartbeat_seconds=0.01)
    first.acquire()
    import time
    deadline = time.monotonic() + 2
    while store.generation < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    first.check()
    first.release()
    assert store.generation >= 2 and store.value is None


def test_lost_owner_cannot_publish_or_remove_successor(store):
    first = locking.WriterLock('gs://bucket/nba')
    first.acquire()
    # Simulate an operator violating the stop-owner requirement.
    store.value = None
    second = locking.WriterLock('gs://bucket/nba')
    second.acquire()
    try:
        with pytest.raises(StateError, match='ownership'):
            first.check()
        with pytest.raises(StateError, match='release'):
            first.release()
        assert json.loads(store.value)['owner'] == second.owner
        second.check()
    finally:
        second.release()


def test_heartbeat_error_fails_closed_and_preserves_recovery_metadata(store):
    lock = locking.WriterLock('gs://bucket/nba')
    lock.acquire()
    lock.failed = OSError('network unavailable')
    with pytest.raises(StateError, match='heartbeat failed'):
        lock.check()
    lock.release()
    assert json.loads(store.value)['owner'] == lock.owner


def test_unlock_requires_exact_owner(store):
    lock = locking.WriterLock('gs://bucket/nba')
    lock.acquire()
    lock.stop.set()
    lock.thread.join()
    with pytest.raises(StateError, match='owner changed'):
        locking.unlock('gs://bucket/nba', 'wrong')
    locking.unlock('gs://bucket/nba', lock.owner)
    assert store.value is None


def test_tree_names_have_distinct_lock_keys():
    paths = []
    bucket = SimpleNamespace(blob=lambda name: paths.append(name))
    class Root:
        client = SimpleNamespace(client=SimpleNamespace(bucket=lambda _: bucket))
        bucket = 'bucket'
        def __init__(self, name): self.name = name
        def __str__(self): return self.name
    for root in ('gs://bucket/nba', 'gs://bucket/wnba', 'gs://bucket/nba/'):
        locking._blob(Root(root))
    assert paths[0] != paths[1] and paths[0] == paths[2]


def test_cli_gc_contention_uses_nonzero_temporary_failure(monkeypatch):
    from contextlib import contextmanager
    from typer.testing import CliRunner
    from iv import cli
    @contextmanager
    def busy(*args, **kwargs):
        raise locking.LockBusy('state busy')
        yield
    monkeypatch.setattr(cli, '_load', lambda: SimpleNamespace(out_tree='unused', bookkeeping=lambda: None))
    monkeypatch.setattr(cli, 'writer_lock', busy)
    result = CliRunner().invoke(cli.app, ['gc', 'raw/'])
    assert result.exit_code == 75 and 'state busy' in result.output


def test_cli_unlock_requires_explicit_stopped_owner_confirmation(monkeypatch):
    from typer.testing import CliRunner
    from iv import cli
    monkeypatch.setattr(cli, '_load', lambda: pytest.fail('must reject before touching state'))
    result = CliRunner().invoke(cli.app, ['unlock', '--owner', 'some-owner'])
    assert result.exit_code == 1 and 'Stop the owning process' in result.output


def test_heartbeat_credentials_are_runtime_io_while_stage_remains_guarded(tmp_path, monkeypatch):
    from pathlib import Path
    import polars as pl
    from iv import Pipeline
    from iv.errors import DeclError
    entered, finish, renewed = threading.Event(), threading.Event(), threading.Event()
    store = Store()
    class CredentialBlob(Blob):
        def upload_from_string(self, value, **kwargs):
            if threading.current_thread().name == 'iv-writer-heartbeat':
                if not entered.wait(2):
                    raise RuntimeError('stage did not start')
                try:
                    Path('/var/run/secrets/workload-spiffe-credentials').exists()
                    renewed.set()
                    if not finish.wait(2):
                        raise RuntimeError('stage did not finish guard assertions')
                except BaseException:
                    renewed.set()
                    raise
            super().upload_from_string(value, **kwargs)
    monkeypatch.setattr(locking, '_blob', lambda root: CredentialBlob(store))
    iv = Pipeline(tree=tmp_path/'tree', stage_dir=tmp_path/'stage')
    lock = locking.WriterLock('gs://bucket/nba', heartbeat_seconds=0.01,
                              runtime_scope=iv.bookkeeping)
    @iv.data(dataset='result/', why='exercise active stage during credential refresh')
    def result():
        entered.set()
        try:
            assert renewed.wait(3)
            assert lock.failed is None
            with pytest.raises(DeclError, match='undeclared local read'):
                Path('/var/run/secrets/workload-spiffe-credentials').exists()
            with pytest.raises(DeclError, match='undeclared local read'):
                (tmp_path/'other-undeclared-input').read_text()
        finally:
            finish.set()
        return pl.DataFrame({'value': [1]})
    lock.acquire()
    try:
        result()
        lock.check()
    finally:
        finish.set()
        lock.release()
    assert store.value is None
