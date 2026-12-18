import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

import pytest

import mn5

DATA = bytes(range(251)) * 10000
SHA = hashlib.sha256(DATA).hexdigest()


@pytest.fixture
def origin(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(mn5.time, 'sleep', lambda _: None)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            assert not (tmp_path/'model').exists()
            header = self.headers.get('Range')
            calls.append(header)
            start = int(header[6:-1]) if header else 0
            if self.path == '/ignore':
                start = 0
            if self.path == '/fail':
                self.send_error(404)
                return
            self.send_response(206 if start else 200)
            if start:
                first = 0 if self.path == '/bad' else start
                self.send_header('Content-Range', f'bytes {first}-{len(DATA)-1}/{len(DATA)}')
            self.send_header('Content-Length', str(len(DATA)-start))
            self.end_headers()
            end = 1234567 if self.path == '/drop' and len(calls) == 1 else len(DATA)
            try:
                self.wfile.write(DATA[start:end])
            except ConnectionError:
                pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=lambda: server.serve_forever(0.01))
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}', tmp_path/'model', calls
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize('route', ['/normal', '/ignore', '/drop'])
def test_resume_stream_hash(origin, route, monkeypatch):
    url, path, calls = origin
    partial = path.with_suffix('.part')
    partial.write_bytes(DATA[:123])
    monkeypatch.setattr(mn5, 'check', lambda *_: pytest.fail('second full read'))
    mn5.fetch_weights(url + route, path, SHA, len(DATA))
    assert path.read_bytes() == DATA and not partial.exists()
    assert calls[0] == 'bytes=123-'
    if route == '/drop':
        assert calls == ['bytes=123-', 'bytes=1234567-']


def test_complete_partial_and_cache(origin):
    url, path, calls = origin
    path.with_suffix('.part').write_bytes(DATA)
    mn5.fetch_weights(url, path, SHA, len(DATA))
    assert path.read_bytes() == DATA and not calls
    path.write_bytes(b'broken')
    with pytest.raises(ValueError):
        mn5.fetch_weights(url, path, SHA, len(DATA))


def test_wrong_digest_never_published(origin):
    url, path, calls = origin
    with pytest.raises(ValueError, match='SHA-256'):
        mn5.fetch_weights(url, path, '0'*64, len(DATA))
    assert not path.exists() and not path.with_suffix('.part').exists()


@pytest.mark.parametrize('route', ['/bad', '/fail'])
def test_bad_range_and_404_leave_prefix(origin, route):
    url, path, calls = origin
    path.with_suffix('.part').write_bytes(DATA[:50])
    with pytest.raises((ValueError, OSError)):
        mn5.fetch_weights(url + route, path, SHA, len(DATA))
    assert not path.exists() and path.with_suffix('.part').read_bytes() == DATA[:50]
    assert len(calls) == 1


def test_overlap_runtime(tmp_path, monkeypatch):
    barrier = threading.Barrier(2, timeout=3)
    monkeypatch.setattr(mn5, 'install_runtime', lambda root: barrier.wait())
    monkeypatch.setattr(mn5, 'fetch_weights', lambda *args: barrier.wait())
    monkeypatch.setitem(mn5.PROFILE, 'bytes', 100)
    monkeypatch.setattr(mn5.shutil, 'disk_usage', lambda _: type('Disk', (), dict(free=10**11)))
    mn5.install(tmp_path, True)


def test_hash_runs_off_reader_thread(origin, monkeypatch):
    url, path, _ = origin
    real = hashlib.sha256
    worker_ids = set()

    class Tracker:
        def __init__(self):
            self.sha = real()

        def update(self, block):
            worker_ids.add(threading.get_ident())
            self.sha.update(block)

        def hexdigest(self):
            return self.sha.hexdigest()

    monkeypatch.setattr(mn5.hashlib, 'sha256', Tracker)
    mn5.fetch_weights(url + '/drop', path, SHA, len(DATA))
    assert len(worker_ids) == 1 and threading.get_ident() not in worker_ids


def test_preparation_fails_before_network_on_runtime_error(origin):
    from concurrent.futures import Future
    url, path, calls = origin
    runtime = Future()
    runtime.set_exception(RuntimeError('failed runtime'))
    with pytest.raises(RuntimeError, match='failed runtime'):
        mn5.fetch_weights(url, path, SHA, len(DATA), runtime)
    assert not calls and not path.exists()


def test_runtime_only_avoids_refetch(tmp_path, monkeypatch):
    exe = mn5.binary(tmp_path)
    exe.parent.mkdir()
    exe.touch()
    monkeypatch.setattr(mn5, 'fetch', lambda *_: pytest.fail('network'))
    verified = []
    monkeypatch.setattr(mn5, 'verify_build', verified.append)
    mn5.install_runtime(tmp_path)
    assert verified == [tmp_path]


def test_trust_cache_opt_in_and_invalidation(tmp_path, monkeypatch):
    weights = tmp_path / 'model'
    weights.write_bytes(DATA)
    calls = []
    check = mn5.check

    def counted(path, digest):
        calls.append(digest)
        check(path, digest)

    monkeypatch.setattr(mn5, 'check', counted)
    mn5.verify_weights(weights, SHA, trust_cache=True)
    mn5.verify_weights(weights, SHA, trust_cache=True)
    assert calls == [SHA]
    mn5.verify_weights(weights, SHA)
    assert calls == [SHA, SHA]
    with pytest.raises(ValueError):
        mn5.verify_weights(weights, '0'*64, trust_cache=True)
    other = tmp_path / 'replacement'
    other.write_bytes(b'!' * len(DATA))
    other.replace(weights)
    with pytest.raises(ValueError):
        mn5.verify_weights(weights, SHA, trust_cache=True)


def test_verified_download_seeds_cache(origin, monkeypatch):
    url, weights, _ = origin
    mn5.fetch_weights(url, weights, SHA, len(DATA))
    monkeypatch.setattr(mn5, 'check', lambda *_: pytest.fail('unnecessary second hash'))
    mn5.verify_weights(weights, SHA, trust_cache=True)


def test_changed_during_verification_is_not_cached(tmp_path, monkeypatch):
    weights = tmp_path / 'model'
    weights.write_bytes(DATA)
    monkeypatch.setattr(mn5, 'check', lambda *_: weights.write_bytes(b'changed'))
    with pytest.raises(ValueError, match='changed during'):
        mn5.verify_weights(weights, SHA, trust_cache=True)
    assert not (tmp_path/'model.verified').exists()


def test_server_cache_flag(monkeypatch, tmp_path):
    from argparse import Namespace
    args = Namespace(root=tmp_path, action='serve', port=9000, native=False, trust_cache=True)
    exe = mn5.binary(tmp_path)
    exe.parent.mkdir()
    exe.touch()
    weights = tmp_path / mn5.PROFILE['weights']
    weights.write_bytes(DATA)
    monkeypatch.setitem(mn5.PROFILE, 'sha256', SHA)
    mn5.verify_weights(weights, SHA)
    calls = []
    monkeypatch.setattr(mn5, 'check', lambda *_: pytest.fail('redundant hash'))
    monkeypatch.setattr(mn5, 'verify_build', lambda root: calls.append('runtime'))
    monkeypatch.setattr(mn5.os, 'execve', lambda *_: calls.append('exec'))
    mn5.serve(args, prepare=True)
    assert calls == ['runtime', 'exec']
