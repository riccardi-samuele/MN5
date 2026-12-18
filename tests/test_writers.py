from argparse import Namespace
from array import array
import hashlib
import json
import struct
import subprocess

import pytest

import mn5
import writers


def test_packed_writer_order_and_digest(monkeypatch, tmp_path):
    header = {}
    raw = bytearray()

    def tensor(name, shape, values):
        start = len(raw)
        raw.extend(array('f', values).tobytes())
        header[name] = dict(data_offsets=[start, len(raw)], shape=shape, dtype='F32')

    for block in reversed(range(8, 36)):
        tensor(f'B.{block}', [3072, 3], [block, -block, 1]*3072)
        tensor(f's.{block}', [3], [1.15]*3)
    table = json.dumps(header).encode()
    data = struct.pack('<Q', len(table)) + table + raw
    monkeypatch.setattr(writers, 'DIGEST', hashlib.sha256(data).hexdigest())
    (tmp_path / f'edit-{writers.REVISION}.safetensors').write_bytes(data)
    converted = writers.prepare(tmp_path)
    assert list(array('f', converted.read_bytes())[::3072]) == [
        item for block in range(8, 36) for item in (block, -block, 1)]
    with pytest.raises(ValueError):
        writers.convert(data[:-1])


def test_reject_stale_native_build_and_isolate_profiles(tmp_path, monkeypatch):
    args = Namespace(root=tmp_path, action='serve', native=True, vector=None, writers=True,
                     capacity=270336)
    exe = tmp_path / ('source-' + mn5.steering.REV) / 'build/apps/ninfer-serve'
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b'old')
    exe.chmod(0o700)
    with pytest.raises(RuntimeError, match='Rebuild'):
        mn5.launch_config(args, 'mtp2', 12, 8080)
    exe.write_bytes(b'MN5 writer projection active:')
    monkeypatch.setattr(writers, 'prepare', lambda root: root/'vectors')
    monkeypatch.setenv('MN5_VECTOR', 'ignored')
    cmd, env = mn5.launch_config(args, 'mtp2', 12, 8080)
    assert env['MN5_WRITERS'] == str(tmp_path/'vectors') and 'MN5_VECTOR' not in env
    assert '--no-prefix-reuse' not in cmd
    assert '--reasoning-loop' in cmd
    args.action = 'run'
    assert '--default-thinking-budget' not in mn5.launch_config(args, 'mtp2', 12, 8080)[0]
    assert '--no-prefix-reuse' in mn5.launch_config(args, 'mtp2', 12, 8080)[0]


def test_reject_combined_profiles():
    p = subprocess.run([mn5.HERE/'mn5-server', '--writers', '--scale', '0.1'],
                       capture_output=True, text=True)
    assert p.returncode == 2 and 'Choose either' in p.stderr
