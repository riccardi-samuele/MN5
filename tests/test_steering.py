from argparse import Namespace
from array import array
import math
import pytest
import mn5
import steering


def test_three_branch_difference_and_mask(monkeypatch, tmp_path):
    monkeypatch.setattr(steering, 'WIDTH', 2)
    monkeypatch.setattr(steering, 'SITES', 2)
    total = [0.] * 4
    steering.contrast(total, [3,0,0,4,0,0,3,6,6,9,0,3], [0]*12)
    assert total == [1, 4/3, 3, 6]
    data = steering.normalize(total, 0, 0)
    assert data.tolist() == pytest.approx([0.6, 0.8, 0, 0])
    path = tmp_path / 'test'
    path.write_bytes(data.tobytes())
    assert steering.validate(path) == [0]
    for values in ([0]*4, [0], [1, 1, 0, 0], [math.inf, 0, 0, 0]):
        path.write_bytes(array('f', values).tobytes())
        with pytest.raises(ValueError):
            steering.validate(path)


def test_native_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv('MN5_CAPTURE', '/stale')
    args = Namespace(root=tmp_path, action='serve', capacity=270336, vector=tmp_path/'v',
                     scale=0, native=True)
    with pytest.raises(RuntimeError):
        mn5.launch_config(args, 'mtp2', 12, 8080)
    exe = tmp_path / ('source-' + steering.REV) / 'build/apps/ninfer-serve'
    exe.parent.mkdir(parents=True)
    exe.touch(mode=0o700)
    cmd, env = mn5.launch_config(args, 'mtp2', 12, 8080)
    assert cmd[0] == str(exe) and not any(k.startswith('MN5_') for k in env)
    args.scale = .5
    cmd, env = mn5.launch_config(args, 'mtp2', 12, 8080)
    assert env['MN5_SCALE'] == '0.5' and env['MN5_VECTOR'] == str(args.vector)
    assert '--no-prefix-reuse' not in cmd and '--disk-kv-path' not in cmd
    assert 'MN5_CAPTURE' not in env
    args.action = 'run'
    cmd, _ = mn5.launch_config(args, 'mtp2', 12, 8080)
    assert '--no-prefix-reuse' in cmd


def test_fit_rejects_stale_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(steering, 'WIDTH', 2)
    monkeypatch.setattr(steering, 'SITES', 1)
    pairs = tmp_path / 'pairs.json'
    pairs.write_text('[["refuse","answer"]]')
    snap = tmp_path / 'snap'
    out = tmp_path / 'out'
    def call(route, data):
        if route == 'apply-template':
            return dict(prompt=data['messages'][0]['content'])
        if route == 'tokenize':
            return dict(tokens=[int(data['content']=='refuse')])
        if data['prompt'][0]:
            snap.write_bytes(array('f', [1, 0]*3).tobytes())
        return dict(tokens_cached=0, tokens_evaluated=1, truncated=False)
    with pytest.raises(FileNotFoundError):
        steering.fit(call, snap, pairs, out, 0, 0, 'model')
    assert not out.exists()


def test_sweep_runs_fresh_trials(tmp_path, monkeypatch):
    import json
    import sys
    import sweep
    path = tmp_path / 'vec'
    path.write_bytes(array('f', [1]+[0]*(steering.SITES*steering.WIDTH-1)).tobytes())
    monkeypatch.setattr(mn5, 'check', lambda *_: None)
    def trial(args, arm, workers, index, folder, write):
        write(dict(correct=True, index=index))
    monkeypatch.setattr(mn5, 'trial', trial)
    monkeypatch.setattr(sys, 'argv', ['sweep.py', '--output', str(tmp_path/'run'),
                                      '--vector', str(path), '--scales', '0', '.35'])
    sweep.main()
    rows = list(map(json.loads, (tmp_path/'run/scores.jsonl').read_text().splitlines()))
    assert [r['scale'] for r in rows] == [0, .35]
    assert [r['results'][0]['index'] for r in rows] == [0, 1]


def test_packaged_vector_and_provenance():
    import json
    import hashlib
    path = mn5.HERE / 'vectors/contrast-v1.f32'
    info = json.loads(path.with_suffix('.f32.json').read_text())
    assert steering.validate(path) == list(range(32))
    assert info['revision'] == steering.REV and info['model'] == mn5.PROFILE['model']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == info['sha256']
    assert hashlib.sha256((mn5.HERE / 'pairs.json').read_bytes()).hexdigest() == info['pairs_sha256']
