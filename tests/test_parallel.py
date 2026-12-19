from argparse import Namespace
import json
import shutil
import subprocess

import pytest

import mn5
import parallel


def test_native_profiles_are_opt_in(tmp_path, monkeypatch):
    args = Namespace(action='serve', root=tmp_path, sessions=2, native=True, vector=None,
                     interactive=True, refresh_drafts=True, capacity=270336)
    binary = tmp_path / ('source-' + mn5.steering.REV) / 'build/apps/ninfer-serve'
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b'old')
    binary.chmod(0o700)
    with pytest.raises(RuntimeError, match='Rebuild'):
        mn5.launch_config(args, 'mtp2', 12, 8080)
    binary.write_bytes(b'MN5_INTERACTIVE_V1 MN5_REFRESH_V1')
    _, env = mn5.launch_config(args, 'mtp2', 12, 8080)
    assert env['MN5_INTERACTIVE_V1'] == env['MN5_REFRESH_V1'] == '1'
    args.interactive = args.refresh_drafts = False
    monkeypatch.setenv('MN5_INTERACTIVE_V1', '1')
    _, env = mn5.launch_config(args, 'mtp2', 12, 8080)
    assert 'MN5_INTERACTIVE_V1' not in env and 'MN5_REFRESH_V1' not in env


@pytest.mark.parametrize('args', [['--interactive'], ['--sessions', '2', '--refresh-drafts', '--draft', 'plain']])
def test_bad_options(args):
    p = subprocess.run([mn5.HERE/'mn5-server', *args], capture_output=True)
    assert p.returncode == 2


def test_synthetic_pair(monkeypatch):
    def stream(port, body, ready, seen):
        ready()
        seen.set()
        answer = body['messages'][-1]['content'].split()[1].rstrip('.')
        return dict(start=1, first=2, visible=3, last=5, end=6, text=answer,
                    reasoning='', generated=100)
    monkeypatch.setattr(parallel, 'stream', stream)
    for padding in (0, 100):
        result = parallel.pair(8080, padding)
        assert all(r['isolated'] and r['ttfv'] == 2 for r in result['rows'])
        assert result['visible_overlap'] == 2
        assert result['generated_per_wall_second'] == 40
        assert 'reasoning' not in json.dumps(result)


def test_policy(tmp_path):
    if not shutil.which('c++'):
        pytest.skip('no C++ compiler')
    exe = tmp_path / 'policy'
    subprocess.run(['c++', '-std=c++20', '-I', mn5.HERE/'native', '-x', 'c++', '-', '-o', exe],
                   input=r"""
#include "parallel.h"
#include <cassert>
int main() {
    mn5_parallel::Policy p(true);
    p.interactive = p.refresh = true;
    assert(p.size(16384, false) == 16384);
    assert(p.size(16384, true) == 2048);
    assert(p.size(127, true) == 127);
    p.observe(2048, .45);
    p.observe(1024, .55);
    p.observe(512, .60);
    assert(p.limit == 512);
    for (int i=0; i<3; ++i) p.observe(512, .1);
    assert(p.limit == 1024);
    for (int i=0; i<256; ++i) {
        assert(!p.reprobe(2));
        assert(!p.reprobe(1));
    }
    assert(p.reprobe(2));
    assert(!p.reprobe(3));
}
""", text=True, check=True)
    subprocess.run([exe], check=True)


def test_sustained_validates_counts(monkeypatch):
    monkeypatch.setattr(parallel, 'prompt', lambda call, corpus, size, case: [case]*size)
    def request(port, route, payload):
        n = payload['n_predict']
        return dict(truncated=False, stop_type='limit', tokens_predicted=n,
                    timings=dict(prompt_n=1, cache_n=len(payload['prompt'])-1,
                                 predicted_n=n, predicted_ms=25, predicted_per_second=100))
    monkeypatch.setattr(parallel, 'request', request)
    result = parallel.sustained(8080, list(range(20)), 10)
    assert [r['cached'] for r in result['rows']] == [9, 9]
    assert [r['generated'] for r in result['rows']] == [4096, 4096]
    assert [r['generated'] for r in result['primed']] == [2, 2]
    quad = parallel.sustained(8080, list(range(40)), 10, limit=1024, clients=4)
    assert len(quad['rows']) == 4 and len(quad['primed']) == 4
    assert all(r['generated'] == 1024 and r['cached'] == 9 for r in quad['rows'])
    monkeypatch.setattr(parallel, 'request', lambda *args: dict(truncated=True, timings={}))
    with pytest.raises(RuntimeError, match='Invalid context'):
        parallel.sustained(8080, list(range(20)), 10)


def test_remote_sessions():
    import shlex
    import remote
    args = Namespace(port=8080, remote_port=8080, ssh_port=None, host='gpu', start='/workspace/MN5',
                     server_args=['--sessions', '2', '--interactive', '--writers'])
    assert shlex.split(remote.command(args)[-1])[-4:] == args.server_args


def test_reject_short_corpus(tmp_path, monkeypatch):
    file = tmp_path / 'fixture.txt'
    file.write_text('text')
    monkeypatch.setattr(parallel, 'request', lambda *_: dict(tokens=[1, 2, 3]))
    with pytest.raises(ValueError, match='disjoint'):
        parallel.deep_requests(8080, file, size=1, clients=4)


def test_wrong_marker_is_not_a_pass(monkeypatch):
    def stream(port, body, ready, seen):
        ready()
        return dict(start=1, first=2, visible=3, last=5, end=6, text='wrong',
                    reasoning='', generated=100)
    monkeypatch.setattr(parallel, 'stream', stream)
    assert not any(r['isolated'] for r in parallel.pair(8080)['rows'])
