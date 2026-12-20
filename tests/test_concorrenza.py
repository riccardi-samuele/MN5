import re
import json

import pytest

from research import concorrenza as bench


@pytest.fixture
def idle(monkeypatch):
    def request(port, route, timeout):
        if route == 'slots':
            return [dict(is_processing=False)] * 4
        return dict(data=[dict(id='nemochonk-nano')])
    monkeypatch.setattr(bench, 'request', request)


def test_peak_excludes_single_events_and_touching_intervals():
    rows = [dict(visible=a, last=b) for a, b in [(1, 3), (3, 5), (2, 4), (2, 2)]]
    assert bench.peak_visible(rows) == 2
    assert bench.peak_visible([]) == 0


@pytest.mark.parametrize('shared', [True, False])
def test_group_accounting(idle, monkeypatch, shared):
    inputs = []
    def stream(port, body, ready, seen):
        system, user = body['messages']
        marker, = re.findall(r'[0-9a-f]{16}', user['content'])
        inputs.append(system['content'])
        ready()
        return dict(start=10, first=11, visible=12, last=14, end=15, gap=.1,
                    text=marker + '\nexample', reasoning='private', stop='length',
                    prompt=80, generated=512, cached=0)
    monkeypatch.setattr(bench.parallel, 'stream', stream)
    result = bench.burst(8080, 8, 512, 10, shared, '0123456789' * 8)
    assert len(set(inputs)) == (1 if shared else 8)
    assert result['slots'] == 4 and result['peak_visible'] == 8
    assert result['wall_s'] == 5 and result['tokens_per_second'] == 4096/5
    assert result['markers_ok'] == result['full'] == 8
    assert result['worst_ttfv_s'] == 2 and result['worst_gap_s'] == .1
    assert 'private' not in json.dumps(result) and 'example' not in json.dumps(result)


def test_failure_never_improves_rate(idle, monkeypatch):
    def stream(port, body, ready, seen):
        ready()
        raise TimeoutError('private')
    monkeypatch.setattr(bench.parallel, 'stream', stream)
    result = bench.burst(8080, 2, 512, 0, False, '')
    assert result['errors'] == 2 and 'tokens_per_second' not in result
    assert 'private' not in json.dumps(result)
    with pytest.raises(ValueError, match='short'):
        bench.burst(8080, 4, 512, 200, False, 'abc')


def test_foreign_marker_in_reasoning(idle, monkeypatch):
    keys = ['1'*16, '2'*16, '3'*16]
    monkeypatch.setattr(bench.secrets, 'token_hex', lambda n: keys.pop(0))
    def stream(port, body, ready, seen):
        marker, = re.findall(r'[0-9a-f]{16}', body['messages'][0]['content'])
        ready()
        return dict(start=1, first=2, visible=3, last=4, end=5, gap=.2,
                    text=marker, reasoning='1'*16, stop='stop', generated=98)
    monkeypatch.setattr(bench.parallel, 'stream', stream)
    result = bench.burst(8080, 2, 512, 0, False, '')
    assert result['rows'][1]['foreign'] and result['markers_ok'] == 1
    assert result['full'] == 0
