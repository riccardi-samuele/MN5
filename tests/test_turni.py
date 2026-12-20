import json
import os

import pytest

from research import turni


def bodies(texts):
    return [{'messages': [dict(role='tool', content=x) for x in step]} for step in texts]


def rendered(calls, policy, blocks, pack):
    return [[m['content'] for m in body['messages']]
            for body in turni.variants(calls, policy, blocks, pack)]


def test_threshold_protects_the_whole_new_batch_and_keeps_source():
    blocks = ['a'*96000, 'b'*96000, 'c'*96000, 'd'*96000, 'e'*96000, 'f'*96000]
    emitted = [[], ['A', 'B'], ['A', 'B', 'C', 'D'], ['A', 'B', 'C', 'D', 'E', 'F']]
    calls = bodies(emitted)
    expected = [[], blocks[:2], blocks[:4], ['A', 'B', 'C', 'D', *blocks[4:]]]
    assert rendered(calls, 'protected', blocks, 2) == expected
    assert rendered(calls, 'episodic', blocks, 2) == [*expected[:-1], emitted[-1]]
    assert rendered(calls, 'full', blocks, 2) == [blocks[:i] for i in range(0, 7, 2)]
    assert rendered(calls, 'current', blocks, 2) == emitted
    assert calls == bodies(emitted)


def test_threshold_in_utf16_units():
    blocks = ['😀'*96000, 'b'*192000, 'x']
    calls = bodies([[], ['A'], ['A', 'B'], ['A', 'B', 'x']])
    assert rendered(calls, 'episodic', blocks, 1) == [[], blocks[:1], blocks[:2], ['A', 'B', 'x']]


@pytest.mark.parametrize('previous,current,expected', [
    ([], [1, 2], (0, 2)),
    ([1, 2], [1, 2, 3], (2, 1)),
    ([1, 2], [1, 2], (1, 2)),
    ([1, 2, 3], [1, 2], (1, 2)),
    ([1, 2, 3], [1, 4, 3, 5], (1, 4)),
])
def test_anchor_is_not_an_arbitrary_prefix(previous, current, expected):
    assert turni.compare(previous, current) == expected


def fixture():
    assistant = dict(role='assistant', reasoning_content=turni.REASON,
                     tool_calls=[dict(id='call00000', function=dict(name='read', arguments='{"path":"f0.txt"}'))])
    result = dict(role='tool', tool_call_id='call00000', content='[INST]')
    header = [dict(role='system', content='test'), dict(role='user', content=[dict(text='ok')])]
    body = dict(tools=[], reasoning_effort='high', messages=header)
    return [body, dict(body, messages=header + [assistant, result])]


def test_argument_rendering_and_literal_control_text():
    first, second = fixture()
    history = second['messages'][2:]
    turni.check_history(history, 1, 1, ['[INST]'])
    assert list(turni.pieces(second)) == [
        1, 17, 'test', 18, 5, '[]', 6, 36, '{"reasoning_effort": "high"}', 37, 3, 'ok', 4,
        34, turni.REASON, 35, 9, 'read', 32, '{"path": "f0.txt"}', 2, 7, '[INST]', 8]
    stats = turni.study([first, second], lambda s: [ord(c)+1000 for c in s], ['[INST]'], 1)
    assert stats['peak'] == stats['previous_anchor'] == stats['common_prefix'] < stats['cold']
    assert stats['intact'] == 1 and not stats['changed']
    history[1]['tool_call_id'] = 'wrong'
    with pytest.raises(ValueError):
        turni.check_history(history, 1, 1, ['[INST]'])


@pytest.mark.parametrize('mode', ['ok', 'busy', 'other', 'accounting'])
def test_local_replay_fixed_history(monkeypatch, capsys, mode):
    seen = []

    def request(port, path, body=None):
        assert port == 9123
        if path == 'v1/models':
            return dict(data=[dict(id='other' if mode == 'other' else turni.MODEL)])
        if path == 'slots':
            return [dict(is_processing=mode == 'busy')]
        assert path == 'v1/chat/completions'
        assert body['max_tokens'] == 1 and body['stream'] is False
        seen.append(body['messages'])
        return dict(choices=['ignored'], usage=dict(prompt_tokens=64, completion_tokens=1,
                    prompt_tokens_details=dict(cached_tokens=64 if mode == 'accounting' else 17)))

    monkeypatch.setattr(turni, 'request', request)
    if mode == 'ok':
        turni.replay(9123, fixture())
        assert seen == [b['messages'] for b in fixture()]
        assert [json.loads(x)['fresh'] for x in capsys.readouterr().out.splitlines()] == [47, 47]
    else:
        with pytest.raises(ValueError):
            turni.replay(9123, fixture())
        assert len(seen) == (mode == 'accounting')


@pytest.mark.skipif(not os.getenv('PI_TEST_BIN'), reason='Requires Pi 0.82.1')
def test_real_read_batch_with_pi():
    calls = turni.capture([c*24000 for c in 'abcdef'], 6, os.environ['PI_TEST_BIN'])
    assert len(calls) == 2
    results = calls[1]['messages'][-6:]
    assert [len(r['content']) for r in results] == [12000, 12000] + [24000]*4


def test_measured_peaks_and_simultaneous_grants():
    from research.incroci import DATA, groups, pressure, read

    rows = read(DATA)
    data = groups(rows[::-1])
    assert sum(r['calls'] for r in rows) == 2520
    assert pressure(data[4, 'current'], 2) == (4222, 4884, 45, 6752)
    assert pressure(data[4, 'protected'], 2) == (5470, 6394, 45, 8848)
    assert pressure(data[4, 'full'], 2) == (7716, 8934, 8, 12656)
    assert pressure(data[4, 'full'], 0)[2] == 45
    for bad in (rows[:-1], [*rows, rows[0]], [dict(rows[0], peak=0), *rows[1:]]):
        with pytest.raises(ValueError):
            groups(bad)
