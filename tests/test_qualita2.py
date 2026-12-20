"""Recompute the answers from the visible Italian problems. No network or model."""
from itertools import permutations
import json
import re
import sys

import pytest

from research import qualita2 as q


def release(prompt, *, ignore_prerequisites=False):
    title, *rows = prompt.splitlines()
    budget = int(re.search(r'(\d+) minuti', title)[1])
    jobs = {i: (m, g, p) for i, m, g, p in (map(int, s.split()) for s in rows)}
    feasible = []
    for mask in range(1 << len(jobs)):
        selected = [j for j in jobs if mask & (1 << (j - 1))]
        if not ignore_prerequisites and any(jobs[j][2] and jobs[j][2] not in selected for j in selected):
            continue
        spent = sum(jobs[j][0] for j in selected)
        if spent <= budget:
            feasible.append((-sum(jobs[j][1] for j in selected), spent, selected))
    return min(feasible)[2]


def downtime(prompt, *, count_rows=False):
    threshold = int(re.search(r'almeno (\d+)', prompt)[1])
    times = {}
    for i, line in enumerate(prompt.splitlines()[1:]):
        s, a, b = line.split()
        times.setdefault(i if count_rows else s, set()).update(range(int(a), int(b)))
    timeline = ''.join('X' if sum(t in window for window in times.values()) >= threshold
                       else '.' for t in range(120))
    longest = max(timeline.split('.'), key=len)
    return [timeline.count('X'), len(longest), timeline.index(longest)]


def inventory(prompt):
    rows = {tuple(map(int, row.split())) for row in prompt.splitlines()[1:]}
    last = [(key, qty) for key, rev, qty in rows
            if rev == max(r for k, r, _ in rows if k == key)]
    if len(last) != len({key for key, _ in last}):
        return []
    return [sum(n for _, n in last), min((-n, key) for key, n in last)[1]]


def tasks(seed=29, rounds=1, split='dev'):
    return list(q.schedule(seed, rounds, split, 5056))


def test_contrast_and_independent_oracles():
    check = {'rilascio': release, 'allarmi': downtime, 'rettifiche': inventory}
    data = tasks(rounds=30)
    assert len(data) == 30 * 18
    seen = {}
    for key, body, expected in data[::3]:
        text = body['messages'][1]['content']
        family = key['pair'].split('/')[0]
        assert check[family](text) == expected
        if key['pair'] in seen:
            first, answer = seen[key['pair']]
            assert answer != expected
            assert sum(a != b for a, b in zip(first.split(), text.split(), strict=True)) == 1
        seen[key['pair']] = text, expected
    assert len(seen) == 90


def test_matched_schedule_and_splits():
    data = tasks()
    assert data == tasks() and data != tasks(seed=30)
    assert {q.digest(b['messages']) for _, b, _ in data}.isdisjoint(
        q.digest(b['messages']) for _, b, _ in tasks(split='test'))
    orders = set()
    for i in range(0, len(data), 3):
        triple = data[i:i+3]
        orders.add(tuple(key['level'] for key, _, _ in triple))
        assert len({q.digest({**b, 'reasoning_effort': None}) for _, b, _ in triple}) == 1
        for key, b, _ in triple:
            assert b['max_tokens'] == 8192 and b['thinking_budget'] == 5056
            assert key['request_hash'] == q.digest(b)
    assert orders == set(permutations(q.LEVELS))


def reply(content, finish='stop'):
    message = dict(role='assistant', content=content, reasoning_content='hidden [1,2,3]')
    return dict(model=q.MODEL, choices=[dict(message=message, finish_reason=finish)],
                usage=dict(prompt_tokens=20, completion_tokens=40, total_tokens=60,
                           prompt_tokens_details=dict(cached_tokens=4),
                           completion_tokens_details=dict(reasoning_tokens=30)),
                timings=dict(cache_n=4, prompt_n=16, predicted_n=40))


@pytest.mark.parametrize('content', ['[1,2] extra', ' [true]', '[1.0]', '["1"]', '[[2]]',
                                     '[NaN]', '[] []', 'null', '', None, 'Markdown\n[]'])
def test_exact_format(content):
    result = q.observe(lambda *_: reply(content), {})
    assert result['state'] == 'format' and result['answer'] is None
    assert 'hidden' not in json.dumps(result)


def test_failed_calls_and_partial_answer():
    for finish in ['length', 'tool_calls']:
        result = q.observe(lambda *_: reply('[1,2,3]', finish), {})
        assert result['answer'] is None and result['state'] != 'stop'
    response = reply('[]')
    response['timings']['prompt_n'] = 35
    assert q.observe(lambda *_: response, {})['state'] == 'error'

    def fail(*_):
        raise TimeoutError('private text')
    timeout = q.observe(fail, {})
    assert timeout['state'] == 'error' and 'private' not in json.dumps(timeout)


def test_refuse_tampering():
    data = tasks()
    rows = [{**key, **q.observe(lambda *_: reply('[]'), {})} for key, _, _ in data]
    for altered in [rows[:-1], rows + rows[:1], rows[::-1], rows[:1] + rows[:-1]]:
        with pytest.raises(ValueError):
            q.score(data, altered)
    for change in (dict(request_hash='other'), dict(state='length'), dict(generated=8193),
                   dict(reasoning=41), dict(answer=[False])):
        with pytest.raises(ValueError):
            q.score(data, [{**rows[0], **change}, *rows[1:]])
    with pytest.raises(ValueError):
        q.score(tasks(split='test'), rows)


def test_run_score_and_no_text(tmp_path, monkeypatch, capsys):
    data = tasks()
    by_hash = {q.digest(b): (key, a) for key, b, a in data}
    first = {k['pair']: a for k, _, a in data if k['variant'] == 0}

    def call(port, route, body):
        assert port == 8123
        if route == 'v1/models':
            return dict(data=[dict(id=q.MODEL, max_model_len=270336)])
        if route == 'tokenize':
            return dict(tokens=[7]*20)
        key, expected = by_hash[q.digest(body)]
        if route == 'apply-template':
            settings = json.dumps(dict(reasoning_effort=key['level']))
            return dict(prompt='[MODEL_SETTINGS]' + settings + '[/MODEL_SETTINGS]'
                        + body['messages'][1]['content'])
        assert route == 'v1/chat/completions'
        item = {'low': [], 'high': first[key['pair']], 'max': expected}[key['level']]
        return reply(json.dumps(item))

    path = tmp_path / 'rows.jsonl'
    monkeypatch.setattr(q, 'request', call)
    args = ['--seed', '29', '--file', str(path)]
    monkeypatch.setattr(sys, 'argv', ['q', 'run', '--port', '8123', *args])
    q.main()
    summary = json.loads(capsys.readouterr().out)
    low, high, top = [summary['levels'][level] for level in q.LEVELS]
    assert [c['correct'] for c in (low, high, top)] == [1, 3, 6]
    assert [c['both'] for c in (low, high, top)] == [0, 0, 3]
    assert top['won_vs_high'] == top['both_won_vs_high'] == 3
    assert top['generated'] == 240 and top['cached'] == 24
    assert 'hidden' not in path.read_text() and 'messages' not in path.read_text()
    with pytest.raises(SystemExit):
        q.main()  # No overwrite
    monkeypatch.setattr(q, 'request', None)
    monkeypatch.setattr(sys, 'argv', ['q', 'score', *args])
    q.main()
    assert json.loads(capsys.readouterr().out) == summary


def test_shortcuts():
    """Sensitivity to three specific omissions in the 30 development rounds."""
    scores = {}
    for key, body, expected in tasks(rounds=30)[::3]:
        text = body['messages'][1]['content']
        family = key['pair'].split('/')[0]
        if family == 'rilascio':
            guess = release(text, ignore_prerequisites=True)
        elif family == 'allarmi':
            guess = downtime(text, count_rows=True)
        else:
            guess = []
        scores.setdefault(family, {}).setdefault(key['pair'], {})[key['variant']] = guess == expected
    for family, expected in [('rilascio', (14, 21, 12)), ('allarmi', (4, 4, 3)),
                             ('rettifiche', (0, 30, 0))]:
        pairs = scores[family].values()
        assert (sum(p[0] for p in pairs), sum(p[1] for p in pairs),
                sum(all(p.values()) for p in pairs)) == expected


def test_reject_ignored_level():
    def call(route, payload=None):
        if route == 'v1/models':
            return dict(data=[dict(id=q.MODEL, max_model_len=270336)])
        if route == 'tokenize':
            return dict(tokens=[7])
        return dict(prompt='[MODEL_SETTINGS]{"reasoning_effort":"high"}[/MODEL_SETTINGS]'
                    + payload['messages'][1]['content'])

    with pytest.raises(ValueError, match='Template'):
        q.preflight(call, tasks())
