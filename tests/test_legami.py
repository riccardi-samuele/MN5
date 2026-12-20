"""Offline endpoint. Solve the rendered problem without using the generator's answer."""
import json
import re
import sys

import pytest

from research import legami


def encode(text):
    return [ord(c) + 100 for c in text]


def decode(ids):
    return ''.join(chr(t - 100) for t in ids)


class Endpoint:
    capacity = 1048576
    model = 'nemochonk-nano'
    stop = 'eos'
    mode = 'correct'
    change = None
    ids = None
    visible = None

    def __call__(self, route, payload=None):
        if route == 'v1/models':
            return dict(data=[dict(id=self.model, max_model_len=self.capacity)])
        if route == 'apply-template':
            assert payload['reasoning_effort'] == 'high'
            return dict(prompt='[INST]' + payload['messages'][0]['content'] + '[/INST]')
        if route == 'tokenize':
            s = payload['content']
            assert payload['parse_special'] == (s in ('[INST]', '[/INST]'))
            return dict(tokens=encode(s))
        if route == 'detokenize':
            self.visible = decode(payload['tokens'])
            return dict(content=self.visible)
        assert route == 'completion'
        assert payload['cache_prompt'] is payload['stream'] is False
        assert payload['return_tokens'] and payload['n_predict'] == 4096
        assert payload['seed'] == 42 and payload['temperature'] == 0
        assert not {'content', 'prompt'}.intersection(payload['response_fields'])
        self.ids = payload['prompt']
        text = decode(self.ids)
        assert text.startswith('[INST]') and text.endswith('[/INST]')
        key = re.search(r'chiave (K\d+)', text)[1]
        links = dict(re.findall(r'MN5-L (K\d+) (R\d+)', text))
        assert len(links) == 3
        for ref in links.values():
            assert text.count('MN5-R ' + ref) == text.count('MN5-V ' + ref) == 4
        ref = links[key]
        active = sorted(re.findall(r'MN5-R ' + ref + r' (\d+) ATTIVA', text))
        assert len(active) == 2
        values = dict(re.findall(r'MN5-V ' + ref + r' (\d+) (V\d+)', text))
        self.expected = values[active[-1]]
        response = {'correct': self.expected, 'old': values[active[0]],
                    'extra': self.expected + '!', 'empty': ''}[self.mode]
        tokens = [34] + encode('private ' + self.expected)
        if self.mode != 'empty':
            tokens += [35] + encode(' ' + response + '\n') + [2]
        n, size = len(tokens), len(self.ids)
        out = dict(tokens=tokens, tokens_predicted=n, tokens_evaluated=size,
                   truncated=False, tokens_cached=0, stop_type=self.stop,
                   timings=dict(prompt_n=size, cache_n=0, predicted_n=n))
        if self.change:
            name, value = self.change
            (out if name in out else out['timings'])[name] = value
        return out


def test_permutations_and_depth():
    ep = Endpoint()
    corpus = 'z' * 1040384
    hashes, targets = set(), set()
    for size in (4096, 1040384):
        for order in legami.ORDERS:
            row = legami.probe(ep, corpus, size, 42, order)
            assert row['exact'] and row['has_answer'] and row['prompt'] == len(ep.ids) == size
            assert 'private' not in ep.visible
            assert ep.expected not in json.dumps(row)
            for letter, pct in zip(order, (10, 45, 80), strict=True):
                pos = size * pct // 100
                assert decode(ep.ids[pos:pos+7]) == '\n\nMN5-' + letter.upper()
            hashes.add(row['input_hash'])
            targets.add(ep.expected)
    assert len(targets) == 1 and len(hashes) == 12
    assert legami.probe(ep, corpus, 4096, 42, 'lrv')['input_hash'] in hashes
    assert legami.probe(ep, corpus, 4096, 43, 'lrv')['input_hash'] not in hashes


def test_balanced_distractors():
    blocks, _, _ = legami.records(42)
    revisions = {}
    for row in blocks['r']:
        _, ref, number, state = row.split()
        revisions.setdefault(ref, {})[number] = state
    latest = set()
    for states in revisions.values():
        assert len(states) == 4 and list(states.values()).count('ATTIVA') == 2
        latest.add(max(number for number, state in states.items() if state == 'ATTIVA'))
    assert len(latest) == 3
    assert len({frozenset(states) for states in revisions.values()}) == 1
    assert len({row.split()[-1] for row in blocks['v']}) == 12


@pytest.mark.parametrize('mode,stop', [('empty', 'eos'), ('old', 'eos'),
                                       ('extra', 'eos'), ('correct', 'limit')])
def test_strict_answer(mode, stop):
    ep = Endpoint()
    ep.mode, ep.stop = mode, stop
    row = legami.probe(ep, 'z'*4096, 4096, 42, 'lrv')
    assert not row['exact'] and row['has_answer'] == (mode != 'empty')


@pytest.mark.parametrize('field,value', [('truncated', True), ('tokens_cached', 1), ('cache_n', 1),
                                        ('tokens_evaluated', 4095), ('prompt_n', 4095),
                                        ('tokens_predicted', 6), ('predicted_n', 7)])
def test_bad_accounting(field, value):
    ep = Endpoint()
    ep.change = (field, value)
    with pytest.raises(legami.ProbeError):
        legami.probe(ep, 'x'*4096, 4096, 42, 'lrv')


def test_refuse_before_generation():
    ep = Endpoint()
    for size in (4095, 1040385):
        with pytest.raises(legami.ProbeError):
            legami.probe(ep, '', size, 42, 'lrv')
    with pytest.raises(legami.ProbeError, match='Corpus'):
        legami.probe(ep, 'small', 4096, 42, 'lrv')
    ep.capacity = 8191
    with pytest.raises(legami.ProbeError, match='context'):
        legami.probe(ep, 'x'*4096, 4096, 42, 'lrv')
    assert ep.ids is None


def test_port_and_json(monkeypatch, tmp_path, capsys):
    corpus = tmp_path / 'fixture'
    corpus.write_text('private' * 1000)
    ep = Endpoint()
    monkeypatch.setattr(legami, 'request', lambda port, *a: ep(*a) if port == 8123 else None)
    argv = ['legami.py', '--size', '4096', '--corpus', str(corpus)]
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(SystemExit):
        legami.main()
    monkeypatch.setattr(sys, 'argv', argv + ['--port', '8123'])
    legami.main()
    result = capsys.readouterr().out
    assert json.loads(result)['exact'] and 'private' not in result


def test_loopback_only(monkeypatch):
    class Redirect:
        status = 302

        def __init__(self, host, port, timeout):
            assert (host, port) == ('127.0.0.1', 8123)

        def request(self, method, path, body, headers):
            assert (method, path, body) == ('GET', '/v1/models', None)

        def getresponse(self):
            return self

        def close(self):
            pass

    monkeypatch.setattr(legami.http.client, 'HTTPConnection', Redirect)
    with pytest.raises(legami.ProbeError, match='302'):
        legami.request(8123, 'v1/models')
