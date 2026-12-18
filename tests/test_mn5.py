import importlib.util
import json
from pathlib import Path
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'mn5.py'
spec = importlib.util.spec_from_file_location('nano', SCRIPT)
nano = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nano)


def result():
    return dict(stop_type='limit', tokens_cached=0, tokens_predicted=101, tokens_evaluated=3,
                truncated=False, tokens=[1]*101, content='secret',
                timings=dict(cache_n=0, prompt_n=3, predicted_n=101, prompt_ms=20,
                             predicted_ms=500, predicted_per_second=200, draft_n=80,
                             draft_n_accepted=60))


def test_measure():
    def call(route, payload):
        assert route == 'completion' and payload['cache_prompt'] is False
        return result()
    row = nano.measure(call, [2, 4, 6], 101, True)
    assert row['complete'] and row['tps'] == 200 and 'secret' not in str(row)
    short = nano.measure(call, [2, 4, 6], 4096, True)
    assert not short['complete']
    summary = nano.summarize([row, short, dict(row, decode_ms=1000, tps=100)])
    assert summary['aggregate'] == pytest.approx(200/1.5)
    assert summary['completed'] == 2 and summary['attempts'] == 3


@pytest.mark.parametrize('bad', [dict(cache_n=1), dict(prompt_n=1), dict(predicted_n=0),
                                 dict(predicted_ms=0), dict(predicted_ms=float('nan')),
                                 dict(predicted_per_second=202), dict(draft_n_accepted=81)])
def test_bad_data(bad):
    response = result()
    response['timings'].update(bad)
    with pytest.raises(ValueError):
        nano.measure(lambda *_: response, [2, 4, 6], 101, True)


def test_matrix(tmp_path, monkeypatch, capsys):
    for arm, (drafts, _) in nano.PROFILE['arms'].items():
        cmd = nano.command(tmp_path, arm, 12, 139264, 8888)
        assert cmd[cmd.index('--host')+1] == '127.0.0.1'
        assert cmd[cmd.index('--max-concurrency')+1] == '1'
        assert ('--draft-tokens' in cmd) == bool(drafts)
    monkeypatch.setattr(sys, 'argv', ['nano', 'plan', '--suite', 'long', '--runs', '3'])
    nano.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan['requests'] == 72
    assert [a[0] for a in plan['schedule']][:4] == ['plain', 'mtp2', 'mtp2', 'plain']
    sys.argv.extend(['--capacity', '131072'])
    with pytest.raises(SystemExit):
        nano.main()


def test_envelope():
    def call(route, data):
        if route == 'apply-template':
            return dict(prompt='<s>[INST]'+data['messages'][0]['content']+'[/INST]')
        return dict(tokens=list(data['content'].encode()))
    ids = nano.prompt(call, [65]*150000, 131072, 1)
    assert len(ids) == 131072
    assert bytes(ids).endswith((nano.QUESTIONS[1]+'[/INST]').encode())
    with pytest.raises(ValueError):
        nano.prompt(call, [65]*4, 131072, 1)


def test_real_process_lifecycle(tmp_path, monkeypatch):
    # Exercise HTTP, startup checks, private receipts and shutdown without model or GPU.
    binary = nano.binary(tmp_path)
    binary.parent.mkdir()
    binary.write_text('''#!/usr/bin/env python3
import sys, json, http.server
if '--version' in sys.argv:
    print('ninfer-serve 2026-12-18.13+03df1d0')
    exit()
class Server(http.server.BaseHTTPRequestHandler):
    def send(self,data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
    def do_GET(self):
        self.send(dict(data=[dict(id='nemochonk-nano',max_model_len=139264)]))
    def do_POST(self):
        x=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path=='/tokenize':
            self.send(dict(tokens=[1]*min(len(x['content']),150000)))
        elif self.path=='/apply-template':
            self.send(dict(prompt='[INST]MN5_PAYLOAD_HERE[/INST]'))
        elif self.path=='/completion':
            n=len(x['prompt'])
            self.send(dict(stop_type='limit',tokens_cached=0,tokens_predicted=128,
                tokens_evaluated=n,truncated=False,tokens=[1]*128,timings=dict(
                cache_n=0,prompt_n=n,predicted_n=128,prompt_ms=12,predicted_ms=635,
                predicted_per_second=200,draft_n=99,draft_n_accepted=75)))
        else:
            reply=dict(role='assistant',content='Orchid-5319')
            if len(x['messages'])==1:
                reply=dict(role='assistant',tool_calls=[dict(id='a',function=dict(
                    name='read_fixture',arguments=json.dumps(dict(path='demo.txt'))))])
            self.send(dict(choices=[dict(message=reply)]))
http.server.HTTPServer(('127.0.0.1',int(sys.argv[sys.argv.index('--port')+1])),Server).serve_forever()
''')
    binary.chmod(0o700)
    monkeypatch.setitem(nano.PROFILE, 'server_sha256', nano.hashlib.sha256(binary.read_bytes()).hexdigest())
    weights = tmp_path / nano.PROFILE['weights']
    weights.write_bytes(b'fake')
    monkeypatch.setitem(nano.PROFILE, 'sha256', nano.hashlib.sha256(b'fake').hexdigest())
    out = tmp_path / 'receipts'
    (tmp_path / 'corpus.txt').write_text('code ' * 2000)
    monkeypatch.setattr(sys, 'argv', ['nano', 'run', '--suite', 'smoke', '--root', str(tmp_path),
                                      '--output', str(out), '--arms', 'mtp2'])
    nano.main()
    records = [json.loads(line) for line in (out/'results.jsonl').read_text().splitlines()]
    assert records[1]['prompt'] == 4096 and records[2]['aggregate'] == 200
    assert records[3]['passed']
    with pytest.raises(FileExistsError):
        nano.main()


def test_sustained_requires_three_full_runs_and_matching_prompts(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import runpy
    report = runpy.run_path(str(SCRIPT.with_name('report.py')))['report']
    plan = dict(kind='plan', schedule=[['mtp2', 12, i] for i in range(3)],
                profile=nano.PROFILE, suite='long')
    rows = [dict(kind='request', arm='mtp2', workers=12, run=r, prompt=131072,
                 requested=4096, generated=4096, complete=True, decode_ms=20475,
                 case=i, tps=200, input_hash=str(i), output_hash='answer')
            for r in range(3) for i in range(6)]
    assert list(report([plan, *rows]))[1]['sustained_tps'] == [170, 200]
    assert not list(report([plan, *rows[:-1]]))[1]['sustained_tps']
    rows[0]['complete'] = False
    assert not list(report([plan, *rows]))[1]['sustained_tps']
    rows[0]['input_hash'] = 'other'
    with pytest.raises(ValueError):
        list(report([plan, *rows]))


def test_pilot_cannot_qualify_even_at_200_tps(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import runpy
    report = runpy.run_path(str(SCRIPT.with_name('report.py')))['report']
    plan = dict(kind='plan', schedule=[['mtp2', 12, i] for i in range(3)],
                profile=nano.PROFILE, suite='depth')
    rows = [dict(kind='request', arm='mtp2', workers=12, run=r, prompt=131072,
                 requested=4096, generated=4096, complete=True, decode_ms=20475,
                 case=i, tps=200, input_hash=str(i), output_hash='answer')
            for r in range(3) for i in nano.case_ids('depth', 131072, r)]
    assert len(rows) == 9
    result = list(report([plan, *rows]))[0]
    assert result['all_complete'] and result['sustained_tps'] == []


def test_wide_depths(monkeypatch, capsys):
    for suite, capacity in [('wide', 532480), ('256k', 270336), ('512k', 532480), ('1m', 1048576)]:
        monkeypatch.setattr(sys, 'argv', ['nano', 'plan', '--suite', suite, '--arms', 'mtp2'])
        nano.main()
        plan = json.loads(capsys.readouterr().out)
        assert plan['capacity'] == capacity
        assert plan['retrievals'] == len(nano.WIDE[suite])
        assert all(n+k < capacity for n, k in plan['cases'])


def test_retrieval_excludes_thinking_and_keeps_length():
    import re
    def call(route, payload):
        if route == 'apply-template':
            return dict(prompt='[INST]MN5_PAYLOAD_HERE[/INST]')
        if route == 'tokenize':
            return dict(tokens=list(payload['content'].encode()))
        if route == 'detokenize':
            return dict(content=bytes(payload['tokens']).decode())
        text = bytes(payload['prompt']).decode()
        assert len(text) == 262144
        values = re.findall(r'MN5_CHECK [A-Z]+ = ([a-f0-9]+)', text)
        assert len(values) == 3
        assert [round(text.index(v)/len(text)*100) for v in values] == [5, 50, 95]
        return dict(tokens=list((values[0]+'[/THINK]'+' '.join(values[1:])).encode()), tokens_cached=0,
                    truncated=False, tokens_evaluated=len(text), tokens_predicted=55,
                    stop_type='eos', timings=dict(cache_n=0, prompt_n=len(text), prompt_ms=1200))
    probe = nano.retrieval(call, [65]*262144, 262144, 0)
    assert not probe['exact'] and probe['hits'] == [False, True, True]


def test_retrieval_only_plan(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['nano', 'plan', '--suite', '1m', '--arms', 'mtp2',
                                      '--retrieval-only'])
    nano.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan['requests'] == 0 and plan['retrievals'] == 1
    sys.argv[3] = 'smoke'
    with pytest.raises(SystemExit):
        nano.main()


def test_default_nano_profile(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['nano', 'plan'])
    nano.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan['schedule'] == [['mtp2', 12, 0]]
    assert plan['cases'] == [[262144, 4096]]
    assert plan['capacity'] == 262144 + 8192
    assert plan['requests'] == 3 and plan['retrievals'] == 1


def test_serve_exact_profile_and_integrity(tmp_path, monkeypatch):
    weights = tmp_path / nano.PROFILE['weights']
    weights.write_bytes(b'fixture')
    monkeypatch.setitem(nano.PROFILE, 'sha256', nano.hashlib.sha256(b'fixture').hexdigest())
    monkeypatch.setattr(nano, 'verify_build', lambda root: None)
    invoked = []
    monkeypatch.setattr(nano.os, 'execve', lambda exe, cmd, env: invoked.append((exe, cmd, env)))
    monkeypatch.setattr(sys, 'argv', ['mn5', 'serve', '--root', str(tmp_path), '--port', '9000'])
    nano.main()
    exe, cmd, env = invoked[0]
    assert cmd == nano.command(tmp_path, 'mtp2', 12, 270336, 9000) + [
        '--default-thinking-budget', '5056', '--thinking-answer-reserve', '3072',
        '--reasoning-loop', 'conclude']
    assert exe == cmd[0] and env['CUDA_VISIBLE_DEVICES'] == '0'
    weights.write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='SHA-256'):
        nano.main()
    sys.argv[-1] = '65536'
    with pytest.raises(SystemExit):
        nano.main()
    assert len(invoked) == 1


@pytest.mark.parametrize('tokens,count,answer', [
    ([34] + [55]*100, 100, False),
    ([34] + [55]*99 + [35], 99, False),
    ([34, 55, 35] + [56]*98, 1, True),
    ([56]*101, 0, True),
])
def test_decode_accounting(tokens, count, answer):
    def call(route, payload):
        if route == 'detokenize':
            assert 55 not in payload['tokens']
            return {'content': 'answer' if 56 in payload['tokens'] else ''}
        return dict(result(), tokens=tokens)
    row = nano.measure(call, [2, 4, 6], 101, True)
    assert row['thinking_tokens'] == count
    assert row['has_answer'] is answer
    assert nano.summarize([row])['without_answer'] == int(not answer)
    assert 'without_answer' not in nano.summarize([dict(complete=False)])
