from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import subprocess
import threading
from argparse import Namespace

import mn5


def test_chat_client(tmp_path):
    messages = []
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == '/slots':
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'[{"is_processing":true},{"is_processing":false}]')
                return
            assert self.path == '/v1/models'
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"nemochonk-nano","max_model_len":270336}]}')

        def do_POST(self):
            assert self.path == '/v1/chat/completions'
            data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert data['stream'] and data['model'] == 'nemochonk-nano'
            requests.append(data)
            messages.append(data['messages'])
            self.send_response(200)
            self.end_headers()
            for delta in [dict(reasoning_content='private'), dict(content='hel'), dict(content='lo')]:
                self.wfile.write(b'data: ' + json.dumps(dict(choices=[dict(delta=delta)])).encode() + b'\n\n')
            self.wfile.write(b'data: {"choices":[{"finish_reason":"stop","delta":{}}]}\n\ndata: [DONE]\n\n')

    with HTTPServer(('127.0.0.1', 0), Handler) as http:
        server = threading.Thread(target=http.serve_forever, daemon=True)
        server.start()
        def run(*options, text=''):
            return subprocess.run([mn5.HERE/'mn5', '--port', str(http.server_port), *options],
                                  cwd=tmp_path, input=text, capture_output=True, text=True, timeout=5)
        try:
            status = run('--status').stdout
            assert '270,336' in status and '1/2 slots busy' in status
            assert run('-p', 'one').stdout == 'hello\n'
            assert run(text='a\nb\n/clear\nc\n/exit\n').returncode == 0
            assert [len(m) for m in messages] == [1, 1, 3, 1]
            assert messages[2][1] == dict(role='assistant', content='hello')
            assert 'thinking_budget' not in requests[0]
            assert run('-p', 'one', '--thinking-budget', '256').returncode == 0
            assert requests[-1]['thinking_budget'] == 256
            for budget in ('0', '-1', '4096'):
                assert run('-p', 'one', '--thinking-budget', budget).returncode == 2
        finally:
            http.shutdown()
            server.join()


def test_server_prepares_once(monkeypatch, tmp_path):
    calls = []
    args = Namespace(root=tmp_path, action='serve', port=9000, native=False)
    def install(root, with_weights):
        calls.append(with_weights)
        exe = mn5.binary(root)
        exe.parent.mkdir()
        exe.touch()
        (root/mn5.PROFILE['weights']).touch()
    monkeypatch.setattr(mn5.shutil, 'which', lambda _: 'nvidia-smi')
    monkeypatch.setattr(mn5.subprocess, 'run', lambda *a, **k: Namespace(stdout='GPU 0: RTX 5090'))
    monkeypatch.setattr(mn5, 'install', install)
    monkeypatch.setattr(mn5, 'verify_build', lambda root: calls.append('runtime'))
    monkeypatch.setattr(mn5, 'check', lambda *_: calls.append('weights'))
    monkeypatch.setattr(mn5.os, 'execve', lambda exe, cmd, env: calls.append(cmd[cmd.index('--port')+1]))
    for _ in range(2):
        mn5.serve(args, prepare=True)
    assert calls == [True, '9000', 'runtime', 'weights', '9000']


def test_parallel_profiles(tmp_path):
    import pytest
    for sessions in (1, 2, 4):
        args = Namespace(root=tmp_path, action='serve', capacity=270336, native=False, sessions=sessions)
        for arm in ('plain', 'mtp1', 'mtp2'):
            cmd, env = mn5.launch_config(args, arm, 12, 8080)
            assert cmd[cmd.index('--max-concurrency')+1] == str(sessions)
            assert cmd[cmd.index('--max-context')+1] == '270336'
            assert cmd[cmd.index('--spec')+1] == ('none' if arm == 'plain' else 'mtp')
            assert 'MN5_CAPTURE' not in env
    with pytest.raises(ValueError):
        mn5.command(tmp_path, 'plain', 12, 270336, 8080, 0)
    assert subprocess.run([mn5.HERE/'mn5-server', '--sessions', '0'], capture_output=True).returncode == 2
