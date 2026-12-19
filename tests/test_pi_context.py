"""Offline Pi integration using a loopback OpenAI fixture, no model credentials."""
import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pi_profile import install_extension, profile


def test_install(tmp_path):
    link = install_extension(tmp_path)
    assert link.is_symlink() and link.is_file()
    assert install_extension(tmp_path) == link
    link.unlink()
    link.write_text('custom')
    with pytest.raises(FileExistsError):
        install_extension(tmp_path)
    assert link.read_text() == 'custom'


@pytest.mark.skipif(not os.getenv('PI_TEST_BIN'), reason='Set PI_TEST_BIN to the Pi CLI')
@pytest.mark.parametrize('reason', ['length', 'stop', 'overflow'])
def test_pi_compaction(tmp_path, reason):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers['content-length'])))
            calls.append(data['messages'])
            first = len(calls) == 2
            if first and reason == 'overflow':
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"maximum context length exceeded"}}')
                return
            reply = 'abc ' * 5000 if len(calls) == 1 else 'OK' if not first else ('done' if reason == 'stop' else '')
            usage = dict(prompt_tokens=268345 if first else 120, completion_tokens=1)
            usage['total_tokens'] = sum(usage.values())
            chunk = dict(id='test', model=data['model'], created=1,
                         object='chat.completion.chunk', usage=usage,
                         choices=[dict(index=0, finish_reason=reason if first else 'stop',
                                       delta=dict(role='assistant', content=reply))])
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            self.wfile.write(f'data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n'.encode())

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        agent = tmp_path / 'agent'
        install_extension(agent)
        (agent / 'models.json').write_text(json.dumps(profile(server.server_port)))
        (agent / 'settings.json').write_text(json.dumps({
            'compaction': {'enabled': True, 'keepRecentTokens': 1000, 'reserveTokens': 16384},
        }))
        try:
            for flags in [[], ['--continue']]:
                proc = subprocess.run(
                    [os.environ['PI_TEST_BIN'], '--provider', 'mn5', '--model', 'nemochonk-nano', '--no-tools',
                     *flags, '-p', 'Test'],
                    cwd=tmp_path, env=dict(os.environ, PI_CODING_AGENT_DIR=str(agent),
                                          PI_SKIP_VERSION_CHECK='1'),
                    capture_output=True, text=True, timeout=30)
                assert proc.returncode == 0, proc.stderr[-500:]
        finally:
            server.shutdown()
    assert len(calls) == (3 if reason == 'stop' else 4), (
        [str(c[-1])[-100:] for c in calls], proc.stderr[-500:], proc.stdout[-700:])
    if reason == 'overflow':
        assert 'Continue the existing task' not in str(calls[-1])
    if reason == 'length':
        assert 'Continue the existing task' in str(calls[-1][-1])
        assert 'OK' in proc.stdout
