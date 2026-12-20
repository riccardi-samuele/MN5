"""Observe Pi's outgoing effort on loopback with two disposable profiles. No model needed."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi_profile import install_extension, profile

LEVELS = ('low', 'medium', 'high', 'xhigh', 'max')
THREE = {'off': None, 'minimal': None, 'medium': None, 'xhigh': None, 'max': 'max'}


class Fixture(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['content-length'])))
        self.server.calls.append((body.get('reasoning_effort', 'absent'), body.get('max_tokens'),
                                  len(body.get('tools', [])), 'enable_thinking' in body,
                                  'chat_template_kwargs' in body))
        chunk = dict(id='test', model=body['model'], created=1, object='chat.completion.chunk',
                     choices=[dict(index=0, finish_reason='stop',
                                   delta=dict(role='assistant', content='OK'))])
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        self.wfile.write(f'data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n'.encode())


def observe(server, work, mapped, matrix=False, tools=False):
    agent = work / ('mapped' if mapped else 'current')
    install_extension(agent)
    config = profile(server.server_port)
    model, = config['providers']['mn5']['models']
    if mapped:
        model['thinkingLevelMap'] = THREE if matrix else {'xhigh': 'max', 'max': 'max'}
    (agent / 'models.json').write_text(json.dumps(config))
    env = dict(os.environ, HOME=str(work), PI_CODING_AGENT_DIR=str(agent), PI_SKIP_VERSION_CHECK='1',
               NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')
    flags = [] if tools else ['--no-tools']
    for level in (('off', 'minimal', *LEVELS) if matrix else LEVELS):
        server.calls = []
        subprocess.run(['pi', '--offline', '--no-context-files', '--no-skills',
                        '--provider', 'mn5', '--model', model['id'], *flags,
                        '--no-session', '--thinking', level, '-p', 'Test'], cwd=work, env=env,
                       stdout=subprocess.DEVNULL, check=True, timeout=30)
        (effort, limit, *details), = server.calls
        print(agent.name, level, effort, limit, *(details if matrix else []), sep=',', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', action='store_true',
                        help='Compare seven settings with and without tools against a three-level map')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work, ThreadingHTTPServer(('127.0.0.1', 0), Fixture) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            extra = ',tools,has_enable_thinking,has_chat_template_kwargs' if args.matrix else ''
            print('profile,requested,reasoning_effort,max_tokens' + extra)
            for enabled in ([False, True] if args.matrix else [False]):
                for mapped in (False, True):
                    observe(server, Path(work), mapped, args.matrix, enabled)
        finally:
            server.shutdown()
            worker.join()
