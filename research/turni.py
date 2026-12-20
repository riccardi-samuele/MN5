"""Pi read-only loopback experiment. Only --port replays prompts on a local GPU server."""
import argparse
from copy import deepcopy
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pi_profile
from research.legami import MODEL, request
from research.prefissi import CORPUS, tokenizer, verified

POLICIES = ('current', 'episodic', 'protected', 'full')
SYSTEM = 'Esamina il codice.'
TASK = 'Leggi tutti i file.'
REASON = 'Leggo i file.'


class Reader(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['content-length'])))
        first = len(self.server.calls) * self.server.pack
        self.server.calls.append(body)
        more = first < self.server.count
        delta = dict(role='assistant')
        if more:
            delta.update(reasoning_content=REASON, tool_calls=[
                dict(id=f'call{j:05}', index=j-first, type='function', function=dict(
                    name='read', arguments=json.dumps(dict(path=f'f{j}.txt'))))
                for j in range(first, first+self.server.pack)])
        else:
            delta['content'] = 'OK'
        chunk = dict(id='test', model=MODEL, created=1, object='chat.completion.chunk',
                     choices=[dict(index=0, finish_reason='tool_calls' if more else 'stop', delta=delta)])
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        self.wfile.write(f'data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n'.encode())


def capture(blocks, pack, pi='pi'):
    if pack < 1 or not blocks or len(blocks) % pack:
        raise ValueError('Expected complete batches')
    with tempfile.TemporaryDirectory() as work, HTTPServer(('127.0.0.1', 0), Reader) as server:
        server.calls, server.pack, server.count = [], pack, len(blocks)
        agent = Path(work) / 'agent'
        ext = pi_profile.install_extension(agent)
        (agent / 'models.json').write_text(json.dumps(pi_profile.profile(server.server_port)))
        for j, chunk in enumerate(blocks):
            (Path(work) / f'f{j}.txt').write_text(chunk, encoding='utf-8')
        env = dict(os.environ, HOME=work, PI_CODING_AGENT_DIR=str(agent),
                   NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            subprocess.run([pi, '--offline', '--no-context-files', '--no-skills',
                            '--no-prompt-templates', '--no-extensions', '-e', str(ext),
                            '--provider', 'mn5', '--model', MODEL, '--no-session', '--tools', 'read',
                            '--system-prompt', SYSTEM, '--thinking', 'high', '-p', TASK],
                           cwd=work, env=env, check=True, stdout=subprocess.DEVNULL, timeout=120)
        finally:
            server.shutdown()
            worker.join()
        if len(server.calls) != 1 + len(blocks)//pack:
            raise ValueError('Unexpected number of HTTP requests')
        for i, body in enumerate(server.calls):
            header = body['messages'][0]
            if (header['role'] != 'system' or header['content'] !=
                    f'{SYSTEM}\nCurrent working directory: {work}'):
                raise ValueError('Unexpected system prompt')
            header['content'] = SYSTEM + '\nCurrent working directory: /tmp/mn5'
            if (body.get('reasoning_effort') != 'high' or body['model'] != MODEL
                    or len(body['tools']) != 1 or body['tools'][0]['function']['name'] != 'read'
                    or body['messages'][1] != dict(role='user', content=[dict(type='text', text=TASK)])):
                raise ValueError('Unexpected Pi payload')
            check_history(body['messages'][2:], i, pack, blocks)
        return server.calls


def check_history(messages, turns, pack, blocks):
    if len(messages) != turns * (pack + 1):
        raise ValueError('Wrong number of messages')
    for t in range(turns):
        start = t*(pack+1)
        assistant = messages[start]
        if (assistant['role'] != 'assistant' or assistant.get('content')
                or assistant.get('reasoning_content') != REASON or len(assistant['tool_calls']) != pack):
            raise ValueError('Unexpected assistant or reasoning')
        for j, call in enumerate(assistant['tool_calls']):
            result = messages[start+j+1]
            n = t*pack+j
            if (call['id'] != f'call{n:05}' or call['function']['name'] != 'read'
                    or json.loads(call['function']['arguments']) != dict(path=f'f{n}.txt')
                    or result['role'] != 'tool' or result['tool_call_id'] != call['id']):
                raise ValueError('Unexpected pairing or order')
            text = result['content']
            if text != blocks[n] and '[MN5 shortened ' not in text:
                raise ValueError('Read tool changed or truncated source before compaction')


def variants(calls, policy, blocks, pack):
    """Apply alternative compaction after a whole batch. Keep the emitted payload immutable."""
    if policy not in POLICIES:
        raise ValueError('Unknown policy')
    stable = []
    for i, original in enumerate(calls):
        body = deepcopy(original)
        results = [m for m in body['messages'] if m['role'] == 'tool']
        if i:
            stable.extend(blocks[(i-1)*pack:i*pack])
        if policy == 'current' or (policy in ('episodic', 'protected') and
                                   sum(len(s.encode('utf-16-le')) for s in stable) > 2*384000):
            stable = [m['content'] for m in results]
            if policy == 'protected':
                stable[-pack:] = blocks[(i-1)*pack:i*pack]
        for msg, saved in zip(results, stable, strict=True):
            msg['content'] = saved
        yield body


def pieces(body):
    """Subset of NInfer 03df1d0 mistral5.jinja for this fixture only. Integers are controls."""
    def dump(data):
        return json.dumps(data, ensure_ascii=False)

    system, user, *history = body['messages']
    yield from (1, 17, system['content'], 18, 5, dump(body['tools']), 6, 36,
                dump({'reasoning_effort': body['reasoning_effort']}), 37,
                3, user['content'][0]['text'], 4)
    for msg in history:
        if msg['role'] == 'assistant':
            yield from (34, msg['reasoning_content'], 35)
            for call in msg['tool_calls']:
                yield from (9, 'read', 32, dump(json.loads(call['function']['arguments'])))
            yield 2
        else:
            yield from (7, msg['content'], 8)


def compare(previous, current):
    """Common token count and cost with only the preceding prompt's last state retained."""
    common = next((i for i, (a, b) in enumerate(zip(previous, current)) if a != b),
                  min(len(previous), len(current)))
    common = min(common, len(current)-1)
    return common, len(current) - (len(previous) if common == len(previous) else 0)


def check_template(binary, bodies):
    rows = (json.dumps([body, list(pieces(body))], ensure_ascii=False) for body in bodies)
    count = subprocess.check_output([binary], text=True, input='\n'.join(rows)+'\n')
    if int(count) != len(bodies):
        raise ValueError('Incomplete template comparison')


def study(bodies, encode, blocks, pack):
    previous = []
    peak = total = new_only = anchor = intact = rewrites = 0
    for i, body in enumerate(bodies):
        ids = []
        for p in pieces(body):
            if isinstance(p, int):
                ids.append(p)
            else:
                ids.extend(encode(p))
        match, cost = compare(previous, ids)
        total += len(ids)
        peak = max(peak, len(ids))
        new_only += len(ids)-match
        anchor += cost
        rewrites += match < len(previous)
        if i:
            new = [m['content'] for m in body['messages'][-pack:]]
            intact += sum(a == b for a, b in zip(new, blocks[(i-1)*pack:i*pack], strict=True))
        previous = ids
    return dict(calls=len(bodies), changed=rewrites, intact=intact, peak=peak,
                cold=total, previous_anchor=anchor, common_prefix=new_only)


def replay(port, bodies):
    """Fixed history, one sampled token per request. Never pass model output to Pi."""
    if MODEL not in [m['id'] for m in request(port, 'v1/models')['data']]:
        raise ValueError('Unexpected model')
    slots = request(port, 'slots')
    if not slots or any(s['is_processing'] for s in slots):
        raise ValueError('Expected an idle test server')
    for step, body in enumerate(bodies):
        query = dict(model=MODEL, messages=body['messages'], tools=body['tools'],
                     reasoning_effort='high', temperature=0, stream=False, max_tokens=1)
        start = time.monotonic()
        result = request(port, 'v1/chat/completions', query)
        seconds = time.monotonic() - start
        usage = result['usage']
        cached = usage['prompt_tokens_details']['cached_tokens']
        total = usage['prompt_tokens']
        if not 0 <= cached < total or usage['completion_tokens'] != 1:
            raise ValueError('Unexpected token accounting')
        print(json.dumps(dict(step=step, prompt=total, cached=cached, fresh=total-cached,
                              elapsed_s=seconds)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tekken', type=Path)
    parser.add_argument('--corpus', type=Path, default=Path.home()/'.cache/mn5/corpus.txt')
    parser.add_argument('--pack', type=int, choices=[1, 2, 3, 4, 6, 8])
    parser.add_argument('--policy', choices=POLICIES)
    parser.add_argument('--parts', type=int, nargs='+', choices=range(10), default=[0],
                        help='Disjoint sections of the public corpus, each 24 x 24000 characters')
    parser.add_argument('--check-template', help='Path to compiled template.cpp, run from NInfer root')
    parser.add_argument('--port', type=int, help='Also send one selected history to an idle local MN5')
    args = parser.parse_args()
    if args.port is not None and (not 1 <= args.port <= 65535 or not args.pack or not args.policy
                                  or len(args.parts) != 1):
        parser.error('Choose one section, --pack, --policy and a valid port for GPU replay')
    encode = lru_cache(maxsize=256)(tokenizer(args.tekken))
    text = verified(args.corpus, CORPUS)
    for part in args.parts:
        blocks = [text[i*24000:(i+1)*24000] for i in range(part*24, (part+1)*24)]
        for pack in ([args.pack] if args.pack else [1, 2, 3, 4, 6, 8]):
            calls = capture(blocks, pack)
            for policy in ([args.policy] if args.policy else POLICIES):
                bodies = list(variants(calls, policy, blocks, pack))
                if args.check_template:
                    check_template(args.check_template, bodies)
                result = study(bodies, encode, blocks, pack)
                print(json.dumps(dict(part=part, pack=pack, policy=policy, **result)), flush=True)
                if args.port:
                    replay(args.port, bodies)


if __name__ == '__main__':
    main()
