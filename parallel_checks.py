"""Probe tool isolation, queueing and disconnect recovery on an idle MN5 server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import secrets
import threading
import time
import urllib.request

from mn5 import PROFILE, request


def check(port):
    def call(route, payload=None):
        return request(port, route, payload, timeout=120)

    model = PROFILE['model']
    slots = call('slots')
    if not 1 <= len(slots) <= 4 or any(s['is_processing'] for s in slots):
        raise RuntimeError('Expected an idle MN5 server with up to four slots')
    clients = len(slots) + 1
    keys = [secrets.token_hex(6) for _ in range(clients)]
    ready = threading.Barrier(clients)

    def tool(i):
        # The model names a synthetic file. No filesystem tool is executed.
        path = f'file-{i}.txt'
        schema = dict(type='object', properties={'path': {'type': 'string'}}, required=['path'])
        definition = dict(type='function', function=dict(name='read_fixture',
                          description='Read one test file', parameters=schema))
        messages = [dict(role='user', content=f'Use read_fixture for {path} and return its exact contents.')]

        def chat():
            response = call('v1/chat/completions', dict(model=model, messages=messages,
                            temperature=0, reasoning_effort='low', thinking_budget=64,
                            max_tokens=512, tools=[definition]))
            return response['choices'][0]['message']

        ready.wait(timeout=10)
        reply = chat()
        invocation, = reply['tool_calls']
        fn = invocation['function']
        if not invocation['id'] or fn['name'] != 'read_fixture' or json.loads(fn['arguments']) != {'path': path}:
            raise RuntimeError('Incorrect tool call')
        time.sleep(1+i)
        messages.extend([reply, dict(role='tool', tool_call_id=invocation['id'], content=keys[i])])
        answer = chat()
        if keys[i] not in (answer.get('content') or '') or any(
                k in json.dumps(answer) for j, k in enumerate(keys) if i != j):
            raise RuntimeError('Incorrect or foreign tool result')

    with ThreadPoolExecutor(clients) as pool:
        list(pool.map(tool, range(clients)))
    print(f'{clients} tool exchanges on {len(slots)} slots passed', flush=True)

    def disconnect():
        body = dict(model=model, messages=[dict(role='user', content='Write 500 numbered lines of Python code')],
                    max_tokens=4096, stream=True, temperature=0)
        req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                                     data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=90) as response:
            for line in response:
                if not line.startswith(b'data:') or line[5:].strip() == b'[DONE]':
                    continue
                for c in json.loads(line[5:]).get('choices', []):
                    if c.get('delta', {}).get('content'):
                        return
        raise RuntimeError('No text to interrupt')

    def survivor():
        marker = secrets.token_hex(6)
        body = dict(model=model, messages=[dict(role='user', content=f'Respond with only {marker}')],
                    max_tokens=512, reasoning_effort='low', thinking_budget=64, temperature=0)
        if marker not in call('v1/chat/completions', body)['choices'][0]['message']['content']:
            raise RuntimeError('Missing marker in surviving request')

    with ThreadPoolExecutor(2) as pool:
        tasks = [pool.submit(disconnect), pool.submit(survivor)]
        for task in tasks:
            task.result()
    for _ in range(50):
        if not any(s['is_processing'] for s in call('slots')):
            break
        time.sleep(.2)
    else:
        raise RuntimeError('Slots still busy after disconnect')
    survivor()
    print('Disconnect, survivor and subsequent request passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('Invalid port')
    check(args.port)
