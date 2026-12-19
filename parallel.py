"""Measure synthetic conversations against a running loopback MN5 server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import secrets
from pathlib import Path
import threading
import time
import urllib.request

from mn5 import PROFILE, prompt, request, retrieval


def stream(port, body, ready, first_visible):
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                                 data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    ready()
    start = time.monotonic()
    stamps, parts, reasoning = [], [], []
    usage = finish = first = None
    with opener.open(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b'data:'):
                continue
            raw = line[5:].strip()
            if raw == b'[DONE]':
                break
            event = json.loads(raw)
            if 'error' in event:
                raise RuntimeError(event['error'])
            usage = event.get('usage') or usage
            for choice in event.get('choices', []):
                delta = choice.get('delta', {})
                now = time.monotonic()
                if delta.get('reasoning_content') or delta.get('content'):
                    first = first or now
                if delta.get('reasoning_content'):
                    reasoning.append(delta['reasoning_content'])
                if delta.get('content'):
                    parts.append(delta['content'])
                    stamps.append(now)
                    first_visible.set()
                finish = choice.get('finish_reason') or finish
        else:
            raise RuntimeError('Stream ended without DONE')
    if not stamps or not usage or finish not in ('length', 'stop'):
        raise RuntimeError('Missing visible response, usage or finish reason')
    return dict(start=start, end=time.monotonic(), first=first, visible=stamps[0], last=stamps[-1],
                gap=max((b-a for a, b in zip(stamps, stamps[1:])), default=0),
                text=''.join(parts), reasoning=''.join(reasoning), stop=finish,
                prompt=usage['prompt_tokens'], generated=usage['completion_tokens'],
                cached=usage.get('prompt_tokens_details', {}).get('cached_tokens'))


def pair(port, padding=0, limit=512, prefix=0, delay=0):
    markers = [secrets.token_hex(6) for _ in range(2)]
    seen = threading.Event()
    barrier = threading.Barrier(2)
    shared = secrets.token_hex(6) + '\n' + ' shared code sample.' * prefix
    def run(i):
        messages = []
        if prefix:
            messages.append(dict(role='system', content=shared))
        text = f'Identifier {markers[i]}.\n' + ' blue green red.' * (padding if i else 0)
        text += (f'\nStart your answer with exactly {markers[i]} on its own line, then '
                 'list 300 distinct Python variable names, numbered, one per line.')
        messages.append(dict(role='user', content=text))
        body = dict(model=PROFILE['model'], messages=messages, temperature=0,
                    reasoning_effort='low', thinking_budget=64, max_tokens=limit,
                    stream=True, stream_options={'include_usage': True})
        def ready():
            barrier.wait(timeout=30)
            if delay and i:
                time.sleep(delay)
            if padding and i and not seen.wait(timeout=60):
                raise TimeoutError('First stream produced no visible text')
        row = stream(port, body, ready, seen)
        answer, reasoning = row.pop('text'), row.pop('reasoning')
        row['isolated'] = (answer.strip().startswith(markers[i])
                           and markers[1-i] not in answer + reasoning)
        return row
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(run, range(2)))
    start = min(r['start'] for r in rows)
    wall = max(r['end'] for r in rows) - start
    overlap = max(0, min(r['last'] for r in rows) - max(r['visible'] for r in rows))
    for row in rows:
        row['ttft'] = row['first'] - row['start']
        row['ttfv'] = row['visible'] - row['start']
        for key in ('start', 'end', 'first', 'visible', 'last'):
            row[key] -= start
    return dict(rows=rows, wall=wall, visible_overlap=overlap,
                generated_per_wall_second=sum(r['generated'] for r in rows)/wall)


def deep_requests(port, path, size=262144, sustain=False, limit=4096, clients=2):
    """Use disjoint slices of the public corpus for active clients."""
    data = path.read_text(encoding='utf-8')
    corpus = []
    barrier = threading.Barrier(clients)
    def call(route, payload):
        if route == 'completion' and not sustain:
            barrier.wait(timeout=60)
        return request(port, route, payload)
    for start in range(0, len(data), 128000):
        corpus.extend(call('tokenize', dict(content=data[start:start+128000], parse_special=False))['tokens'])
        if len(corpus) >= size * clients:
            break
    if len(corpus) < size * clients:
        raise ValueError('Insufficient disjoint corpus slices')
    if sustain:
        return sustained(port, corpus, size, limit, clients)
    seed = secrets.randbits(48)
    def run(i):
        return retrieval(call, corpus[i*size:(i+1)*size], size, seed+i, limit=limit)
    with ThreadPoolExecutor(clients) as pool:
        started = time.monotonic()
        tasks = [pool.submit(run, i) for i in range(clients)]
        peak = 0
        while not all(t.done() for t in tasks):
            slots = request(port, 'slots')
            peak = max(peak, sum(s['is_processing'] for s in slots))
            time.sleep(.5)
        rows = [t.result() for t in tasks]
    return dict(case='retrieval', rows=rows, peak_active=peak, wall=time.monotonic()-started, seed=seed)


def sustained(port, corpus, size, limit=4096, clients=2):
    """Prime independent prompts then time synchronized requests, checking real reuse."""
    def call(route, payload):
        return request(port, route, payload)
    ids = [prompt(call, corpus[i*size:(i+1)*size], size, (3, 4, 0, 1)[i]) for i in range(clients)]
    def complete(i, limit):
        result = call('completion', dict(prompt=ids[i], n_predict=limit, temperature=0,
                                        seed=42, stream=False, cache_prompt=True))
        t = result['timings']
        if (result['truncated'] or t['prompt_n'] + t['cache_n'] != size or
                result['tokens_predicted'] != t['predicted_n']):
            raise RuntimeError('Invalid context or token counts')
        return dict(prompt=size, cached=t['cache_n'], generated=t['predicted_n'],
                    decode_ms=t['predicted_ms'], tps=t['predicted_per_second'],
                    accepted=t.get('draft_n_accepted'), proposed=t.get('draft_n'),
                    stop=result['stop_type'])
    primed = [complete(i, 2) for i in range(clients)]
    barrier = threading.Barrier(clients)
    def run(i):
        barrier.wait(timeout=30)
        start = time.monotonic()
        result = complete(i, limit)
        return dict(result, start=start, end=time.monotonic())
    with ThreadPoolExecutor(clients) as pool:
        rows = list(pool.map(run, range(clients)))
    start = min(r['start'] for r in rows)
    for r in rows:
        r['start'] -= start
        r['end'] -= start
    wall = max(r['end'] for r in rows)
    return dict(case='sustained', requested=limit, primed=primed, rows=rows, wall=wall,
                generated_per_wall_second=sum(r['generated'] for r in rows)/wall)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--runs', type=int, default=1, choices=range(1, 31))
    parser.add_argument('--tokens', type=int, help='Per client, default 512 or 4096 with --deep')
    parser.add_argument('--clients', type=int, choices=(2, 4), default=2, help='Deep test clients')
    parser.add_argument('--deep', type=Path, metavar='CORPUS', help='Run only 256K retrieval tests')
    parser.add_argument('--sustain', action='store_true', help='With --deep, prime and decode long prompts')
    parser.add_argument('--fork-delay', type=float, metavar='SECONDS',
                        help='Run only the shared prefix case, staggering B by 0 to 30 seconds')
    args = parser.parse_args()
    if args.clients != 2 and not args.deep:
        parser.error('--clients 4 requires --deep')
    if args.fork_delay is not None and (args.deep or not 0 <= args.fork_delay <= 30):
        parser.error('Choose a valid --fork-delay without --deep')
    if args.sustain and not args.deep:
        parser.error('--sustain needs --deep CORPUS')
    if args.tokens is None:
        args.tokens = 4096 if args.deep else 512
    if not 1 <= args.port <= 65535 or not 128 <= args.tokens <= 8192:
        parser.error('Invalid port or token count')
    slots = request(args.port, 'slots')
    if not slots or any(s['is_processing'] for s in slots):
        parser.error('Run on an idle server')
    for run in range(args.runs):
        if args.deep:
            result = deep_requests(args.port, args.deep, sustain=args.sustain,
                                   limit=args.tokens, clients=args.clients)
            print(json.dumps(dict(run=run, sessions=len(slots), **result)), flush=True)
            if args.sustain:
                if any(r['generated'] != args.tokens or r['cached'] < 0.9*r['prompt'] for r in result['rows']):
                    raise SystemExit('Early stop or insufficient cache reuse')
            elif not all(row['exact'] for row in result['rows']):
                raise SystemExit('Exact retrieval failed')
            continue
        for case, padding, prefix in [('short', 0, 0), ('mixed', 8192, 0), ('fork', 0, 8192)]:
            if args.fork_delay is not None and case != 'fork':
                continue
            result = pair(args.port, padding, args.tokens, prefix, args.fork_delay or 0)
            if args.fork_delay is not None:
                result['delay'] = args.fork_delay
            print(json.dumps(dict(run=run, sessions=len(slots), case=case, **result)), flush=True)
            if not all(r['isolated'] for r in result['rows']):
                raise SystemExit('Marker validation failed')


if __name__ == '__main__':
    main()
