"""One bounded burst of parallel streaming requests against an idle local MN5 test server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import secrets
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import parallel
from mn5 import PROFILE, request
from research.prefissi import CORPUS, verified


def peak_visible(rows):
    """Count overlapping first-to-last text intervals, excluding zero-length intervals."""
    events = []
    for r in rows:
        if r['last'] > r['visible']:
            events.extend([(r['visible'], 1), (r['last'], -1)])
    peak = active = 0
    for _, delta in sorted(events):
        active += delta
        peak = max(active, peak)
    return peak


def burst(port, clients, limit, chars, shared, corpus):
    slots = request(port, 'slots', timeout=10)
    if not slots or any(s['is_processing'] for s in slots):
        raise ValueError('Expected an idle test server')
    if not any(m['id'] == PROFILE['model'] for m in request(port, 'v1/models', timeout=10)['data']):
        raise ValueError('Unexpected model')
    if len(corpus) < chars * (1 if shared else clients):
        raise ValueError('Corpus too short for the requested slices')
    markers = [secrets.token_hex(8) for _ in range(clients)]
    common = secrets.token_hex(8)
    barrier = threading.Barrier(clients, timeout=60)

    def run(i):
        start = 0 if shared else i * chars
        messages = []
        if chars:
            prefix = common if shared else secrets.token_hex(8)
            messages.append(dict(role='system', content='Snapshot ' + prefix + '\n' +
                                 corpus[start:start+chars]))
        messages.append(dict(role='user', content=(
            f'Start with exactly {markers[i]} on its own line. Then list 2000 distinct '
            'Python identifiers, numbered, one per line.')))
        body = dict(model=PROFILE['model'], messages=messages, temperature=0,
                    reasoning_effort='low', thinking_budget=64, max_tokens=limit,
                    stream=True, stream_options={'include_usage': True})
        try:
            row = parallel.stream(port, body, barrier.wait, threading.Event())
            text = row.pop('text')
            all_text = (text + row.pop('reasoning')).lower()
            foreign = any(key in all_text for j, key in enumerate(markers) if j != i)
            row.update(client=i, own=text.strip().splitlines()[:1] == [markers[i]], foreign=foreign,
                       full=row['generated'] == limit and row['stop'] == 'length')
            return row
        except Exception as exc:
            # Keep failures in the denominator, never log response bodies or retry a stream.
            barrier.abort()
            return dict(client=i, error=type(exc).__name__, status=getattr(exc, 'code', None))

    with ThreadPoolExecutor(clients) as pool:
        rows = list(pool.map(run, range(clients)))
    good = [r for r in rows if 'error' not in r]
    result = dict(slots=len(slots), clients=clients, chars=chars, shared=shared, limit=limit,
                  errors=clients-len(good), markers_ok=sum(r['own'] and not r['foreign'] for r in good),
                  full=sum(r['full'] for r in good), peak_visible=peak_visible(good), rows=rows)
    if good:
        start = min(r['start'] for r in good)
        for r in good:
            r['ttfv'] = r['visible'] - r['start']
            for key in ('start', 'first', 'end', 'visible', 'last'):
                r[key] -= start
        result['worst_gap_s'] = max(r['gap'] for r in good)
        result['worst_ttfv_s'] = max(r['ttfv'] for r in good)
    if len(good) == clients:
        wall = max(r['end'] for r in good)
        if not math.isfinite(wall) or wall <= 0:
            raise ValueError('Invalid wall time')
        result.update(wall_s=wall, tokens_per_second=sum(r['generated'] for r in good)/wall)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--clients', type=int, required=True)
    parser.add_argument('--tokens', type=int, default=512)
    parser.add_argument('--chars', type=int, default=0, help='CPython characters per client')
    parser.add_argument('--shared', action='store_true', help='Give every client the same snapshot')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.clients <= 64 or not 128 <= args.tokens <= 8192:
        parser.error('Use port 1..65535, clients 1..64, tokens 128..8192')
    if args.chars < 0 or (args.shared and not args.chars):
        parser.error('Expected nonnegative --chars, positive with --shared')
    corpus = ''
    if args.chars:
        corpus = verified(Path.home()/'.cache/mn5/corpus.txt', CORPUS)
    result = burst(args.port, args.clients, args.tokens, args.chars, args.shared, corpus)
    print(json.dumps(result, allow_nan=False))
    if result['markers_ok'] != args.clients or result['full'] != args.clients:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
