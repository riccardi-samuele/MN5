"""Probe three distant records on an already running local MN5 server. One JSON receipt."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import random


MODEL = 'nemochonk-nano'
LIMIT = 4096
ORDERS = ('lrv', 'lvr', 'rlv', 'rvl', 'vlr', 'vrl')


class ProbeError(ValueError):
    """Fixed diagnostic safe to print without including server text."""


def request(port, route, payload=None):
    # No proxies or redirects, including on the GET that identifies the model.
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=600)
    try:
        body = None if payload is None else json.dumps(payload, separators=(',', ':')).encode()
        conn.request('GET' if body is None else 'POST', '/' + route, body,
                     {'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise ProbeError(f'HTTP {response.status} on /{route}')
        return json.load(response)
    finally:
        conn.close()


def records(seed):
    """Same records for each depth and permutation, including two equally populated decoys."""
    rng = random.Random(seed)
    labels = iter(rng.sample(range(100000, 1000000), 18))
    blocks = {kind: [] for kind in 'lrv'}
    answers = {}
    # Repeat revision numbers across references, with a different latest active one in each.
    revisions = sorted(rng.sample(range(10, 100), 4))
    for latest in rng.sample(range(1, 4), 3):
        key, ref = f'K{next(labels)}', f'R{next(labels)}'
        blocks['l'].append(f'MN5-L {key} {ref}')
        active = (rng.choice(revisions[:latest]), revisions[latest])
        for rev in revisions:
            state = 'ATTIVA' if rev in active else 'RITIRATA'
            value = f'V{next(labels)}'
            blocks['r'].append(f'MN5-R {ref} {rev} {state}')
            blocks['v'].append(f'MN5-V {ref} {rev} {value}')
            if rev == revisions[latest]:
                answers[key] = value
    for rows in blocks.values():
        rng.shuffle(rows)
    target = rng.choice(list(answers))
    question = (f'Per la chiave {target} trova il riferimento in MN5-L. Fra le righe MN5-R di quel '
                'riferimento scegli il numero di revisione più alto con stato ATTIVA. Cerca in '
                'MN5-V lo stesso riferimento e la stessa revisione. Rispondi solo con il valore '
                'finale, lettera V e sei cifre.')
    return blocks, question, answers[target]


def prompt(call, text, size, seed, order):
    def encode(content, special=False):
        return call('tokenize', dict(content=content, parse_special=special))['tokens']

    blocks, question, expected = records(seed)
    marker = 'MN5_PAYLOAD_HERE'
    rendered = call('apply-template', dict(model=MODEL, reasoning_effort='high',
                    messages=[dict(role='user', content=marker)]))['prompt']
    before, after = rendered.split(marker)
    head = encode(before, True) + encode('Archivio di codice e registri MN5:\n')
    tail = encode('\n\n' + question) + encode(after, True)
    ids = head.copy()
    end = size - len(tail)
    for start in range(0, len(text), 128000):
        if len(ids) >= end:
            break
        ids.extend(encode(text[start:start + 128000]))
    if len(ids) < end:
        raise ProbeError('Corpus too short')
    ids = ids[:end] + tail
    previous = len(head)
    for kind, percent in zip(order, (10, 45, 80), strict=True):
        pos = size * percent // 100
        block = encode('\n\n' + '\n'.join(blocks[kind]) + '\n\n')
        if pos < previous or pos + len(block) > end:
            raise ProbeError('Records overlap or cross the prompt envelope')
        previous = pos + len(block)
        ids[pos:previous] = block
    return ids, expected


def probe(call, text, size, seed, order):
    if not 4096 <= size <= 1040384 or order not in ORDERS:
        raise ProbeError('Use 4096 to 1040384 input tokens and a permutation of lrv')
    models = call('v1/models')['data']
    if not any(m['id'] == MODEL and m['max_model_len'] >= size + LIMIT for m in models):
        raise ProbeError('MN5 model unavailable or context too short for prompt plus 4096')
    ids, expected = prompt(call, text, size, seed, order)
    out = call('completion', dict(prompt=ids, n_predict=LIMIT, temperature=0, seed=42,
               cache_prompt=False, return_tokens=True, stream=False,
               response_fields=['tokens', 'tokens_predicted', 'tokens_cached', 'tokens_evaluated',
                                'truncated', 'timings', 'stop_type']))
    t, tokens, stop = out['timings'], out['tokens'], out['stop_type']
    if (out['truncated'] is not False or out['tokens_cached'] != 0 or t['cache_n'] != 0
            or not size == len(ids) == out['tokens_evaluated'] == t['prompt_n']):
        raise ProbeError('Truncated, cached or miscounted input')
    n = len(tokens)
    if (not 1 <= n <= LIMIT or n != out['tokens_predicted'] or n != t['predicted_n']
            or stop not in ('eos', 'limit')):
        raise ProbeError('Invalid generation counters or stop reason')
    # Tekken v15. Only detokenize the visible answer, never the leading reasoning.
    if tokens[:1] == [34]:
        tokens = tokens[tokens.index(35) + 1:] if 35 in tokens else []
    if tokens[-1:] == [2]:
        tokens = tokens[:-1]
    answer = ''
    if tokens and 34 not in tokens and 35 not in tokens:
        answer = call('detokenize', dict(tokens=tokens))['content'].strip()
    return dict(seed=seed, order=order, prompt=size, requested=LIMIT, generated=n, stop=stop,
                has_answer=bool(answer), exact=stop == 'eos' and answer == expected,
                input_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--size', type=int, required=True, help='Exact input token count')
    parser.add_argument('--seed', type=int, default=42, help='Record seed, generation is greedy')
    parser.add_argument('--order', choices=ORDERS, default='lrv')
    parser.add_argument('--corpus', type=Path, default=Path.home()/'.cache/mn5/corpus.txt')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('Invalid TCP port')

    def call(route, payload=None):
        return request(args.port, route, payload)

    try:
        row = probe(call, args.corpus.read_text(encoding='utf-8'), args.size, args.seed, args.order)
    except ProbeError as error:
        parser.error(str(error))
    except (OSError, http.client.HTTPException, KeyError, TypeError, AttributeError, ValueError):
        parser.error('Cannot read corpus or invalid response from local server')
    print(json.dumps(row))


if __name__ == '__main__':
    main()
