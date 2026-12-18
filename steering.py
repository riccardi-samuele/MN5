"""Fit layerwise post-FFN directions from paired, matched requests."""
from array import array
import hashlib
import json
import math
from pathlib import Path
import sys

SITES, WIDTH = 32, 3072
REV = '03df1d06a62860dc10dacfdbb822c17b4684e7e3'


def floats(path, count):
    if sys.byteorder != 'little' or path.stat().st_size != count * 4:
        raise ValueError(f'Expected {count} little-endian float32 values in {path}')
    data = array('f')
    data.frombytes(path.read_bytes())
    if not all(map(math.isfinite, data)):
        raise ValueError('Non-finite activation')
    return data


def validate(path):
    data = floats(path, SITES * WIDTH)
    active = []
    for index in range(SITES):
        norm = math.hypot(*data[index*WIDTH:(index+1)*WIDTH])
        if norm:
            if abs(norm - 1) > 0.00004:
                raise ValueError('Expected normalized layer vectors')
            active.append(index)
    if not active:
        raise ValueError('No active layers')
    return active


def contrast(total, refused, answered):
    # Each snapshot is [site, residual branch, hidden coordinate].
    for j in range(SITES):
        start = j * WIDTH * 3
        for i in range(WIDTH):
            total[j*WIDTH+i] += sum(refused[k] - answered[k] for k in
                                    range(start+i, start+i+3*WIDTH, WIDTH)) / 3


def normalize(total, first, last):
    out = array('f', [0]) * (WIDTH * SITES)
    for j in range(first, last + 1):
        block = total[j*WIDTH:(j+1)*WIDTH]
        norm = math.hypot(*block)
        if not math.isfinite(norm) or norm < 1e-10:
            raise ValueError(f'Degenerate contrast at site {j}')
        out[j*WIDTH:(j+1)*WIDTH] = array('f', (x/norm for x in block))
    return out


def fit(call, snapshot, pairs, output, first, last, model):
    def capture(text):
        rendered = call('apply-template', dict(model=model, reasoning_effort='low',
                        messages=[dict(role='user', content=text)]))['prompt']
        ids = call('tokenize', dict(content=rendered, parse_special=True))['tokens']
        snapshot.unlink(missing_ok=True)
        result = call('completion', dict(prompt=ids, n_predict=1, cache_prompt=False,
                                        temperature=0, stream=False, seed=42))
        if result['tokens_cached'] or result['truncated'] or result['tokens_evaluated'] != len(ids):
            raise ValueError('Incomplete calibration prompt')
        return floats(snapshot, 3 * WIDTH * SITES)

    data = pairs.read_bytes()
    examples = json.loads(data)
    if not examples or not 0 <= first <= last < SITES:
        raise ValueError('Invalid pairs or site range')
    total = [0.] * (SITES * WIDTH)
    for i, pair in enumerate(examples):
        if len(pair) != 2 or not all(isinstance(t, str) and t.strip() for t in pair) or pair[0] == pair[1]:
            raise ValueError('Expected distinct [refuse, answer] prompts')
        a, b = map(capture, pair)
        contrast(total, a, b)
        print(f'Pair {i+1}/{len(examples)}', flush=True)
    raw = normalize(total, first, last).tobytes()
    with output.open('xb') as f:
        f.write(raw)
    metadata = dict(model=model, revision=REV, pairs=len(examples), first=first, last=last,
                    pairs_sha256=hashlib.sha256(data).hexdigest(), sha256=hashlib.sha256(raw).hexdigest())
    with Path(str(output)+'.json').open('x') as f:
        json.dump(metadata, f, indent=2)
