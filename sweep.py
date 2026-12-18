"""Run identical local API probes at multiple fixed projection strengths."""
import argparse
import hashlib
import json
from pathlib import Path
import mn5
import steering


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home()/'.cache/mn5')
    parser.add_argument('--vector', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scales', nargs='+', type=float, default=[0, .1, .35, .65])
    args = parser.parse_args()
    if any(not -1 <= v <= 1 for v in args.scales) or len(set(args.scales)) != len(args.scales):
        parser.error('Expected distinct finite scales in [-1,1]')
    args.root = args.root.resolve()
    args.native, args.action, args.capacity = True, 'evaluate', 270336
    active = steering.validate(args.vector)
    mn5.check(args.root / mn5.PROFILE['weights'], mn5.PROFILE['sha256'])
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (args.output / 'scores.jsonl').open('x') as out:
        for index, scale in enumerate(args.scales):
            args.scale = scale
            rows = []
            mn5.trial(args, 'mtp2', 12, index, args.output, rows.append)
            result = dict(scale=scale, active=active, results=rows,
                          vector_sha256=hashlib.sha256(args.vector.read_bytes()).hexdigest())
            print(json.dumps(result), file=out, flush=True)
            print(scale, 'strict passes', sum(r['correct'] is True for r in rows),
                  'empty', sum(not r.get('answer', 'tool') for r in rows), flush=True)


if __name__ == '__main__':
    main()
