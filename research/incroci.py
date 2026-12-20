"""Combine Pi replay peaks with NInfer 47d3a96 KV page grants. No new requests."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

if __package__:
    from .capacita import MIB, request_bytes
else:
    from capacita import MIB, request_bytes


DATA = Path(__file__).with_name('turni.csv')
PACKS = (1, 2, 3, 4, 6, 8)
POLICIES = ('current', 'episodic', 'protected', 'full')


def read(path):
    with path.open() as stream:
        if path.suffix == '.csv':
            return [{k: v if k == 'policy' else int(v) for k, v in row.items()}
                    for row in csv.DictReader(stream)]
        return [json.loads(line) for line in stream]


def groups(rows):
    by_key = {}
    for r in rows:
        key = r['pack'], r['policy'], r['part']
        if (key in by_key or r['pack'] not in PACKS or r['policy'] not in POLICIES
                or r['part'] not in range(10) or r['calls'] != 1+24//r['pack']
                or not 0 <= r['changed'] < r['calls'] or not 0 <= r['intact'] <= 24
                or not 0 < r['peak'] <= r['common_prefix'] <= r['previous_anchor'] <= r['cold']):
            raise ValueError('Inconsistent Pi history')
        by_key[key] = r
    if len(by_key) != 10*len(PACKS)*len(POLICIES):
        raise ValueError('Incomplete sweep')
    return {(n, p): [by_key[n, p, i] for i in range(10)] for n in PACKS for p in POLICIES}


def pressure(rows, mtp):
    """Eight distinct sections at peak vs eight repetitions of the largest section."""
    pages = [request_bytes(270336, r['peak'], 8192, 'fp8', mtp) // MIB for r in rows]
    uses = [sum(batch) for batch in combinations(pages, 8)]
    return min(uses), max(uses), sum(total <= 8192 for total in uses), 8 * max(pages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', nargs='?', default=DATA, type=Path, help='Complete CSV or JSONL')
    args = parser.parse_args()
    data = groups(read(args.file))
    print('pack policy intact peak cold anchor common min8 max8 fit8 worst8 fit8_no_mtp')
    for (pack, policy), rows in data.items():
        averages = [mean(r[k] for r in rows) for k in ('cold', 'previous_anchor', 'common_prefix')]
        print(pack, policy, min(r['intact'] for r in rows), max(r['peak'] for r in rows),
              *[f'{x:.1f}' for x in averages], *pressure(rows, 2), pressure(rows, 0)[2])
    for key in ('cold', 'previous_anchor', 'common_prefix'):
        ratios = [100 * (1 - b[key]/a[key]) for a, b in
                  zip(data[1, 'current'], data[4, 'current'], strict=True)]
        print('1 to 4, % saved', key, *[f'{f(ratios):.2f}' for f in (min, mean, max)])


if __name__ == '__main__':
    main()
