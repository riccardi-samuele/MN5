"""Recompute the original single-stream result without model access."""
import csv
import math
from pathlib import Path
import statistics


def verify(rows):
    expected = {'wide': 532480, 'repeat256': 270336}
    seen = set()
    hashes = {}
    for row in rows:
        key = row['trial'], int(row['case'])
        if key in seen or int(row['capacity']) != expected[key[0]]:
            raise ValueError('Duplicate request or unexpected capacity')
        seen.add(key)
        if (row['kind'], row['prompt'], row['generated'], row['complete'], row['stop']) != (
                'request', '262144', '4096', 'True', 'limit'):
            raise ValueError('Unexpected workload')
        pair = row['input_hash'], row['output_hash']
        if hashes.setdefault(key[1], pair) != pair:
            raise ValueError('Mismatched token hashes between launches')
        ms = float(row['decode_ms'])
        if not (math.isfinite(ms) and ms > 0 and math.isclose(4095000/ms, float(row['tps']))):
            raise ValueError('Inconsistent decode rate')
    if seen != {(trial, case) for trial in expected for case in (0, 3, 4)}:
        raise ValueError('Unexpected request set')
    for name in [*expected, 'combined']:
        group = [r for r in rows if name == 'combined' or r['trial'] == name]
        def mean(field):
            return statistics.mean(float(r[field]) for r in group)
        print(f"{name:10}  n={len(group)}  {4095000/mean('decode_ms'):.2f} tok/s  "
              f"TTFT {mean('ttft_s'):.2f} s  client {mean('elapsed_s'):.2f} s  "
              f"draft acceptance {100*mean('accepted')/mean('proposed'):.2f}%")


if __name__ == '__main__':
    with Path(__file__).with_name('256k.csv').open() as stream:
        verify(list(csv.DictReader(stream)))
