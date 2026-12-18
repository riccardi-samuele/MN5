"""Recompute the CPython benchmark from redacted rows or export two private runs."""
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DIGEST = 'ea73a355522f0ee337924038b538fd2f8a0e0b280284b715b288cfd45412667d'


def extract(folder, scale):
    def read(name):
        return list(map(json.loads, (folder/name).read_text().splitlines()))
    plan, *items = read('results.jsonl')
    if not plan['native'] or plan['corpus'] != DIGEST or (plan['scale'] or 0) != scale:
        raise ValueError('Different benchmark plan')
    events = [e for e in read('mtp2-12-0.jsonl') if e['event'] == 'request_done']
    rows = [r for r in items if r['kind'] in ('request', 'retrieval')]
    if len(rows) != 4 or len(events) < 4:
        raise ValueError('Incomplete workload')
    if not any(r['kind']=='tool' and r['passed'] for r in items):
        raise ValueError('Tool probe failed')
    for row, event in zip(rows, events[:4], strict=True):
        info = event['result']
        if not (info['computed_prefill_tokens'] == info['prompt_tokens'] == row['prompt'] == 262144
                and row['generated'] == info['completion_tokens'] and row['capacity'] == 270336):
            raise ValueError('Native accounting mismatch')
        if row['kind'] == 'retrieval':
            if not row['exact']:
                raise ValueError('Marker response mismatch')
            continue
        yield dict(scale=scale, case=row['case'], generated=row['generated'], stop=row['stop'],
                   decode_ms=row['decode_ms'], ttft_s=event['timings_seconds']['ttft'],
                   client_s=row['elapsed_s'], accepted=row['accepted'], proposed=row['proposed'],
                   input_hash=row['input_hash'], output_hash=row['output_hash'])


def report(rows):
    for scale in [0, .1]:
        subset = [r for r in rows if float(r['scale']) == scale]
        if [int(r['case']) for r in subset] != [0, 3, 4]:
            raise ValueError('Wrong case set')
        def total(key):
            return sum(float(r[key]) for r in subset)
        print(scale, 'lengths', [int(r['generated']) for r in subset],
              'decode', round(1000*(total('generated')-3)/total('decode_ms'), 2),
              'TTFT', round(total('ttft_s')/3, 2), 'client', round(total('client_s')/3, 2),
              'acceptance', round(100*total('accepted')/total('proposed'), 2))
    if len(rows) != 6 or any(len({r['input_hash'] for r in rows if int(r['case']) == case}) != 1
                             for case in [0, 3, 4]):
        raise ValueError('Input mismatch')


if __name__ == '__main__':
    if len(sys.argv) > 1:
        left, right = map(Path, sys.argv[1:])
        data = [*extract(left, 0), *extract(right, .1)]
        writer = csv.DictWriter(sys.stdout, fieldnames=data[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    else:
        with (HERE/'steering.csv').open() as stream:
            report(list(csv.DictReader(stream)))
