"""Compare two complete default 256K experiments, including natural early stops."""
import json
from pathlib import Path
import statistics
import sys
from report import report


def load(folder):
    with (Path(folder)/'results.jsonl').open() as stream:
        items = [json.loads(line) for line in stream]
    plan = items[0]
    if plan['suite'] != '256k' or plan['schedule'] != [['mtp2', 12, 0]]:
        raise ValueError('Expected one default run per file')
    summary, = report(items)
    rows = [r for r in items if r['kind'] == 'request']
    if [r['case'] for r in rows] != [0, 3, 4] or any(r['capacity'] != 270336 for r in rows):
        raise ValueError('Missing cases or unexpected capacity')
    trial, = summary['runs']
    if trial['tool'] is None or trial['retrieval'] is None:
        raise ValueError('Missing probes')
    return plan, rows, dict(scale=plan.get('scale'), full=trial['completed'], tool=trial['tool'],
                            retrieval=trial['retrieval'], generated=[r['generated'] for r in rows],
                            decode=1000*sum(r['generated']-1 for r in rows)/sum(r['decode_ms'] for r in rows),
                            client_s=statistics.mean(r['elapsed_s'] for r in rows),
                            prefill_s=statistics.mean(r['prompt_ms'] for r in rows)/1000)


def compare(left, right):
    a, x, baseline = load(left)
    b, y, candidate = load(right)
    if a.get('scale') or not b.get('scale') or not b.get('vector_sha256'):
        raise ValueError('Expected disabled and enabled steering in that order')
    if a.get('native') != b.get('native') or a['corpus'] != b['corpus'] or any(
            i['input_hash'] != j['input_hash'] for i, j in zip(x, y, strict=True)):
        raise ValueError('Mismatched runtime selection or prompts')
    return dict(baseline=baseline, steered=candidate,
                changed=sum(i['output_hash'] != j['output_hash'] for i, j in zip(x, y, strict=True)),
                decode_delta_pct=100*(candidate['decode']/baseline['decode']-1))


if __name__ == '__main__':
    print(json.dumps(compare(*sys.argv[1:]), indent=2))
