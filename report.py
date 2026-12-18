"""Summarize private Nano receipts without exporting generated text or logs."""
import json
from pathlib import Path
import sys

from mn5 import PROFILE, SUITES, case_ids, summarize


def report(records):
    plan, *rows = records
    if plan['kind'] != 'plan' or plan['profile'] != PROFILE:
        raise ValueError('Missing plan or mismatched profile')
    schedule = [tuple(s) for s in plan['schedule']]
    if len(set(schedule)) != len(schedule) or not schedule:
        raise ValueError('Invalid schedule')
    results = {}
    tools = {}
    probes = {}
    hashes = {}
    outputs = {}
    for row in rows:
        key = row['arm'], row['workers'], row['run']
        if key not in schedule:
            raise ValueError('Unexpected trial')
        if row['kind'] == 'retrieval':
            probes[key, row['prompt']] = dict(hits=row['hits'], exact=row['exact'])
        if row['kind'] == 'tool':
            tools[key] = row['passed']
        elif row['kind'] == 'request':
            sample = row['prompt'], row['requested'], row['case']
            if hashes.setdefault(sample, row['input_hash']) != row['input_hash']:
                raise ValueError('Prompt mismatch')
            if (key, sample) in results:
                raise ValueError('Duplicate request')
            results[key, sample] = row
            outputs.setdefault(sample, set()).add(row['output_hash'])
    for arm, workers in sorted({key[:2] for key in schedule}):
        runs = [key for key in schedule if key[:2] == (arm, workers)]
        for size, limit in SUITES[plan['suite']]:
            cases = case_ids(plan['suite'], size, 0)
            trials = []
            for key in runs:
                samples = [results[key, (size, limit, i)] for i in cases
                           if (key, (size, limit, i)) in results]
                trials.append(dict(run=key[2], retrieval=probes.get((key, size)), tool=tools.get(key), **summarize(samples)))
            complete = all(t['completed'] == len(cases) for t in trials)
            eligible = plan['suite'] == 'long' and size == 131072 and limit == 4096 and len(runs) >= 3 and complete
            confirmed = [goal for goal in (170, 200) if eligible and
                         all(min(t['aggregate'], t['median']) >= goal for t in trials)]
            yield dict(arm=arm, workers=workers, prompt=size, requested=limit, runs=trials,
                       all_complete=complete, sustained_tps=confirmed,
                       differing_outputs=sum(len(outputs.get((size, limit, i), ())) > 1 for i in cases))


if __name__ == '__main__':
    with (Path(sys.argv[1]) / 'results.jsonl').open() as receipts:
        print(json.dumps(list(report([json.loads(line) for line in receipts])), indent=2))
