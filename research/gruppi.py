"""Verifica offline delle prove parallele archiviate. Eseguire con python3 research/gruppi.py."""
from collections import defaultdict
import csv
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median

DATA = Path(__file__).resolve().parents[1] / 'benchmarks'
CASES = ('short', 'mixed', 'fork')
# Manifesto delle prove storiche. Un profilo a un solo slot ha comunque due client.
PLAN = {name: CASES * n for name, n in [('single', 2), ('dual', 2),
                                       ('before-tail', 3), ('interactive', 3)]}
PLAN['peer-fix'] = ('fork',) * 6
FIXED = {'anchor': 2, 'quad': 1, 'quad2048': 1, 'plain': 1, 'mtp1': 1}
EXPECTED = {(p, c, i) for p, cases in PLAN.items() for i, c in enumerate(cases, 1)}
EXPECTED.update((p, 'deep-fixed', i) for p, n in FIXED.items() for i in range(1, n + 1))
EXPECTED.update({('peer-fix', 'deep-4096-cap', 1), ('anchor', 'deep-4096-cap', 1),
                 ('anchor', 'deep-4096-cap', 2)})


def check(valid, key):
    if not valid:
        raise ValueError(f'Dati mancanti, duplicati o incoerenti per {key}')


def groups(rows):
    by_trial = defaultdict(list)
    for r in rows:
        by_trial[r['profile'], r['case'], int(r['trial'])].append(r)
    check(by_trial.keys() == EXPECTED, by_trial.keys() ^ EXPECTED)
    for key, clients in by_trial.items():
        profile, case, trial = key
        n = 4 if profile in ('quad', 'quad2048') else 2
        check(sorted(int(r['client']) for r in clients) == list(range(1, n + 1)), key)
        for field in ('pair_or_group_wall_s', 'group_tokens_per_s', 'overlap_s', 'delay_s'):
            check(len({r[field] for r in clients}) == 1, (key, field))
        wall = float(clients[0]['pair_or_group_wall_s'])
        rate = float(clients[0]['group_tokens_per_s'])
        tokens = sum(int(r['generated']) for r in clients)
        # Entrambe le colonne sono arrotondate a sei decimali.
        check(0 < wall and 0 < rate and isfinite(wall * rate)
              and abs(rate * wall - tokens) <= (rate + wall) * 5e-7 + 1e-12, key)
        delay = ('0', '0.2', '2.4')[(trial - 1) % 3] if key[:2] == ('peer-fix', 'fork') else ''
        if case in CASES:
            long_prompts = sum(int(r['prompt']) >= 32768 for r in clients)
            check(long_prompts == CASES.index(case), key)
            hits = [int(r['cached']) for r in clients]
            reuse = case == 'fork' and profile != 'dual'
            check((min(hits) == 0 and max(hits) >= 32768) if reuse else max(hits) == 0, key)
        for r in clients:
            prompt, cached, generated = (int(r[f]) for f in ('prompt', 'cached', 'generated'))
            check(0 <= cached < prompt and r['delay_s'] == delay, key)
            if case in CASES:
                first, gap, overlap = (float(r[f]) for f in ('ttfv_s', 'max_gap_s', 'overlap_s'))
                check(generated == 512 and r['stop'] == 'length' and r['decode_tps'] == ''
                      and first > 0 and gap >= 0 and overlap >= 0
                      and first + max(gap, overlap) <= wall + 2e-6, key)
            else:
                limit = 4096 if case == 'deep-4096-cap' else 1024 if profile == 'quad' else 2048
                speed = float(r['decode_tps'])
                check(prompt == 262144 and cached == (245760 if profile == 'peer-fix' else 262143)
                      and all(r[f] == '' for f in ('ttfv_s', 'max_gap_s', 'overlap_s'))
                      and isfinite(speed) and speed > 0 and (generated - 1) / speed <= wall + 2e-6
                      and ((generated == limit and r['stop'] == 'limit') or
                           (limit == 4096 and 0 < generated < limit and r['stop'] == 'eos')), key)
    return dict(by_trial)


def retrieval(records):
    cases, hashes = {}, set()
    for rec in records:
        mode = rec.get('mode', rec.get('sessions'))
        check(mode in (2, 4, 'cold', 'repeat') and mode not in cases, mode)
        cases[mode] = rec
        wall, rows = rec['wall'], rec['rows']
        check(isfinite(wall) and wall > 0 and len(rows) == (4 if mode == 4 else 2), mode)
        if mode in (2, 4):
            check(rec['case'] == 'retrieval' and rec['run'] == 0 and rec['peak_active'] == mode, mode)
        else:
            # Questi due casi non includono identificatori del client o hash.
            check(rows[0] != rows[1], mode)
        for r in rows:
            check(r['exact'] is True and 0 < r['generated'] <= 4096, mode)
            if mode in (2, 4):
                digest = r['input_hash']
                check(re.fullmatch('[a-f0-9]{64}', digest) and digest not in hashes
                      and r['prompt'] == 262144 and r['requested'] == 4096 and r['stop'] == 'eos'
                      and len(r['hits']) == 3 and all(h is True for h in r['hits'])
                      and 0 < r['prompt_ms'] <= wall * 1000, mode)
                hashes.add(digest)
            else:
                check(r['foreign'] is False and r['truncated'] is False
                      and r['cached'] == (0 if mode == 'cold' else 262143)
                      and r['fresh'] + r['cached'] == 262144, mode)
    check(cases.keys() == {2, 4, 'cold', 'repeat'}, 'retrieval')
    outputs = [[r['generated'] for r in cases[m]['rows']] for m in ('cold', 'repeat')]
    check(outputs[0] == outputs[1], 'cold/repeat')
    return cases


def main():
    with (DATA / 'parallel.csv').open(newline='') as stream:
        trials = groups(csv.DictReader(stream))
    cases = retrieval(json.loads((DATA / 'parallel-retrieval.json').read_text()))
    buckets = defaultdict(list)
    for (profile, case, _), clients in trials.items():
        buckets[profile, case].append(clients)
    print(f'{len(trials)} gruppi, {sum(map(len, trials.values()))} richieste')
    print('Mediane fra gruppi in secondi. TTFV e pausa usano il massimo fra client.')
    print('Profilo      Caso            n   Wall   TTFV  Pausa   Max¹  Sovr.  tok/s²')
    walls = {}
    for key, sets in buckets.items():
        def sample(field):
            return [max(float(r[field]) for r in clients) for clients in sets]
        wall = sample('pair_or_group_wall_s')
        walls[key] = median(wall)
        tokens = sum(int(r['generated']) for clients in sets for r in clients)
        if key[1] in CASES:
            gaps = sample('max_gap_s')
            metrics = [median(sample('ttfv_s')), median(gaps), max(gaps), median(sample('overlap_s'))]
            visible = ' '.join(f'{v:6.3f}' for v in metrics)
        else:
            visible = '     -      -      -      -'
        print(f'{key[0]:12} {key[1]:14} {len(sets):2} {median(wall):6.3f} {visible} {tokens/sum(wall):7.2f}')
    print('¹ Peggiore pausa osservata. ² Token generati totali / somma dei tempi dei gruppi.')
    for base in ('single', 'dual', 'before-tail'):
        changes = [walls['interactive', c] / walls[base, c] - 1 for c in CASES]
        print(f'Wall interactive rispetto a {base}  ' +
              '  '.join(f'{c} {d:+.2%}' for c, d in zip(CASES, changes)))
    for base in ('plain', 'mtp1'):
        delta = walls['anchor', 'deep-fixed'] / walls[base, 'deep-fixed'] - 1
        print(f'Wall anchor rispetto a {base}  deep-fixed 2 × 2048  {delta:+.2%}')
    for mode, rec in cases.items():
        print(f"Retrieval {mode!s:6}  {len(rec['rows'])} risposte esatte in {rec['wall']:.3f} s")
    print(f"Rapporto cold/repeat  {cases['cold']['wall']/cases['repeat']['wall']:.2f}×")


if __name__ == '__main__':
    main()
