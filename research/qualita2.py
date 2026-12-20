"""Paired Italian reasoning tasks. Plan and score are offline. Run needs an explicit local port."""
import argparse
from collections import Counter
import hashlib
import http.client
from itertools import groupby, permutations
import json
from pathlib import Path
import random
import time

if __package__:
    from .legami import MODEL, request
else:
    from legami import MODEL, request


LIMIT = 8192
LEVELS = ('low', 'high', 'max')
SYSTEM = 'Restituisci solo un array JSON di numeri interi. Nessun testo aggiuntivo.'


def rilascio(rng):
    # Job numbers are topologically ordered, so prerequisite feasibility can be checked on entry.
    jobs = [(rng.randint(2, 9), rng.randint(2, 15), rng.randrange(i) if i % 2 else 0)
            for i in range(1, 11)]
    plans = [(0, 0, [])]
    for i, (minutes, gain, parent) in enumerate(jobs, 1):
        plans += [(loss - gain, cost + minutes, chosen + [i]) for loss, cost, chosen in plans
                  if not parent or parent in chosen]
    rows = '\n'.join(f'{i} {m} {g} {p}' for i, (m, g, p) in enumerate(jobs, 1))
    total = sum(m for m, _, _ in jobs)
    for budget in (total // 3, 2 * total // 3):
        prompt = (f'Scegli i lavori da eseguire in serie in al massimo {budget} minuti. '
                  'Ogni lavoro è facoltativo e si può fare una sola volta. Per includerlo devi '
                  'includere anche il suo prerequisito, se diverso da zero. Massimizza la somma '
                  'dei punti, poi minimizza i minuti totali. A parità scegli la lista crescente '
                  'di ID lessicograficamente minore confrontando gli interi. Restituisci questa '
                  'lista di ID. Ogni riga indica ID, minuti, punti e prerequisito.\n' + rows)
        yield prompt, min(p for p in plans if p[1] <= budget)[2]


def allarmi(rng):
    # A minute with exactly two services guarantees distinct answers to the two thresholds.
    windows = [('A', 0, 8), ('B', 0, 8), ('C', 4, 8)]
    for service in 'ABCD' * 3:
        start = rng.randint(8, 102)
        windows.append((service, start, start + rng.randint(6, 18)))
    rng.shuffle(windows)
    rows = '\n'.join(f'{s} {a} {b}' for s, a, b in windows)
    counts = [len({s for s, a, b in windows if a <= t < b}) for t in range(120)]
    for threshold in (2, 3):
        prompt = ('Ogni riga indica servizio indisponibile, minuto iniziale incluso e minuto '
                  'finale escluso. Intervalli sovrapposti dello stesso servizio contano una volta. '
                  f'Un minuto è critico se almeno {threshold} servizi distinti sono indisponibili. '
                  'Restituisci in ordine il totale dei minuti critici, la lunghezza della serie '
                  'più lunga di minuti critici consecutivi e il minuto in cui inizia. In caso '
                  'di parità scegli la prima serie.\n' + rows)
        runs = [(t, n >= threshold) for t, n in enumerate(counts)]
        spans = [list(group) for active, group in groupby(runs, key=lambda x: x[1]) if active]
        best = max(spans, key=len)
        yield prompt, [sum(map(len, spans)), len(best), best[0][0]]


def rettifiche(rng):
    keys = rng.sample(range(100, 1000), 8)
    rows = []
    for key in keys:
        low, high = sorted(rng.sample(range(10, 100), 2))
        rows.extend([(key, low, rng.randint(1, 60)), (key, high, rng.randint(1, 60))])
    key, high, value = rows[1]
    low, old = rows[0][1:]
    conflicting = rng.choice([n for n in range(1, 61) if n not in (value, old)])
    rows.extend([rows[3], rows[6], None])
    rng.shuffle(rows)
    for revision in (low, high):
        records = [r or (key, revision, conflicting) for r in rows]
        prompt = ('Ogni riga indica ID del lotto, revisione e quantità. Per ciascun lotto '
                  'considera solo la revisione numericamente più alta. Conta una sola volta '
                  'i duplicati identici. Se per almeno un lotto la revisione più alta riporta '
                  'quantità diverse restituisci []. Altrimenti restituisci in ordine la somma '
                  'delle quantità e l’ID del lotto con quantità maggiore, scegliendo in caso '
                  'di parità il più piccolo degli ID.\n'
                  + '\n'.join(f'{k} {rev} {q}' for k, rev, q in records))
        latest = {}
        for k, rev, q in sorted(records):
            if k not in latest or rev > latest[k][0]:
                latest[k] = (rev, {q})
            else:
                latest[k][1].add(q)
        if any(len(values) != 1 for _, values in latest.values()):
            yield prompt, []
        else:
            quantities = {k: sum(values) for k, (_, values) in latest.items()}
            yield prompt, [sum(quantities.values()), min(keys, key=lambda k: (-quantities[k], k))]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def schedule(seed, rounds, split, budget):
    """Shuffle six variants and assign all six orders once per round."""
    for i in range(rounds):
        tag = f'mn5-it-v1/{split}/{seed}/{i}'
        rng = random.Random(tag)
        cases, orders = [], list(permutations(LEVELS))
        for family in (rilascio, allarmi, rettifiche):
            name = family.__name__
            local = random.Random(tag + '/' + name)
            pair = list(family(local))
            if pair[0][1] == pair[1][1]:
                raise ValueError('Indistinguishable answers')
            sample = local.randrange(1, 2**31)
            for variant, (question, answer) in enumerate(pair):
                cases.append((name, variant, question, answer, sample))
        rng.shuffle(cases)
        rng.shuffle(orders)
        for (name, variant, question, answer, sample), order in zip(cases, orders, strict=True):
            for level in order:
                body = dict(model=MODEL, stream=False, reasoning_effort=level, max_tokens=LIMIT,
                            thinking_budget=budget, temperature=1.0, top_p=1.0, min_p=0.005,
                            top_k=64, seed=sample, messages=[dict(role='system', content=SYSTEM),
                                                           dict(role='user', content=question)])
                key = dict(pair=f'{name}/{i}', variant=variant, level=level, request_hash=digest(body))
                yield key, body, answer


def valid_array(value):
    return (type(value) is list and len(value) <= 10
            and all(type(n) is int and 0 <= n < 10000 for n in value))


def observe(call, body):
    # Never write free text or reasoning. Only a bounded array of nonnegative integers can survive.
    start = time.monotonic()
    try:
        result = call('v1/chat/completions', body)
        choice, = result['choices']
        message, u, t = choice['message'], result['usage'], result['timings']
        prompt, generated = u['prompt_tokens'], u['completion_tokens']
        reasoning = u['completion_tokens_details']['reasoning_tokens']
        cached = u['prompt_tokens_details']['cached_tokens']
        if (result['model'] != MODEL or message['role'] != 'assistant'
                or prompt + generated != u['total_tokens'] or generated != t['predicted_n']
                or cached != t['cache_n'] or prompt != cached + t['prompt_n']):
            raise ValueError('Inconsistent counters')
        state, answer = 'format', None
        if choice['finish_reason'] == 'length':
            state = 'length'
        elif (choice['finish_reason'] == 'stop' and not message.get('tool_calls')
              and not message.get('refusal') and isinstance(message['content'], str)):
            try:
                parsed = json.loads(message['content'])
            except (ValueError, RecursionError):
                parsed = None
            if valid_array(parsed):
                answer, state = parsed, 'stop'
    except (OSError, http.client.HTTPException, KeyError, TypeError, ValueError):
        state, answer, prompt, cached, generated, reasoning = 'error', None, 0, 0, 0, 0
    return dict(state=state, answer=answer, prompt=prompt, cached=cached, generated=generated,
                reasoning=reasoning, elapsed_ms=round((time.monotonic() - start) * 1000))


def preflight(call, tasks):
    models = call('v1/models')['data']
    capacity = next((m['max_model_len'] for m in models if m['id'] == MODEL), 0)
    if capacity <= LIMIT:
        raise ValueError('Missing model or insufficient context')
    for key, body, _ in tasks:
        text = call('apply-template', body)['prompt']
        settings = text.split('[MODEL_SETTINGS]', 1)[-1].split('[/MODEL_SETTINGS]', 1)[0]
        if (json.loads(settings)['reasoning_effort'] != key['level']
                or body['messages'][-1]['content'] not in text):
            raise ValueError('Template does not honor the request')
        ids = call('tokenize', dict(content=text, parse_special=True))['tokens']
        if not ids or len(ids) + LIMIT > capacity:
            raise ValueError('Prompt and requested answer do not fit together')


def score(tasks, rows):
    counts = {level: Counter() for level in LEVELS}
    hits = {level: set() for level in LEVELS}
    for (key, _, expected), row in zip(tasks, rows, strict=True):
        if any(type(row[k]) is not type(v) or row[k] != v for k, v in key.items()):
            raise ValueError('Receipt does not match the scheduled request')
        level, pair = key['level'], key['pair']
        c = counts[level]
        state, answer = row['state'], row['answer']
        if state not in ('stop', 'format', 'length', 'error'):
            raise ValueError('Unknown outcome')
        if not (valid_array(answer) if state == 'stop' else answer is None):
            raise ValueError('Invalid answer in receipt')
        for field in ('generated', 'prompt', 'reasoning', 'cached', 'elapsed_ms'):
            n = row[field]
            if type(n) is not int or n < 0:
                raise ValueError('Invalid counter')
            c[field] += n
        if not (row['cached'] <= row['prompt'] and row['reasoning'] <= row['generated'] <= LIMIT
                and (state == 'error' or min(row['prompt'], row['generated']) > 0)):
            raise ValueError('Counters outside limits')
        c['attempts'] += 1
        c[state] += 1
        if state == 'stop' and answer == expected:
            hits[level].add((pair, key['variant']))
            c['correct'] += 1
            c['correct_' + pair.split('/')[0]] += 1
    pairs = {level: {p for p, v in good if v == 0 and (p, 1) in good}
             for level, good in hits.items()}
    for level, c in counts.items():
        good = hits[level]
        c['both'] = len(pairs[level])
        c['both_won_vs_high'] = len(pairs[level] - pairs['high'])
        c['both_lost_vs_high'] = len(pairs['high'] - pairs[level])
        c['won_vs_high'] = len(good - hits['high'])
        c['lost_vs_high'] = len(hits['high'] - good)
        c['wrong'] = c['stop'] - c['correct']
        for field in ('correct', 'correct_rilascio', 'correct_rettifiche', 'correct_allarmi',
                      'length', 'format', 'error'):
            c.setdefault(field, 0)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'run', 'score'))
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--split', choices=('dev', 'test'), default='dev')
    parser.add_argument('--budget', type=int, choices=(2048, 5056), default=5056)
    parser.add_argument('--port', type=int)
    parser.add_argument('--file', type=Path)
    args = parser.parse_args()
    if not 1 <= args.rounds <= 100:
        parser.error('Choose 1 to 100 rounds')
    if (args.file is None) != (args.action == 'plan'):
        parser.error('Use --file with run and score only')
    if args.action == 'run':
        if not args.port or not 1 <= args.port <= 65535:
            parser.error('Run requires a local --port')
    elif args.port is not None:
        parser.error('Only run accepts --port')
    tasks = list(schedule(args.seed, args.rounds, args.split, args.budget))
    report = dict(split=args.split, seed=args.seed, rounds=args.rounds, budget=args.budget,
                  requests=len(tasks), max_generated=len(tasks) * LIMIT,
                  plan_hash=digest([key for key, _, _ in tasks]))
    try:
        if args.action == 'run':
            def call(route, payload=None):
                return request(args.port, route, payload)
            preflight(call, tasks)
            with args.file.open('x', encoding='utf-8') as stream:
                for key, body, _ in tasks:
                    print(json.dumps({**key, **observe(call, body)}), file=stream, flush=True)
        if args.file:
            with args.file.open(encoding='utf-8') as stream:
                report['levels'] = score(tasks, (json.loads(line) for line in stream))
    except (OSError, http.client.HTTPException, KeyError, TypeError, ValueError, RecursionError):
        parser.error('Check model, template, output path and complete ordered receipts for this plan')
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()
