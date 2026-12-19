#!/usr/bin/env python3
"""Serve and benchmark Mistral 5 Nano on one RTX 5090."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import http.client
import urllib.error
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import tarfile
import time
import urllib.request
import tempfile
import steering

HERE = Path(__file__).resolve().parent
PROFILE = json.loads((HERE / 'nano.json').read_text())
SOURCE = 'Python-3.12.3.tar.xz'
SOURCE_SHA = '56bfef1fdfc1221ce6720e43a661e3eb41785dd914ce99698d8c7896af4bdaa1'
GIB = 1024**3
# Keep the pinned profile unchanged for the original receipts.
WIDE = {
    'wide': [(131072, 4096), (262144, 4096), (524288, 4096)],
    '256k': [(262144, 4096)],
    '512k': [(524288, 4096)],
    '1m': [(1040384, 4096)],
}
SUITES = {**PROFILE['suites'], **WIDE}
QUESTIONS = (
    'Describe this document and give a detailed technical review of its software reliability patterns.',
    'Analyze its deployment patterns and provide concrete recommendations and example Python code.',
    'Explain its retry, validation and cleanup concerns with implementation examples.',
    'Write a complete Python test suite for the failure paths in this repository.',
    'Debug potential race conditions in this project and provide complete patches with tests.',
    'Design a tool-driven migration plan for this repository and implement the tools with tests.',
)


def check(path, expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError(f'SHA-256 mismatch: {path}')


def fetch(url, path, digest):
    if path.exists():
        check(path, digest)
        return
    partial = path.with_suffix(path.suffix + '.part')
    subprocess.run(['curl', '--fail', '--location', '--retry', '3', '--continue-at', '-',
                    '--output', str(partial), url], check=True)
    check(partial, digest)
    partial.rename(path)


def binary(root):
    return root / PROFILE['archive'].removesuffix('.tar.zst.001') / 'ninfer-serve'


def weight_stamp(path, digest):
    stat = path.stat()
    return f'{digest} {stat.st_dev} {stat.st_ino} {stat.st_size} {stat.st_mtime_ns} {stat.st_ctime_ns}\n'


def save_weight_stamp(path, stamp):
    # A read-only cache must still be usable with full verification.
    receipt = path.with_suffix(path.suffix + '.verified')
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as out:
            temp = Path(out.name)
            out.write(stamp)
        temp.replace(receipt)
    except OSError:
        if temp is not None:
            temp.unlink(missing_ok=True)


def verify_weights(path, digest, *, trust_cache=False):
    stamp = weight_stamp(path, digest)
    if trust_cache:
        receipt = path.with_suffix(path.suffix + '.verified')
        try:
            if receipt.read_bytes() == stamp.encode():
                print('Using previous verification of unchanged local weights', flush=True)
                return
        except OSError:
            pass
    print('Checking model SHA-256…', flush=True)
    check(path, digest)
    if weight_stamp(path, digest) != stamp:
        raise ValueError('Weights changed during verification')
    save_weight_stamp(path, stamp)


def weight_response(url, offset, size):
    headers = {'Range': f'bytes={offset}-'} if offset else {}
    response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=45)
    try:
        if response.status == 206:
            if response.headers.get('Content-Range') != f'bytes {offset}-{size-1}/{size}':
                raise ValueError('Unexpected Content-Range for weights')
        elif response.status == 200:
            offset = 0  # Origin ignored Range. Never append a full file to an old prefix.
        else:
            raise ValueError(f'Unexpected HTTP status {response.status}')
        length = response.headers.get('Content-Length')
        if length is not None and int(length) != size - offset:
            raise ValueError('Incorrect weight download length')
        return response
    except BaseException:
        response.close()
        raise


def stream_weights(url, out, size, runtime, hasher):
    """Overlap SHA-256 with disk writes and the next read, keeping one hash job in flight."""
    sha = hashlib.sha256()
    previous = None
    last = time.monotonic()

    def update(chunk):
        nonlocal previous
        if previous is not None:
            previous.result()
        previous = hasher.submit(sha.update, chunk)

    while chunk := out.read(1024**2):
        update(chunk)
    for attempt in range(4):
        if out.tell() == size:
            break
        if runtime is not None and runtime.done():
            runtime.result()
        try:
            response = weight_response(url, out.tell(), size)
        except urllib.error.HTTPError as error:
            error.close()
            if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                raise
        except (OSError, http.client.HTTPException):
            if attempt == 3:
                raise
        else:
            with response:
                if response.status == 200 and out.tell():
                    out.seek(0)
                    out.truncate()
                    sha = hashlib.sha256()
                while True:
                    try:
                        chunk = response.read(1024**2)
                    except (OSError, http.client.HTTPException):
                        if attempt == 3:
                            raise
                        break
                    if not chunk:
                        break
                    if out.tell() + len(chunk) > size:
                        raise ValueError('Weight download exceeds pinned size')
                    update(chunk)
                    if out.write(chunk) != len(chunk):
                        raise OSError('Short weight write')
                    if runtime is not None and runtime.done():
                        runtime.result()
                        runtime = None
                    now = time.monotonic()
                    if now - last >= 10:
                        print(f'Weights {out.tell()/size:.1%} ({out.tell()/GIB:.2f} GiB)', flush=True)
                        last = now
        if out.tell() < size and attempt < 3:
            time.sleep(2**attempt)
    if out.tell() != size:
        raise OSError(f'Incomplete download, retained {out.tell()} bytes')
    if previous is not None:
        previous.result()
    return sha.hexdigest()


def fetch_weights(url, path, digest, size, runtime=None):
    """Publish only a complete pinned file. Keep a contiguous prefix across retries."""
    if path.exists():
        verify_weights(path, digest)
        return
    partial = path.with_suffix(path.suffix + '.part')
    if partial.is_symlink():
        raise ValueError('Refusing symlinked partial download')
    started = time.monotonic()
    with partial.open('r+b' if partial.exists() else 'x+b') as out, ThreadPoolExecutor(1) as hasher:
        if os.fstat(out.fileno()).st_size > size:
            raise ValueError(f'Oversized partial download: {partial}')
        if stream_weights(url, out, size, runtime, hasher) != digest:
            partial.unlink()
            raise ValueError(f'SHA-256 mismatch: {path}')
        out.flush()
        os.fsync(out.fileno())
    partial.replace(path)
    save_weight_stamp(path, weight_stamp(path, digest))
    print(f'Weights verified in {time.monotonic()-started:.1f} s', flush=True)


def install_runtime(root):
    p = PROFILE
    if not binary(root).exists():
        archive = root / p['archive']
        fetch(f"https://github.com/iamwavecut/ninfer-all/releases/download/{p['release']}/{archive.name}",
              archive, p['archive_sha256'])
        subprocess.run(['tar', '--zstd', '-xf', str(archive), '-C', str(root)], check=True)
    verify_build(root)


def install(root, with_weights):
    root.mkdir(exist_ok=True, parents=True)
    with (root/'.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = PROFILE
        weights = root / p['weights']
        need = 4 * GIB if not binary(root).exists() else 0
        if with_weights and not weights.exists():
            partial = weights.with_suffix('.ninfer.part')
            need += max(0, p['bytes'] - (partial.stat().st_size if partial.exists() else 0))
        if shutil.disk_usage(root).free < need + 2 * GIB:
            raise RuntimeError(f'Insufficient space, need {need/GIB+2:.1f} GiB free')
        if not with_weights:
            return install_runtime(root)
        prepare_assets(root, weights)


def prepare_assets(root, weights):
    p = PROFILE
    url = f"https://huggingface.co/{p['repository']}/resolve/{p['revision']}/{p['weights']}"
    with ThreadPoolExecutor(max_workers=1) as pool:
        runtime = pool.submit(install_runtime, root)
        fetch_weights(url, weights, p['sha256'], p['bytes'], runtime)
        runtime.result()


def verify_build(root):
    check(binary(root), PROFILE["server_sha256"])
    version = subprocess.check_output([binary(root), '--version'], text=True, stderr=subprocess.STDOUT)
    if version.strip() != f"ninfer-serve {PROFILE['release']}+03df1d0":
        raise RuntimeError('Unexpected NInfer build')
    print(version.strip(), flush=True)


def validate_sessions(parser, args):
    if args.action != 'serve' and (args.sessions != 1 or args.draft != 'mtp2'):
        parser.error('--sessions and --draft require serve')
    if args.interactive or args.refresh_drafts:
        if args.action != 'serve' or args.sessions == 1:
            parser.error('Native parallel options require serve and --sessions 2 or 4')
        if args.refresh_drafts and args.draft == 'plain':
            parser.error('--refresh-drafts requires MTP')
        args.native = True


def session_options(parser):
    parser.add_argument('--interactive', action='store_true',
                        help='Native adaptive prefill and shared prefix checkpoints')
    parser.add_argument('--refresh-drafts', action='store_true',
                        help='Experimental native MTP re-probe every 256 eligible batched steps')
    parser.add_argument('--sessions', type=int, choices=(1, 2, 4), default=1,
                        help='Simultaneous generations in one server (default 1)')
    parser.add_argument('--draft', choices=('mtp2', 'mtp1', 'plain'), default='mtp2',
                        help='Speculation profile for serve (default mtp2)')


def command(root, arm, workers, capacity, port, sessions=1):
    if sessions not in (1, 2, 4):
        raise ValueError('Expected 1, 2 or 4 sessions')
    drafts, floor = PROFILE['arms'][arm]
    args = [str(binary(root)), str(root / PROFILE['weights']), '--model-id', PROFILE['model'],
            '--host', '127.0.0.1', '--port', str(port), '--max-context', str(capacity),
            '--max-concurrency', str(sessions), '--expert-residency', 'host', '--kv-dtype', 'fp8',
            '--expert-dma-share', 'auto', '--expert-cpu-threads', str(workers)]
    if not drafts:
        return args + ['--spec', 'none']
    return args + ['--spec', 'mtp', '--draft-tokens', str(drafts), '--draft-min-p', str(floor)]


def request(port, route, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload, separators=(',', ':')).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{port}/{route}', data=data,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
        return json.load(r)


def prepare_corpus(root):
    """Build the public workload from verified CPython sources, without extraction."""
    root.mkdir(exist_ok=True, parents=True)
    fetch('https://www.python.org/ftp/python/3.12.3/' + SOURCE, root / SOURCE, SOURCE_SHA)
    with tarfile.open(root / SOURCE, 'r:xz') as archive:
        files = sorted((m for m in archive if m.isfile() and m.name.startswith('Python-3.12.3/Lib/')
                        and m.name.endswith('.py') and '/test' not in m.name), key=lambda m: m.name)
        parts = []
        size = 0
        for member in files:
            data = archive.extractfile(member).read().decode('utf-8')
            parts.append('\n\n# File: ' + member.name + '\n' + data)
            size += len(data)
            if size >= 6_000_000:
                break
    corpus = ''.join(parts).encode()
    path = root / 'corpus.txt'
    path.write_bytes(corpus)
    print(hashlib.sha256(corpus).hexdigest(), path)


def prompt(call, corpus, size, case, *, markers=None):
    # Split the server's own chat envelope at the user message, preserving its control IDs.
    marker = 'MN5_PAYLOAD_HERE'
    rendered = call('apply-template', dict(model=PROFILE['model'], reasoning_effort='high',
                    messages=[dict(role='user', content=marker)]))['prompt']
    before, after = rendered.split(marker)
    def encode(text, special=False):
        return call('tokenize', dict(content=text, parse_special=special))['tokens']
    head = encode(before, True) + encode(f'Benchmark {case}. Repository snapshot:\n')
    question = QUESTIONS[case]
    if markers:
        question = ('Find the exact values of the three MN5_CHECK records ALPHA, BRAVO and CHARLIE '
                    'in this document. Reply with the three values in that order, separated by spaces. '
                    'Do not include any explanation.')
    tail = encode('\n\n' + question) + encode(after, True)
    room = size - len(head) - len(tail)
    if not 0 < room <= len(corpus):
        raise ValueError('Corpus or prompt length incompatible with requested depth')
    ids = head + corpus[:room] + tail
    if markers:
        for fraction, (name, value) in zip((5, 50, 95), markers.items(), strict=True):
            block = encode(f'\n\nMN5_CHECK {name} = {value}\n\n')
            pos = size * fraction // 100
            if pos <= len(head) or pos + len(block) >= size - len(tail):
                raise ValueError('Invalid marker placement')
            ids[pos:pos+len(block)] = block
    return ids


def retrieval(call, corpus, size, run, limit=1024):
    markers = {key: hashlib.sha256(f'{size}-{run}-{key}'.encode()).hexdigest()[:10]
               for key in ('ALPHA', 'BRAVO', 'CHARLIE')}
    ids = prompt(call, corpus, size, 0, markers=markers)
    response = call('completion', dict(prompt=ids, n_predict=limit, temperature=0, seed=42,
                                       cache_prompt=False, return_tokens=True, stream=False))
    timing = response['timings']
    if (response['tokens_cached'] or timing['cache_n'] or response['truncated']
            or not size == response['tokens_evaluated'] == timing['prompt_n']):
        raise ValueError('Invalid retrieval context')
    text = call('detokenize', dict(tokens=response['tokens']))['content']
    if '[THINK]' in text and '[/THINK]' not in text:
        text = ''
    text = text.rsplit('[/THINK]', 1)[-1].removesuffix('</s>').strip()
    hits = [value in text for value in markers.values()]
    return dict(prompt=size, requested=limit, hits=hits,
                input_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                exact=text == ' '.join(markers.values()),
                generated=response['tokens_predicted'], stop=response['stop_type'],
                prompt_ms=timing['prompt_ms'])


def measure(call, ids, limit, draft):
    start = time.monotonic()
    out = call('completion', dict(prompt=ids, n_predict=limit, temperature=0, seed=42,
                                  cache_prompt=False, return_tokens=True, stream=False))
    elapsed = time.monotonic() - start
    t = out['timings']
    n, ms = t['predicted_n'], t['predicted_ms']
    proposed, accepted = t.get('draft_n', 0), t.get('draft_n_accepted', 0)
    if (out['truncated'] or out['tokens_cached'] or t['cache_n'] or
            not (t['prompt_n'] == len(ids) == out['tokens_evaluated'])):
        raise ValueError('Invalid cold prompt accounting')
    if (n != out['tokens_predicted'] or not 1 <= n <= limit or
            not 0 <= accepted <= proposed or (bool(proposed) != draft and n > 1) or
            not math.isfinite(ms) or ms < 0 or (n > 1 and not ms > 0)):
        raise ValueError('Invalid decode counters or unexpected MTP state')
    rate = (n-1)*1000/ms if ms else 0
    if not math.isclose(rate, t['predicted_per_second'], rel_tol=1e-4):
        raise ValueError('Native rate mismatch')
    # Tekken v15 reserves 34/35 for the optional leading reasoning block.
    tokens = out['tokens']
    thinking = 0
    answer = tokens
    if tokens[:1] == [34]:
        end = tokens.index(35) if 35 in tokens else len(tokens)
        thinking = end - 1
        answer = tokens[end + 1:]
    answer = [t for t in answer if t not in (1, 2)]  # BOS / EOS
    visible = bool(answer and call('detokenize', dict(tokens=answer))['content'].strip())
    return dict(thinking_tokens=thinking, has_answer=visible,
                prompt=len(ids), requested=limit, generated=n, stop=out['stop_type'],
                complete=n == limit and out['stop_type'] == 'limit', decode_ms=ms, tps=rate,
                prompt_ms=t['prompt_ms'], elapsed_s=elapsed, proposed=proposed, accepted=accepted,
                input_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                output_hash=hashlib.sha256(json.dumps(out['tokens']).encode()).hexdigest())


def tool_probe(call):
    tool = dict(type='function', function=dict(name='read_fixture', description='Read a test file',
                parameters=dict(type='object', properties={'path': {'type': 'string'}}, required=['path'])))
    messages = [dict(role='user', content='Use read_fixture for demo.txt and return its exact contents.')]
    def chat():
        out = call('v1/chat/completions', dict(model=PROFILE['model'], messages=messages,
                   tools=[tool], max_tokens=1024, temperature=0, reasoning_effort='low'))
        return out['choices'][0]['message']
    reply = chat()
    calls = reply.get('tool_calls', [])
    if len(calls) != 1:
        return False
    fn = calls[0]['function']
    if fn['name'] != 'read_fixture' or json.loads(fn['arguments']) != {'path': 'demo.txt'}:
        return False
    messages.extend([reply, dict(role='tool', tool_call_id=calls[0]['id'], content='Orchid-5319')])
    return 'Orchid-5319' in (chat().get('content') or '')


def summarize(rows):
    full = [r for r in rows if r['complete']]
    counts = dict(completed=len(full), attempts=len(rows))
    if rows and all('has_answer' in r for r in rows):
        counts['without_answer'] = sum(not r['has_answer'] for r in rows)
    if not full:
        return counts
    return dict(**counts,
                aggregate=1000*sum(r['generated']-1 for r in full)/sum(r['decode_ms'] for r in full),
                median=statistics.median(r['tps'] for r in full), worst=min(r['tps'] for r in full))


def case_ids(suite, size, run):
    if suite in WIDE:
        ids = [0, 3, 4] if size != 1040384 else [0]
    elif suite == 'long':
        ids = list(range(len(QUESTIONS)))
    elif suite in ('pilot', 'depth') and size == 131072:
        ids = [0, 3, 4]
    else:
        return [0]
    offset = run % len(ids)
    return ids[offset:] + ids[:offset]


def launch_config(args, arm, workers, port):
    cmd = command(args.root, arm, workers, args.capacity, port, getattr(args, 'sessions', 1))
    env = {k: v for k, v in os.environ.items() if not k.startswith('MN5_')}
    env['CUDA_VISIBLE_DEVICES'] = '0'
    if args.action == 'serve':
        # Leave room for the native close sequence as well as a 3K answer at 8K.
        cmd.extend(['--default-thinking-budget', '5056', '--thinking-answer-reserve', '3072',
                    '--reasoning-loop', 'conclude'])
    if args.native:
        cmd[0] = str(args.root / ('source-' + steering.REV) / 'build/apps/ninfer-serve')
        if not os.access(cmd[0], os.X_OK):
            raise RuntimeError('Build the MN5 server first with python3 native/build.py')
        for flag, key in [('interactive', 'MN5_INTERACTIVE_V1'), ('refresh_drafts', 'MN5_REFRESH_V1')]:
            if getattr(args, flag, False):
                import mmap
                with open(cmd[0], 'rb') as exe, mmap.mmap(exe.fileno(), 0, access=mmap.ACCESS_READ) as data:
                    if data.find(key.encode()) == -1:
                        raise RuntimeError('Rebuild with python3 native/build.py for parallel scheduling')
                env[key] = '1'
        if getattr(args, 'writers', False):
            import writers
            writers.verify_binary(Path(cmd[0]))
            env['MN5_WRITERS'] = str(writers.prepare(args.root))
            if args.action != 'serve':
                cmd.append('--no-prefix-reuse')
        if args.vector and args.scale:
            env.update(MN5_VECTOR=str(args.vector.resolve()), MN5_SCALE=str(args.scale))
            # Interactive sessions share only the current process's fixed profile.
            # No disk KV or slot persistence is configured by this launcher.
            if args.action != 'serve':
                cmd.append('--no-prefix-reuse')
        if args.action == 'fit':
            env['MN5_CAPTURE'] = str(args.snapshot)
            cmd.append('--no-prefix-reuse')
    return cmd, env


def trial(args, arm, workers, run, folder, write):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    launch, env = launch_config(args, arm, workers, port)
    launch += ['--request-log-jsonl', str(folder / f'{arm}-{workers}-{run}.jsonl')]
    meta = dict(arm=arm, workers=workers, run=run, capacity=args.capacity)
    with (folder / f'{arm}-{workers}-{run}.log').open('x') as log:
        proc = subprocess.Popen(launch, stdout=log, stderr=subprocess.STDOUT,
                                env=env)
        try:
            deadline = time.monotonic() + 300
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    models = request(port, 'v1/models', timeout=3)['data']
                    if any(m['id'] == PROFILE['model'] and m['max_model_len'] == args.capacity
                           for m in models):
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f'NInfer startup failed, inspect {log.name}')
            def call(route, payload):
                return request(port, route, payload)
            if args.action == 'evaluate':
                from evaluate import evaluate
                for item in evaluate(call):
                    write(item)
                return
            if args.action == 'fit':
                steering.fit(call, args.snapshot, args.pairs, args.output, args.first, args.last, PROFILE['model'])
                return
            corpus = []
            minimum = max(size for size, _ in SUITES[args.suite])
            for start in range(0, len(args.text), 128000):
                chunk = args.text[start:start + 128000]
                corpus.extend(call('tokenize', dict(content=chunk, parse_special=False))['tokens'])
                if len(corpus) >= minimum:
                    break
            for size, limit in SUITES[args.suite]:
                if args.retrieval_only:
                    write(dict(meta, kind='retrieval', **retrieval(call, corpus, size, run, limit)))
                    continue
                rows = []
                for case in case_ids(args.suite, size, run):
                    ids = prompt(call, corpus, size, case)
                    row = measure(call, ids, limit, bool(PROFILE['arms'][arm][0]))
                    write(dict(meta, kind='request', case=case, **row))
                    rows.append(row)
                write(dict(meta, kind='summary', hardware=hardware(), prompt=size, requested=limit, **summarize(rows)))
                if args.suite in WIDE:
                    write(dict(meta, kind='retrieval', **retrieval(call, corpus, size, run)))
            try:
                passed = tool_probe(call)
            except (ValueError, KeyError, TypeError, IndexError, OSError):
                passed = False
            write(dict(meta, kind='tool', passed=passed))
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def hardware():
    info = dict(cpu_affinity=sorted(os.sched_getaffinity(0)))
    if shutil.which('nvidia-smi'):
        fields = 'name,driver_version,memory.total,memory.free,power.limit,power.draw,temperature.gpu,pcie.link.gen.current,pcie.link.width.current'
        probe = subprocess.run(['nvidia-smi', '--query-gpu='+fields, '--format=csv,nounits'],
                               text=True, capture_output=True, timeout=10)
        info['gpu'] = probe.stdout.splitlines()
    return info


def serve(args, *, prepare=False):
    args.capacity = 270336
    args.root = args.root.resolve()
    cmd, env = launch_config(args, getattr(args, 'draft', 'mtp2'), 12, args.port)
    weights = args.root / PROFILE['weights']
    if prepare and (not weights.exists() or not Path(cmd[0]).exists()):
        if not shutil.which('nvidia-smi') or 'GPU 0:' not in subprocess.run(
                ['nvidia-smi', '-L'], capture_output=True, text=True).stdout:
            raise RuntimeError('No NVIDIA GPU detected. Run ./mn5-server on the GPU host.')
        print('Preparing MN5 in', args.root, flush=True)
        install(args.root, True)
    else:
        if not args.native:
            verify_build(args.root)
        verify_weights(weights, PROFILE['sha256'], trust_cache=getattr(args, 'trust_cache', False))
    print(f'Starting MN5 on http://127.0.0.1:{args.port}/v1', flush=True)
    os.execve(cmd[0], cmd, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'runtime', 'prepare', 'corpus', 'serve', 'fit', 'run'])
    parser.add_argument('--port', type=int, default=8080, help='Local server port')
    parser.add_argument('--corpus', type=Path, help='UTF-8 benchmark text instead of corpus.txt')
    parser.add_argument('--root', type=Path, default=Path.home()/'.cache/mn5')
    parser.add_argument('--retrieval-only', action='store_true', help='Repeat only the context probes with a 4096-token answer budget')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--suite', choices=SUITES, default='256k', help='Benchmark suite (default: 256k)')
    parser.add_argument('--capacity', type=int, choices=[65536, 131072, 139264, 270336, 532480, 1048576])
    parser.add_argument('--arms', nargs='+', choices=PROFILE['arms'], help='Default: mtp2 for 256k, plain and mtp2 otherwise')
    parser.add_argument('--workers', type=int, nargs='+', choices=[8, 12, 16], default=[12])
    parser.add_argument('--runs', type=int, choices=range(1, 7), default=1)
    parser.add_argument('--native', action='store_true', help='Use the patched server even without steering')
    parser.add_argument('--writers', action='store_true', help='Enable the pinned rank-3 writer projection')
    parser.add_argument('--vector', type=Path)
    parser.add_argument('--scale', type=float, help='Projection strength in [-1,1], zero disables')
    parser.add_argument('--pairs', type=Path, default=HERE / 'pairs.json')
    parser.add_argument('--first', type=int, default=0)
    parser.add_argument('--last', type=int, default=31)
    session_options(parser)
    args = parser.parse_args()
    validate_sessions(parser, args)
    if args.writers:
        if args.action not in ('serve', 'run') or args.vector or args.scale is not None:
            parser.error('--writers requires serve or run and excludes --vector and --scale')
        args.native = True
    if args.vector or args.scale is not None:
        if args.action not in ('serve', 'run') or not args.vector or args.scale is None or not -1 <= args.scale <= 1:
            parser.error('Use --vector FILE and --scale between -1 and 1 with serve or run')
        steering.validate(args.vector)
        args.native = True
    if args.action == 'fit':
        if not args.output or args.output.exists() or Path(str(args.output)+'.json').exists():
            parser.error('fit requires a new --output FILE')
        if not 0 <= args.first <= args.last < steering.SITES:
            parser.error('Expected 0 <= first <= last <= 31')
        args.native = True
    args.root = args.root.resolve()
    if args.action in ('runtime', 'prepare'):
        install(args.root, args.action == 'prepare')
        return
    if args.action == 'corpus':
        prepare_corpus(args.root)
        return
    if args.action == 'fit':
        args.capacity = 8192
        check(args.root / PROFILE['weights'], PROFILE['sha256'])
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            args.snapshot = folder / 'snapshot'
            try:
                trial(args, 'plain', 12, 0, folder, print)
            except Exception:
                for log in folder.glob('*.log'):
                    print(log.read_text(errors='replace')[-2000:])
                raise
        return
    if args.action == 'serve':
        if not 1 <= args.port <= 65535:
            parser.error('Invalid TCP port')
        if args.arms or args.capacity or args.workers != [12] or args.suite != '256k':
            parser.error('serve uses the fixed 256K profile')
        serve(args)
        return
    if args.retrieval_only and args.suite not in WIDE:
        parser.error('Retrieval requires an extended context suite')
    if args.arms is None:
        args.arms = ['mtp2'] if args.suite == '256k' else ['plain', 'mtp2']
    cases = SUITES[args.suite]
    if args.capacity is None:
        args.capacity = max(n for n, _ in cases) + 8192 if args.suite in WIDE else 139264
    if any(n+k+4 > args.capacity for n, k in cases):
        parser.error('Capacity too small for prompt, output and MTP')
    variants = [(a, w) for a in args.arms for w in args.workers]
    if len(set(variants)) != len(variants):
        parser.error('Duplicate configuration')
    schedule = [(arm, workers, run) for run in range(args.runs)
                for arm, workers in (variants if run % 2 == 0 else variants[::-1])]
    if args.action == 'plan':
        print(json.dumps(dict(schedule=schedule, cases=cases, capacity=args.capacity,
                              requests=0 if args.retrieval_only else len(schedule)*sum(len(case_ids(args.suite, n, 0)) for n, _ in cases),
                              retrievals=len(schedule)*len(cases) if args.suite in WIDE else 0,
                              weights_bytes=PROFILE['bytes']), indent=2))
        return
    if not args.output:
        parser.error('run requires a new --output directory')
    path = args.corpus or args.root / 'corpus.txt'
    if not path.is_file():
        parser.error('Run the corpus command first or pass --corpus FILE')
    args.text = path.read_bytes().decode('utf-8')
    if not args.native:
        verify_build(args.root)
    check(args.root / PROFILE['weights'], PROFILE['sha256'])
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (args.output / 'results.jsonl').open('x') as out:
        def write(row):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            os.fsync(out.fileno())
            print(row, flush=True)
        write(dict(kind='plan', hardware=hardware(), profile=PROFILE, suite=args.suite, schedule=schedule,
                   retrieval_only=args.retrieval_only, native=args.native, scale=args.scale, writers=args.writers,
                   vector_sha256=hashlib.sha256(args.vector.read_bytes()).hexdigest() if args.vector else None,
                   corpus=hashlib.sha256(args.text.encode()).hexdigest()))
        for arm, workers, run in schedule:
            trial(args, arm, workers, run, args.output, write)


if __name__ == '__main__':
    main()
