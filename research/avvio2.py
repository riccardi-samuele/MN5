"""Esercita i percorsi MN5 con artefatti sintetici in /tmp, senza rete, GPU o server."""
import argparse
from contextlib import redirect_stdout
from dataclasses import dataclass
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
import random
import runpy
from statistics import median
import sys
import tempfile
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
import mn5

MIB = 1 << 20
BINARY = b'MN5_INTERACTIVE_V1'
ARCHIVE = b'synthetic runtime'
WEIGHTS = b'synthetic model' * 8192
VERSION = f"ninfer-serve {mn5.PROFILE['release']}+03df1d0"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def response(data, offset=0):
    stream = BytesIO(data[offset:])
    stream.status = 206 if offset else 200
    stream.headers = {'Content-Length': str(len(data) - offset),
                      'Content-Range': f'bytes {offset}-{len(data)-1}/{len(data)}'}
    return stream


@dataclass
class Counts:
    downloads: int = 0
    full_reads: int = 0
    versions: int = 0
    installs: int = 0
    launches: int = 0
    arms: tuple = ()


def trace(initial, *actions):
    """Esegue i comandi nello stesso spazio di prova. Ogni chiamata riparte da zero."""
    counts = Counts()
    profile = dict(mn5.PROFILE, weights='sample.ninfer', bytes=len(WEIGHTS), sha256=sha(WEIGHTS),
                   archive='sample.tar.zst.001', archive_sha256=sha(ARCHIVE), server_sha256=sha(BINARY))
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp, redirect_stdout(StringIO()):
        root = Path(tmp)
        weights, stock = root / profile['weights'], root / 'sample/ninfer-serve'
        native = root / ('source-' + mn5.steering.REV) / 'build/apps/ninfer-serve'
        (root / 'corpus.txt').write_text('synthetic')
        for part in initial:
            if part == 'weights':
                weights.write_bytes(WEIGHTS)
                mn5.verify_weights(weights, profile['sha256'])
            elif part == 'replace':
                other = root / 'copy'
                other.write_bytes(WEIGHTS)
                other.replace(weights)
            elif part in ('stock', 'native'):
                path = stock if part == 'stock' else native
                path.parent.mkdir(parents=True)
                path.write_bytes(BINARY)
                path.chmod(0o700)
            else:
                raise ValueError(part)

        check = mn5.check

        def verify(path, digest):
            if path == weights:
                counts.full_reads += 1
            check(path, digest)

        def download(request, **kwargs):
            counts.downloads += 1
            return response(WEIGHTS)

        def command(cmd, **kwargs):
            if cmd[0] == 'nvidia-smi':
                return SimpleNamespace(stdout='GPU 0: simulated')
            if cmd[0] == 'curl':
                (root / (profile['archive'] + '.part')).write_bytes(ARCHIVE)
            elif cmd[0] == 'tar':
                stock.parent.mkdir(exist_ok=True)
                stock.write_bytes(BINARY)
                counts.installs += 1
            else:
                raise ValueError(cmd[0])

        def version(cmd, **kwargs):
            if cmd != [stock, '--version']:
                raise ValueError(cmd)
            counts.versions += 1
            return VERSION

        def launch(*args):
            counts.launches += 1

        def trial(args, arm, workers, run, folder, write):
            counts.arms += (arm,)
            counts.launches += 1

        commands = SimpleNamespace(run=command, check_output=version, STDOUT=-2)
        disk = SimpleNamespace(which=lambda name: name,
                               disk_usage=lambda path: SimpleNamespace(free=8 * mn5.GIB))
        with (patch.dict(mn5.os.environ, {'HOME': tmp}, clear=True),
              patch.object(mn5, 'PROFILE', profile), patch.object(mn5, 'check', verify),
              patch.object(mn5, 'subprocess', commands), patch.object(mn5, 'shutil', disk),
              patch.object(mn5.urllib.request, 'urlopen', download),
              patch.object(mn5.os, 'execve', launch), patch.object(mn5, 'trial', trial),
              patch.object(mn5, 'hardware', return_value={})):
            for i, action in enumerate(actions):
                if action not in ('server', 'prepare', 'runtime', TRUST, NATIVE, PAIR, *SPLIT):
                    raise ValueError(action)
                options = action.split()
                server = options[0] == 'server'
                if server:
                    options.pop(0)
                elif options[0] == 'run':
                    options += ['--output', str(root / f'out{i}')]
                with patch.object(sys, 'argv', ['mn5', '--root', tmp, *options]):
                    if server:
                        runpy.run_path(str(ROOT / 'mn5-server'))
                    else:
                        mn5.main()
    return counts


def measure(mib=16, rounds=5):
    """Tempi in ms su dati già in memoria. Include l'fsync di MN5 per le nuove copie."""
    data = random.Random(42).randbytes(mib * MIB)
    digest, prefix = sha(data), len(data) * 3 // 4
    modes = ['fresh', '206', '200', 'sha', 'receipt']
    samples = {mode: [] for mode in modes}
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp, redirect_stdout(StringIO()):
        path = Path(tmp) / 'sample.ninfer'
        for i in range(rounds):
            first = i % len(modes)
            for mode in modes[first:] + modes[:first]:
                if mode in ('sha', 'receipt'):
                    path.write_bytes(data)
                    mn5.verify_weights(path, digest)
                    start = perf_counter_ns()
                    mn5.verify_weights(path, digest, trust_cache=mode == 'receipt')
                    elapsed = perf_counter_ns() - start
                else:
                    path.unlink(missing_ok=True)
                    if mode != 'fresh':
                        path.with_suffix('.ninfer.part').write_bytes(data[:prefix])
                    stream = response(data, prefix if mode == '206' else 0)
                    with patch.object(mn5.urllib.request, 'urlopen', return_value=stream) as get:
                        start = perf_counter_ns()
                        mn5.fetch_weights('https://example.invalid/', path, digest, len(data))
                        elapsed = perf_counter_ns() - start
                        expected = None if mode == 'fresh' else f'bytes={prefix}-'
                        if get.call_count != 1 or get.call_args.args[0].get_header('Range') != expected:
                            raise ValueError('Intervallo inatteso')
                mn5.check(path, digest)
                samples[mode].append(elapsed / 1e6)
    return samples


TRUST = 'server --trust-cache'
NATIVE = TRUST + ' --sessions 2 --interactive'
PAIR = 'run --suite smoke --runs 3 --arms plain mtp2'
SPLIT = tuple('run --suite smoke --arms ' + arm for arm in ('plain', 'mtp2', 'mtp2', 'plain', 'plain', 'mtp2'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--time', action='store_true', help='Misura anche file locali da 16 MiB')
    args = parser.parse_args()
    both = ('weights', 'stock')
    cases = [
        ('vuota', (), ['server']),
        ('prepare + avvio', (), ['prepare', 'server']),
        ('prepare + trust', (), ['prepare', TRUST]),
        ('entrambi + trust', both, [TRUST]),
        ('copia nuova + trust', (*both, 'replace'), [TRUST]),
        ('pesi + trust', ('weights',), [TRUST]),
        ('pesi + runtime + trust', ('weights',), ['runtime', TRUST]),
        ('nativo senza pesi', ('native',), [NATIVE]),
        ('nativo con pesi', ('native', 'weights'), [NATIVE]),
        ('sei run separati', both, SPLIT),
        ('sei prove in un run', both, [PAIR]),
    ]
    print('Percorso                   GET pesi   SHA extra   Versioni   Estrazioni   Avvii')
    for title, initial, actions in cases:
        c = trace(initial, *actions)
        print(f'{title:26} {c.downloads:8} {c.full_reads:11} {c.versions:10} {c.installs:12} {c.launches:7}')
    if args.time:
        print('File da 16 MiB, tempi in ms')
        for name, times in measure().items():
            print(f'{name:8} mediana {median(times):8.3f}   ' + ' '.join(f'{x:.3f}' for x in times))


if __name__ == '__main__':
    main()
