"""Build a dedicated SM120a server from the exact NInfer-all source revision."""
import argparse
from pathlib import Path
import shutil
import subprocess

REV = '03df1d06a62860dc10dacfdbb822c17b4684e7e3'
HERE = Path(__file__).resolve().parent


def patch(root):
    folder = root / 'src/models/mistral5'
    for name in ('project.cuh', 'steering.h', 'writers.cuh', 'writer_launch.cuh'):
        shutil.copyfile(HERE / name, folder / ('mn5_' + name))
    for file in ('executor.cpp', 'kernels.cu'):
        rel = 'src/models/mistral5/' + file
        src = subprocess.check_output(['git', 'show', REV + ':' + rel], cwd=root, text=True)
        if file == 'kernels.cu':
            src += '\n#include "mn5_project.cuh"\n#include "mn5_writers.cuh"\n#include "mn5_writer_launch.cuh"\n'
        else:
            edits = [
                ('#include <utility>', '#include <utility>\n#include "mn5_steering.h"'),
                ('struct Executor::Impl {', 'struct Executor::Impl {\n    Mn5Steering mn5;'),
                ('        const auto layer = [&](const Layer& l, float* residual,',
                 '        int site = 0, block = -1;\n        const auto layer = [&](const Layer& l, float* residual,'),
                ('kernels::write(residual, l.mixer, y, nullptr, n, stream);',
                 'mn5.write(block, residual, l.mixer, y, nullptr, n, stream);'),
                ('for (const Layer& l : model.layers) {\n            decoded.clear();',
                 "for (const Layer& l : model.layers) {\n            if (l.kind != '-') { ++block; }\n            decoded.clear();"),
                ('kernels::write(residual, l.ffn, y, l.bank >= 0 ? routed : nullptr, n, stream);',
                 'mn5.write(block, residual, l.ffn, y, l.bank >= 0 ? routed : nullptr, n, stream);\n'
                 '            mn5.after(site, residual, n, stream);'),
                ('limit - n + row + m);\n            }\n        }\n        keeps_decoded',
                 "limit - n + row + m);\n            }\n            if (l.kind == '-' || l.bank >= 0) { ++site; }\n        }\n        keeps_decoded"),
                ('        seq.position += std::uint32_t(input.size());',
                 '        if (prompting) { mn5.save(stream); }\n        seq.position += std::uint32_t(input.size());')]
            for old, new in edits:
                if src.count(old) != 1:
                    raise RuntimeError('Unexpected executor layout: ' + old)
                src = src.replace(old, new)
        (root / rel).write_text(src)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home()/'.cache/mn5')
    parser.add_argument('-j', type=int, default=4)
    args = parser.parse_args()
    root = args.root.resolve() / ('source-' + REV)
    root.mkdir(parents=True, exist_ok=True)
    def run(*cmd):
        subprocess.run(cmd, cwd=root, check=True)
    if not (root / '.git').exists():
        if any(root.iterdir()):
            parser.error('Expected an empty build folder')
        run('git', 'init', '-b', 'main')
        run('git', 'fetch', '--depth=1', 'https://github.com/iamwavecut/ninfer-all.git', REV)
        run('git', 'merge', '--ff-only', 'FETCH_HEAD')
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip() != REV:
        parser.error('Unexpected source revision')
    patch(root)
    run('bash', 'scripts/fetch-media-sources.sh')
    run('cmake', '-S', '.', '-B', 'build', '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_CUDA_ARCHITECTURES=120a', '-DBUILD_TESTING=OFF',
        '-DNINFER_BUILD_APPS=ON', '-DNINFER_BUILD_BENCHMARKS=OFF')
    run('cmake', '--build', 'build', '--parallel', str(args.j), '--target', 'ninfer-serve')
    run('build/apps/ninfer-serve', '--version')


if __name__ == '__main__':
    main()
