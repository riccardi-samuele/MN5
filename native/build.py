"""Build a dedicated SM120a server from the exact NInfer-all source revision."""
import argparse
from pathlib import Path
import shutil
import subprocess

REV = '03df1d06a62860dc10dacfdbb822c17b4684e7e3'
HERE = Path(__file__).resolve().parent


def patch_parallel(root):
    folder = root / 'src/runtime/engine'
    shutil.copyfile(HERE / 'parallel.h', folder / 'mn5_parallel.h')
    share = (HERE / 'share.inc').read_text()
    edits = {
        'engine/sequence_core.cpp': [
            ('#include "runtime/engine/mistral5_core.h"',
             '#include "runtime/engine/mn5_parallel.h"\n#include "runtime/engine/mistral5_core.h"'),
            ('    runtime::BatchSpeculationGate batch_gate;',
             '    mn5_parallel::Policy mn5_policy{std::is_same_v<Instance, Mistral5Instance>};\n'
             '    runtime::BatchSpeculationGate batch_gate;'),
            ('        // Shared prefixes worth an image of their own: a declared or structural boundary.','''        // An ordinary repeat must feed its last token for logits. An endpoint
        // at prompt_n cannot serve it, forcing a replay from a much older image.
        if (impl_->mn5_policy.interactive && impl_->reuse_prefixes && request->reusable &&
            !request->disposable && !options.execution.branches && request->media.empty() &&
            request->anchor_at == prompt_n && prompt_n >= 2048) {
            request->anchor_at = prompt_n - 1;
        }
        // Shared prefixes worth an image of their own: a declared or structural boundary.'''),
            ('    bool admit() {', share + '    bool admit() {'),
            ('        r.seen_publication = store.publication();\n        place_departure(r, reused);',
             '        r.seen_publication = store.publication();\n        place_departure(r, reused);\n'
             '        mn5_share(r);'),
            ('        return std::min(instance.executor->prompt_step(), until - r.prefilled);',
             '''        const auto n = std::min(instance.executor->prompt_step(), until - r.prefilled);
        if (!mn5_policy.interactive || r.branches || !r.media.empty()) return n;
        const bool competing = std::any_of(slots.begin(), slots.end(), [](const Slot& s) {
            return s.request && s.request->decoding;
        });
        return mn5_policy.size(n, competing);'''),
            ('        return prefill_delay(decode_rounds_per_prefill, instance.executor->options().prefill_chunk,',
             '''        // Keep the cadence separate from the maximum uninterrupted GPU work.
        // Otherwise reducing a step also multiplies its frequency under contention.
        if (mn5_policy.interactive && !r.branches && r.media.empty()) {
            const auto span = std::min(instance.executor->prompt_step(), prefill_state_at(r) - r.prefilled);
            const auto delay = prefill_delay(decode_rounds_per_prefill,
                                             instance.executor->options().prefill_chunk, span);
            if (delay <= 128u) return delay;
            // Keep the original cadence for short tails. Never postpone a
            // prefill indefinitely when new short requests join the batch.
            for (const Slot& s : slots) {
                if (!s.request || !s.request->decoding) continue;
                const auto& active = *s.request;
                if (active.output.model_token_budget_remaining(active.budget->remaining()) > 256u)
                    return 128u;
            }
            return std::min(256u, delay);
        }
        return prefill_delay(decode_rounds_per_prefill, instance.executor->options().prefill_chunk,'''),
            ('                shared_prefill_step(prefilling);',
             '''                const bool timed = decoding && mn5_policy.interactive &&
                                   !prefilling->branches && prefilling->media.empty();
                const auto before = prefilling->prefilled;
                const auto begin = timed ? Clock::now() : Clock::time_point{};
                shared_prefill_step(prefilling);
                if (timed && prefilling->prefilled > before && prefilling->reused <= before) {
                    mn5_policy.observe(prefilling->prefilled - before, seconds(begin, Clock::now()));
                }'''),
            ('            if (shares_store(*request)) { continue; }',
             '            if (shares_store(*request) || mn5_pending(*lead, *request)) { continue; }'),
            ('        if (batch_gated && !batch_gate.speculates(decoding)) {',
             '        if (batch_gated && mn5_policy.reprobe(decoding)) batch_gate.mn5_restart(decoding);\n'
             '        if (batch_gated && !batch_gate.speculates(decoding)) {')],
        'contract/mtp_adaptive.h': [
            ('class BatchSpeculationGate final {\npublic:',
             '''class BatchSpeculationGate final {
public:
    void mn5_restart(std::size_t rows) {
        if (rows >= 2 && rows <= gates_.size()) {
            gates_[rows - 1] = SpeculationGate{};
            gates_[rows - 1].start(true, false);
        }
    }''')]}
    for rel, changes in edits.items():
        name = 'src/runtime/' + rel
        src = subprocess.check_output(['git', 'show', REV + ':' + name], cwd=root, text=True)
        for old, new in changes:
            if src.count(old) != 1:
                raise RuntimeError('Unexpected scheduler layout: ' + old)
            src = src.replace(old, new)
        if (root / name).read_text() != src:
            (root / name).write_text(src)


def patch(root):
    patch_parallel(root)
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
