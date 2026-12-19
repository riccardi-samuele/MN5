# Two Pi agents on MN5 — what to measure before tuning

19 December 2026. Companion to the [capacity and scheduling study](PARALLEL.md). Scope: one trusted operator, two independent conversations, one MN5 process, host experts, FP8 target cache and MTP2. This study used the installed Pi adapter offline and ran upstream C++ logic on CPU. All controller timings below are synthetic inputs. No GPU measurements or changes to the running service were made for this study.

**Decision.** Keep two native lanes as the first experiment. Cross two workload dimensions independently: how much history can be restored and whether the same two decoding slots have just served a different workload. A benchmark made only of identical warm pairs misses both failure modes.

## 1. What Pi sends

I ran the installed `@earendil-works/pi-ai` 0.82.1 OpenAI completions adapter with the [MN5 provider](pi_profile.py), a synthetic user message, a nonempty session ID and dummy credentials. Its `onPayload` hook inspected the serialized request and threw before transport. No prompt or key was sent. The adapter requested streaming usage in all four cases.

| Cache retention supplied to adapter | Session ID in body | Retention field | Explicit breakpoint |
| --- | --- | --- | --- |
| Default on this host | absent | absent | absent |
| short | absent | absent | absent |
| long | present as prompt_cache_key | 24h | absent |
| none | absent | absent | absent |

This describes the adapter before middleware or extensions. The server still applies its own policy when fields are absent. In particular, omitting a key does not turn off automatic reuse, and accepting a 24h hint does not establish a retention guarantee.

The [chat parser](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/serve/openai_chat_request.cpp#L1019-L1027) tests whether the key is nonempty. The [translator](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/serve/translate.cpp#L407-L414) adds a private end marker. The [Nano sequence core](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L3014-L3059) selects shared frontiers from a different marker kind. No evidence here establishes a per-user namespace or an improvement from enabling long retention. Keep the Pi default. Test the final cached-token count before proposing client changes.

## 2. When can two simultaneous requests share a cold prefix?

Consider A and B submitting the same repository followed by different instructions. There are three separate operations.

1. **Packing** combines independent short pieces in a forward pass. Nano [supports shared passes](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/executor.h#L99-L123). A multi-chunk span runs alone. For a common pending frontier the [packer](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L1597-L1658) can skip packing the follower so the leader can publish first.
2. **Publication** saves a state image at a selected [boundary](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L1712-L1723). A large identical substring after different agent instructions has no common token prefix there. Measure the first differing token after rendering, including tool order, system text, timestamps and paths.
3. **Late reuse** lets an already admitted B recheck the store [before a prefill step](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L1524-L1547). The check requires a new publication and `prefilled == reused`. Once B has processed fresh tokens this route closes. An available matching image must also restore successfully. An exact repeated ordinary prompt still needs its last token fed for logits.

Consequently, a cache hit at admission is an incomplete metric. Compare admission, final [usage.prompt_tokens_details.cached_tokens](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/serve/openai_chat_response.cpp#L179-L195) and [engine reuse](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/serve/generation_service.cpp#L978-L982). Final usage is accessible without internal instrumentation. Mark admission and publication timing as unknown unless traced. Exclude prior conversations using a fresh synthetic prefix per pair.

**Discriminating test.** Compare an ordinary pair, the same pair with a single explicit breakpoint on a stable text content part before the divergent task, and a negative control with an edit near the beginning. Keep the rendered token IDs identical between the first two arms. The [parser](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/serve/openai_chat_request.cpp#L332-L334) accepts `"prompt_cache_breakpoint":{"mode":"explicit"}` on a part. [Structural candidates](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/serve/openai_common.cpp#L230-L268) remain possible. Verify actual frontier placement. Do not move instructions or modify tool semantics just to increase hits.

For two 262,144-token rendered prompts with a 245,760-token common prefix, the ideal fresh work with one exact restore is 278,528 positions versus 524,288 without reuse, a **46.875% reduction in input positions**. This is a work bound for this pair. It omits copy cost, extra passes, decoding and stream latency. Track the sum of prompt tokens minus final cached tokens as a proxy and check against executed rows where available.

## 3. Where exact replay begins

On the pinned build [Nano cannot rewind a positive distance](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/executor.h#L122). A snapshot, host image or compatible live endpoint can still serve a request. The newer [executor](https://github.com/iamwavecut/ninfer-all/blob/33e6c98cdb83265fd685f24cf0250f6b89f3be7d/src/models/mistral5/executor.cpp#L2259-L2285) handles an exact held position. It cannot rewind to an arbitrary edit.

I ran [MessageCheckpoint](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/context_image_store.h#L99-L165) using a single synthetic long message, no other hints, kept frontiers or media, starting at zero. The [host path](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L846-L853) aligns this candidate to a completed prompt step to avoid another expert pass.

| Message end | Candidate | Step 16,384 | Step 8,192 | Step 2,048 |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 7,680 | 0 | 0 | 6,144 |
| 32,768 | 32,256 | 16,384 | 24,576 | 30,720 |
| 131,072 | 130,560 | 114,688 | 122,880 | 129,024 |
| 262,144 | 261,632 | 245,760 | 253,952 | 260,096 |

Zero means this helper supplies no extra interior checkpoint. Other states may exist. For a late edit at position 261,632 with only the aligned 245,760 image available, the gap to the edit is 15,872 positions. A normal append may reuse a newer endpoint. A real prompt has structural boundaries that can move every entry. The step is the actual span, independent of the requested chunk size.

The pinned [image cost estimate](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L924-L951) values prefill at 0.2 ms per token and two copies at 12 GB/s each. With [image bytes](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/executor.cpp#L1821-L1827) equal to 28,416,000 + 6,528 × positions, the shared-image test first passes at 24 positions. Other eligibility rules still apply, including a separate 1,024-token minimum for ordinary stored endpoints. At 262,144 positions the nominal image is 1,659.10 MiB and the formula prices a round trip at 290 ms. Shared host pages can reduce copying. This heuristic does not know the probability of another agent returning or the incremental saving over an existing nearby checkpoint.

[FrontierReplay](https://arxiv.org/abs/2611.26020) proposes recording a short recurrent input window to reconstruct a known boundary without splitting the forward pass. [Sparse Prefix Caching](https://arxiv.org/abs/2605.05219) optimizes exact checkpoint placement over observed overlap depths. Start with existing markers. Consider replay windows only if traces show repeated lost prefixes and expensive extra expert passes. [Compression of resting states](https://arxiv.org/abs/2612.07603) is lower priority here. Halving the recurrent portion of a full standalone image saves only about 13.55 MiB. Reassess when many images share most of their attention pages.

## 4. A controller can keep yesterday's winner

The [one-draft limit with two decoders](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L2163-L2179) was motivated in the source by Gemma 4 measurements on a 3090. Its optimality for Nano on a 5090 remains open. Test the existing policy first. The gate below makes a separate choice between speculation and plain decoding.

I drove the real [BatchSpeculationGate](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/contract/mtp_adaptive.h#L726-L890) on CPU. The same results occurred on pinned 03df1d0 and release 33e6c98. Each eligible step commits three tokens in speculative mode or two in plain mode across two decoders. The test only feeds back the outcome of the mode actually selected.

| Synthetic workload | MTP step | Plain step | Faster mode |
| --- | ---: | ---: | --- |
| A | 20 ms | 20 ms | MTP, 150 vs 100 tok/s |
| B | 18 ms | 8 ms | Plain, 250 vs 166.7 tok/s |
| C | 24 ms | 10 ms | Plain, 200 vs 125 tok/s |
| D | 10 ms | 10 ms | MTP, 300 vs 200 tok/s |

| History at two rows | New workload | Steps until first mode switch | Plain steps before switch or test end |
| --- | --- | ---: | ---: |
| Fresh | B | 21 | 5 |
| 64 steps of A | B | None in 8,192 | 0 |
| 64 steps of C | D | 29 | 20 |
| 256 steps of C | D | 102 | 93 |
| 1,024 steps of C | D | 367 | 358 |
| 4,096 steps of C | D | 1,400 | 1,391 |

**Why the asymmetry?** While MTP exceeds the previously measured plain rate by more than 10%, the pinned controller can skip a fresh plain probe. In B, 166.7 still beats the old 100, even though a fresh plain probe would give 250. In the opposite direction the interval between probes can grow as earlier probes keep losing. The newer release [renews the one-row gate on request change](https://github.com/iamwavecut/ninfer-all/blob/33e6c98cdb83265fd685f24cf0250f6b89f3be7d/src/runtime/engine/sequence_core.cpp#L2305-L2309). The [renewal](https://github.com/iamwavecut/ninfer-all/blob/33e6c98cdb83265fd685f24cf0250f6b89f3be7d/src/runtime/contract/mtp_adaptive.h#L925-L929) targets row count one. The two-row trace still reproduces.

These are deliberately chosen counterexamples. They establish sensitivity to prior observations. They do not establish that these rates, transitions or losses occur on a 5090. The real gate [only learns on eligible steps](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L2281-L2345). Pending grammar masks, mixed plain and speculative rows, or exhausted output budgets can change eligibility. Record eligible steps separately from tokens and wall time.

[CurveK](https://arxiv.org/abs/2612.05252) motivates cost estimates by draft position. [Nightjar](https://arxiv.org/abs/2512.22420) adapts speculation to load. Here the immediate question at two rows is whether to draft at all. Run the same short coding pair both fresh and immediately after two deep sessions, then reverse the order. Include high-copy edits and low-copy prose, fixed output budgets, explicit plain controls and a separate tool-schema arm. Check the first 128 eligible steps and the full response. Use a matched prefix-cache control because a fresh process also clears useful state. If prior workload consistently hurts, compare a bounded re-probe on pair turnover against the existing gate. Account for probe cost and avoid resetting on every short tool call.

## Reproduction on CPU

In a clean NInfer-all source tree at either revision, compile the following as C++20 with `-Isrc`. This isolated test requires no weights or CUDA device. A zero switch count means the 8,192-step observation window ended.

```cpp
#include "runtime/contract/mtp_adaptive.h"
#include <iostream>

int main() {
    for (bool ab : {true, false}) {
        for (int warm : {0, 64, 256, 1024, 4096}) {
            ninfer::runtime::BatchSpeculationGate gate;
            auto observe = [&](double mtp, double plain) {
                bool draft = gate.speculates(2);
                gate.observe(2, draft ? 3 : 2, draft ? mtp : plain);
                return !draft;
            };
            for (int i = 0; i < warm; ++i)
                observe(ab ? .020 : .024, ab ? .020 : .010);
            auto before = gate.switches(2);
            int steps = 0, plain = 0;
            while (steps < 8192 && gate.switches(2) == before) {
                plain += observe(ab ? .018 : .010, ab ? .008 : .010);
                ++steps;
            }
            std::cout << (ab ? "AB " : "CD ") << warm << ' ' << steps
                      << ' ' << plain << ' ' << gate.switches(2) - before << '\n';
        }
    }
}
```

For the checkpoint table use the pinned revision and include `runtime/engine/context_image_store.h` with C++20, the source and public include directories, and NVTX headers. For each end position call `ninfer::runtime::MessageCheckpoint::at({}, end, {}, {})`, then `ninfer::runtime::MessageCheckpoint::on_steps(candidate, {}, {}, step, 0)`. The upstream CPU tests `tests/test_admission_policy.cpp` and `tests/models/qwen3_5/test_mtp_adaptive.cpp` also passed on the pinned checkout. These cover shared components. They do not exercise Nano GPU generation.

## Order of the first dedicated GPU run

1. **Isolation first.** Distinct markers and tools, deliberate cancellation, independent stream accounting and both client orders. Stop on any cross-session content or corrupt state.
2. **Cold fork.** Two identical long prefixes with distinct tails, with and without a structural marker. Compare to disjoint prompts. Determine whether B restored a published image before spending engineering time on a new cache.
3. **Live interruption.** Issue an unrelated deep prompt while A streams. Record actual span length, A's longest pause and B's progress. Keep full spans in uncontended operation as the control.
4. **Workload transitions.** Hold capacity at two, vary history, and compare paired results to plain decoding. Investigate controller aging only if the effect survives matched cache and depth controls.
5. **Tool returns and overflow.** Let one agent wait outside the engine while a third takes its place. Measure restoration versus replay and verify that the returning agent cannot starve the long request. Apply the [promotion criteria](PARALLEL.md#reproducible-decision-protocol) before changing defaults.
