# Running parallel Pi sessions on MN5

19 December 2026. Single RTX 5090, EPYC 9334 host, PCIe 5.0 x16, CUDA 13.4, pinned NInfer-all 03df1d0 with the native rank-three writer projection enabled, host experts, automatic DMA, 12 expert CPU threads, FP8 targets and a 270,336-position limit per slot. This is a small engineering screen on one rental. The published 208.06 tok/s single-stream result used a different host and workload.

Start with `./mn5-server --sessions 2 --interactive --writers` after the [native build](STEERING.md#build-on-the-gpu-host). The stock binary supports `--sessions 2` without these native flags. Leave the default at one for solo use. One process multiplexes separate histories from independent Pi clients. Sessions have individual contexts and share the same model and cache policy.

## What changed inside the engine

- **Prompt scheduling.** While another slot decodes, start with a 2,048-token upper bound on text prefill. Halve it down to 512 after a full step takes over 400 ms. Double it up to 2,048 after three full steps below 150 ms. Preserve earlier state boundaries and restore large spans when no stream competes. Limit the wait to 128 decode rounds per step while a response has more than 256 tokens left in its budget. If all active responses are near their limits, allow up to 256 rounds before interrupting them for a large prefill. Scheduler wall time is a proxy for completed GPU work. This heuristic offers no hard latency guarantee.
- **Shared work.** For two reusable text prompts in prefill, compare token IDs and place a common boundary before their private anchors when the new request stands to save at least 2,048 positions. Avoid packing the follower into the leader's tail before the state has been published. The existing host store checks the prefix again before restore. Cancellation leaves the other request free to continue. Cache misses remain possible after late arrival or eviction.
- **Repeat requests.** If the only anchor would have been at the very end of a reusable long text prompt, retain the position just before its last token. Refeeding that last token produces logits. Existing earlier template boundaries take priority. Changes to batch shape and prefill boundaries can change rounding, generated text and stop length.
- **Optional draft refresh.** `--refresh-drafts` restarts the multi-row speculation decision after 256 eligible steps per row count. The CPU counterexample in [the trace study](PARALLEL_TRACES.md) produced zero plain steps out of 8,192 after the transition with the original gate and 7,209 with refresh. This is a synthetic regression check. Keep refresh off unless a matched workload demonstrates a benefit.

## Reproduce

Run the following on an otherwise idle GPU host in the MN5 checkout. Use the same build, steering profile and machine throughout. Restart the server between configurations and keep logs separate. The benchmark sends synthetic requests and changes the in-memory cache.

```bash
./mn5 --status
python3 parallel_checks.py
python3 parallel.py --runs 3
python3 parallel.py --fork-delay 0.2 --runs 2
python3 parallel.py --fork-delay 2.4 --runs 2
python3 mn5.py corpus
python3 parallel.py --deep ~/.cache/mn5/corpus.txt
python3 parallel.py --deep ~/.cache/mn5/corpus.txt --sustain --tokens 2048
# On a four-slot server
python3 parallel.py --deep ~/.cache/mn5/corpus.txt --sustain --tokens 2048 --clients 4
```

The check simulates tool responses without executing a filesystem tool. It starts one more client than available slots, disconnects a stream, checks a survivor, waits for idle slots and submits another request. The short benchmark reports JSON lines with client-side times in seconds. First visible text excludes reasoning. Streaming gaps measure the time between visible deltas within a response. The overlap measure is the intersection of visible intervals. Prompt variations from random identifiers can change rendered lengths slightly.

The deep tests use disjoint slices of the [public CPython corpus](BENCHMARKS.md). Retrieval checks three markers per client, disables reuse and allows a natural stop. Sustained mode primes each exact prompt separately, submits cases 3 and 4 together (plus 0 and 1 for four clients) and times the pair from first submission to last completion, including local HTTP overhead and residual prefill. Priming time is excluded. It exits unsuccessfully on insufficient reuse or early stop after printing the observed counts. Aggregate rate divides both output counts by the same wall interval. Per-request decode counters cover different intervals.

## 256K results

Each conversation used 262,144 input tokens. The fixed-length runs below used public CPython prompts, 2,048 generated tokens **per client**, and two active decoding slots. The server reused 262,143 prompt tokens on each side. Its throughput log reported batch size 2.00 during overlap.

| Run | Client A decode, tok/s | Client B decode, tok/s | Pair wall time | Aggregate output per wall second |
| --- | ---: | ---: | ---: | ---: |
| 1 | 116.12 | 112.70 | 18.369 s | 222.98 |
| 2 | 116.19 | 112.69 | 18.400 s | 222.61 |

With the same 2,048-token budget and cached prompts, disabling speculation produced 177.33 aggregate tok/s in 23.10 s. Explicit MTP1 produced 222.51 tok/s in 18.41 s. The first MTP1 client disconnected from the measurement shell before its output was saved, so the table data uses a clean repeat. MTP2 and MTP1 were effectively tied with two decoders. This is consistent with the engine's one-draft ceiling at two rows. MTP2 retains the option to draft twice when one client is idle.

At a 4,096-token cap, A reached the limit and B stopped naturally at 3,157 twice. Those runs delivered 225.93 and 226.43 tokens per wall second. They are excluded from the fixed-length table. The previous checkpoint implementation restored 245,760 tokens and finished two full 4,096-token responses in 46.70 s. The output lengths differ, so a wall-time speedup would conflate changes.

A separate correctness test used random identifiers at 5%, 50% and 95% of each disjoint document, temperature zero, seed 42, a 4,096-token budget and reuse enabled. The cold pair took 70.76 s. An immediate identical repeat took 2.83 s with one input token recomputed per client. Both runs returned exactly the six requested values, without truncation or a foreign identifier in either response. Each run generated 332 and 319 tokens. The time difference is the benefit of already having the exact prompts resident, not a prediction for edited repositories. The separate cache-disabled baseline on two stock-scheduled lanes also passed exact retrieval in 69.55 s.

## Short and shared prompts

Each short test asked for 512 output tokens per client. In the mixed case B submitted about 32K fresh tokens after A's first visible text. The fork test gave both clients the same roughly 32K system message followed by different private instructions. It used a fresh shared identifier for each pair.

Enabling two lanes alone made the shared-prompt workload slower. In the two initial trials both clients processed the whole prefix, and one visible stream paused for as much as 1.26 s. The first scheduling patch missed reuse in one of three follow-up trials. A follower could have a private checkpoint earlier than the shared boundary. Packing fresh rows could then prevent a late restore. The updated policy protects the follower while the common prefix is being published. Six further trials with B delayed by 0, 0.2 or 2.4 s, twice each, all restored over 32K positions and passed both marker checks. Median wall time was 7.47 s. These trials preceded the final exact-repeat anchor adjustment.

| Workload | One slot | Two original slots | Two interactive slots | Last client to show text, one → interactive |
| --- | ---: | ---: | ---: | ---: |
| Short pair | 4.09 s | 3.38 s | 3.69 s | 2.62 → 1.00 s |
| Mixed arrival | 7.77 s | 7.80 s | 8.19 s | 5.72 → 5.95 s |
| Shared prefix | 7.90 s | 12.55 s | 7.68 s | 6.37 → 4.78 s |

Times are median pair wall times for two baseline trials per configuration and three final trials. The last column takes the slower client's own time to first visible text in each pair, then its median. The final short and shared streams overlapped visibly for a median 2.67 and 2.87 s. Mixed streams did not overlap. The short-tail adjustment reduced the worst observed mixed visible gap from 366 to 25 ms. Mixed completion still regressed 5.4% versus the earlier one-slot run. The profiles ran at different times on a shared host. This misses the proposed 5% threshold, so parallelism stays opt-in. The final launch also passed a two-process Pi smoke test over SSH with distinct expected replies.

## Four slots

The server reported 7,166 MiB maximum sequence state across four slots. In one short test, four 512-token streams overlapped visibly for 5.08 s and finished in 6.52 s (314.27 total output tokens per wall second). Five simulated tool exchanges across four slots passed. The disconnect test completed with a correct surviving response and a successful subsequent request. These are smoke checks within one trust domain.

Four disjoint 262,144-token prompts fit concurrently, for 1,048,576 positions across four separate histories. Priming the four inputs one at a time took roughly 133 seconds of server processing. All four clients then reused 262,143 positions each and produced 1,024 tokens each in 17.98 s together (227.84 aggregate tok/s, 57.80–57.86 server decode tok/s per request). The four-slot run enabled the optional refresh flag. Four simultaneous decoding rows already suppress drafting in upstream NInfer, so this is not evidence that refresh improved performance.

With 2,048 output tokens per client, four warm requests finished in 35.91 s (228.13 aggregate tok/s, 57.34–57.36 per request). Two clients finished in about 18.4 s at nearly the same aggregate rate. The extra prompts and the refresh setting differ. Prefer two slots for interactive latency on this host. Use four when avoiding a queue matters more than individual decoding speed.

The separate four-client cold retrieval run reached four active slots, processed all 1,048,576 input positions without reuse and returned all 12 markers exactly in 141.09 s. The clients generated 324, 309, 191 and 191 tokens. This test verifies capacity and answer ownership. It does not imply four simultaneous cold prefills run at the speed of one.

## Interpreting the data

[Per-client CSV](benchmarks/parallel.csv) · [Deep retrieval observations](benchmarks/parallel-retrieval.json)

The CSV repeats group metrics on each client row. Group by profile, case and trial before aggregating. Times use seconds. Blank counters were unavailable or inapplicable. Profiles identify launch and patch stages:

- `single` and `dual` use the original native writer build with one and two slots respectively.
- `peer-fix` uses commit 7e126de with two interactive slots. The six fork observations include staggered arrivals. The deep observation predates the exact-repeat adjustment.
- `anchor` and `interactive` use the two-slot scheduler with the default MTP2 ceiling. The deep tests and the four-slot tests preceded the final change to the prefill delay for short tails. That delay applies only when prefill competes with decoding. `plain` disables MTP and `mtp1` caps it at one draft.
- `before-tail` measures the two-slot scheduler before the short-tail rule. `interactive` includes the rule.
- `quad` and `quad2048` use four interactive slots with draft refresh enabled. The last two prompts add cases 0 and 1 to the two-client set.

No claims about population p95 latency or speed on other hosts follow from this sample. The [full qualification plan](PARALLEL.md#reproducible-decision-protocol) calls for repeated launches, additional workload classes and longer tests before any change to the default.
