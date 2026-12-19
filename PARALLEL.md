# Concurrent Pi sessions on one RTX 5090

See [two-agent traces and CPU experiments](PARALLEL_TRACES.md) for Pi request behavior, checkpoint alignment and workload-dependent speculation.

Research note, 19 December 2026. A session is a conversation maintained by a client. A lane is an active generation inside one server. Several Pi processes can share a one-lane server and still spend most of their time waiting if their model calls overlap.

## Implementation status

The launcher now supports `--sessions 2` and `--sessions 4`. See [usage](README.md#parallel-sessions) and [GPU results](PARALLEL_RESULTS.md). The design and thresholds below were recorded before the trials.

## Proposed first implementation

Keep the current one-lane 256K profile as the reference. Give two lanes the first engineering trial. Start one engine and keep the existing loopback address, SSH transport, model ID and Pi provider. Maintain histories in the clients. Configure capacity at startup. Allow the engine to batch ready decode rows as requests enter and leave. Never start a second copy of the model on the same GPU.

Test 270,336 positions **per lane** before reducing context. With 262,144 prompt tokens this leaves 8,192 output positions for reasoning, control tokens, tools and text. Count the rendered template and tool schemas in the prompt. Two lanes do not imply two independent 208 tok/s streams. A lane waiting for a tool need not occupy a decoding slot, but its previous state is valuable on return.

For an opt-in two-lane trial, compare explicit MTP2 at floor 0.5, MTP1 and speculation disabled. Keep CPU workers, DMA, FP8 cache, sampling, steering and thinking controls fixed within a comparison. Try four lanes only after two satisfy latency and correctness targets. A single-lane fallback should be explicit and visible. Never shorten an accepted conversation silently. Leave the user in control of whether to launch a calibration run on paid hardware.

## Constraints from the actual runtime

MN5 pins [NInfer-all 03df1d0](https://github.com/iamwavecut/ninfer-all/tree/03df1d06a62860dc10dacfdbb822c17b4684e7e3). Its [Nano executor](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/executor.cpp) grows attention and index storage in pages alongside an elastic GPU expert cache with host experts. Startup still checks that the full configured state could fit. Longer conversations displace cached experts and can increase CPU work and PCIe transfers. A fixed expert cache changes the reservation behavior. Measure actual state, workspace, cache and free memory at startup and after both clients reach depth.

The [Nano core](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/mistral5_core.cpp) sizes work for host experts with a ceiling of 2,048 prompt rows per chunk. A real prompt step can span several chunks. It rejects the generic prefill stall budget and nonfixed MTP policy on this revision. Probe the actual startup log for each chunk size. A smaller requested chunk alone does not establish a lower streaming stall.

NInfer's [scheduler](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/docs/scheduling.md) includes bounded pending work, HTTP 429 on overload and 503 on queue timeout. Use the existing queue before introducing a proxy. Measure queued requests, active lanes and client timestamps. If an admission layer is necessary, prefer continuations with low remaining prefill cost while aging long requests. Preserve cancellation and never replay a streamed answer or an executed tool automatically.

The [context cache](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/docs/context-cache.md) stores Nano state images including recurrent state. Host-side block sharing does not imply live GPU KV sharing across lanes. The [OpenAI parser](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/serve/openai_chat_request.cpp) uses a nonempty prompt_cache_key to request a boundary. Do not rely on that field for access control. Start with one trusted operator, no disk persistence, one immutable projection profile, isolated client histories and no activation capture. Test cache reuse after tool calls, compaction, cancellation and agent switching. Check the actual cached token counts.

## What happens when Pi opens a second conversation

The [launcher](mn5.py) fixes `--max-concurrency 1`. The [Pi provider](pi_profile.py) describes an HTTP endpoint and a context limit. It does not allocate GPU sessions. Leave the client unchanged. For the first experiment expose capacity in the launcher, pass it through local and remote starts, and report the effective capacity from the server. Keep one by default.

1. **Admission.** [SequenceCore](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L1034-L1069) takes the queue head and assigns the free slot with the greatest reusable prefix, breaking ties by least recent use. With two busy lanes, a short third request may still wait for an entire generation. Measure queue wait separately from prefill. Hard pinning Pi processes to lanes would waste capacity during tool calls.
2. **Prompt processing.** Among admitted requests, the [scheduler](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L1172-L1241) prefers the shortest remaining prefill, breaking ties by request order. Checkpoint boundaries can end a step early. Repeated short arrivals could delay a long prompt. Verify progress under sustained arrivals before introducing aging.
3. **Generation.** The [draft limit](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L2176-L2179) uses the [number of slots in decode](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L2233-L2240). A second Pi process thinking locally, executing a tool or still prefilling does not count as a second decoder.

| Decoding slots | Maximum MTP proposals per request per round with MN5 MTP2 |
| ---: | ---: |
| 1 | 2 |
| 2 or 3 | 1 |
| 4 or more | 0 |

An eligible [batch gate](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L2281-L2345) compares committed tokens per time at a given batch size and can switch to plain decoding. Confidence and remaining output budget also matter. Reaching two concurrent decoders already narrows MTP2 to at most one proposal each. A full two-lane run and a two-lane run with one idle client can therefore have different optimal settings. Four clients can still produce drafts during ramp-up and drain. The newer [round limit](https://github.com/iamwavecut/ninfer-all/blob/33e6c98cdb83265fd685f24cf0250f6b89f3be7d/src/runtime/engine/sequence_core.cpp#L2198-L2201) retains this behavior. An adaptive width controller alone cannot raise that ceiling.

### The first latency experiment

The single-lane native launch reported 2,048 prompt rows and a 16,384-token span. [The executor](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/executor.cpp#L629-L659) can amortize expert transfers across several chunks. A multi-chunk span runs alone. While both jobs are ready, the [default round count](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/sequence_core.cpp#L352-L355) and [delay formula](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/runtime/engine/prefill_policy.h#L35-L41) give 32 rounds per 2,048 rows and up to 256 rounds before a full 16,384-row step at that geometry. A round may emit several tokens. Changing `--decode-rounds-per-prefill` changes the frequency of these interruptions. It does not bound the duration of one interruption.

The three [repeat256 samples](benchmarks/256k.csv) averaged 33.41 s to first token. Spreading that evenly over 16 full spans gives 2.09 s per span as a scale estimate only. That average includes first-token overhead and hides depth-dependent cost. **No concurrent gap was measured.** Recheck the selected span at two lanes before using this estimate.

Start A generating a long answer, then start B with a fresh 256K prompt. Time A's longest pause and B's progress. Repeat with warm B and swap clients. If A stalls, first compare static chunk sizes. If smaller chunks hurt solo prefill, test a cap on actual step length only during active decoding. At each safe boundary, retain the next checkpoint, choose the largest legal step whose measured high-percentile cost fits the remaining stream deadline, and update the estimate by depth and cache pressure. Fall back to the smallest legal step with bounded progress for B if none fits. Keep full spans when no stream competes. Record missed deadlines even at minimum size. Do not split user messages to emulate scheduling.

### GPU state at full context

For this artifact the [row layouts](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/kv_rows.h) and [executor allocation](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/src/models/mistral5/executor.cpp#L208-L268) give the following estimate with FP8 targets, MTP2 and no lookup drafts.

- Eight target rows at 656 bytes plus one BF16 draft row at 1,280 bytes give 6,528 bytes per position. At 270,336 positions that is 1,683 MiB.
- The 32 recurrent layers plus last hidden state use about 27.10 MiB per copy. Current state, checkpoint and two speculative trail copies add 108.40 MiB. Two trail rows stay within the executor's 1 GiB trail budget through eight lanes.
- The resulting 1,791.40 MiB agrees with the 1,791 MiB startup report for one lane. Recompute for different draft settings, lookup width, cache format or artifact.

| Full lanes | Total sequence state, GiB | Extra over one, GiB |
| ---: | ---: | ---: |
| 1 | 1.749 | 0 |
| 2 | 3.499 | 1.749 |
| 4 | 6.998 | 5.248 |
| 8 | 13.995 | 12.246 |

These are subtotals before weights, workspace, cache, page rounding and allocator overhead. The one-lane run reported a 19,712 MiB expert cache at launch. Free VRAM alone is misleading with an elastic cache. Record cache size and traffic at depth. Neither eight-lane feasibility nor eight-lane performance follows from this table.

### Exact reuse across tool calls

[Nano checkpoints](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/docs/mistral5.md#prefix-reuse) can share whole 1,024-position blocks on the host. A recurrent state after a longer prefix cannot simply be truncated to a shorter prefix. For two agents forking from a repository snapshot, retain an exact checkpoint at the branch point and measure restored positions, replay distance and time to resume. Test a one-token edit before and after the boundary. Include the chat template, tools, model revision and steering profile in compatibility checks. Keep identical public fixtures separate from private user sessions. Avoid approximate replay until exact reuse is characterized.

## Upgrade decision

[NInfer 2026-12-19.7](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-19.7) is a separate candidate. Its [Nano measurements](https://github.com/iamwavecut/ninfer-all/blob/33e6c98cdb83265fd685f24cf0250f6b89f3be7d/docs/mistral5.md) show that the benefit of drafts changes with concurrency. On a 3090 with host experts and greedy generation, two clients reached 120.2 aggregate tok/s with drafts versus 109.7 without. At four, that reversed to 125.5 versus 137.2. These are upstream results on another card and workload. The new adaptive mode chooses between one and the requested maximum, so a no-draft trial remains necessary. Match explicit backend, draft floor, width and lookup settings across revisions. The [new automatic path](https://github.com/iamwavecut/ninfer-all/blob/33e6c98cdb83265fd685f24cf0250f6b89f3be7d/src/runtime/engine/engine.cpp#L429-L465) can add an eight-token lookup anchor and select MTP for two host-backed lanes. A default-versus-default comparison would conflate changes.

A separate [200-token burst](https://github.com/iamwavecut/ninfer-all/blob/33e6c98cdb83265fd685f24cf0250f6b89f3be7d/docs/mistral5.md#L219-L227) used eight configured lanes on a 3090 with host experts. One, two, four and eight simultaneous requests yielded 63.2, 103.7, 140.1 and 166.4 aggregate tok/s. At two clients that is 1.64 times the total rate and 51.85 tok/s on average per client. This series demonstrates the difference between aggregate throughput and individual speed. It does not measure the cost of switching configured capacity or the 256K case.

Do not change the pinned build without porting [the writer patch](native/build.py). The [new executor](https://github.com/iamwavecut/ninfer-all/blob/33e6c98cdb83265fd685f24cf0250f6b89f3be7d/src/models/mistral5/executor.cpp) can carry a pending residual write into the next read. The original write sites no longer match. Test both fused and chunked paths, single and batched rows, with independent marker checks. Validate zero-strength parity and the projection numerically before measuring performance. A resumed prompt can round differently from a full prefill. Require task correctness and isolation and report output differences separately.

## Research translated into experiments

| Evidence | Test on MN5 |
| --- | --- |
| [Sarathi-Serve](https://arxiv.org/abs/2403.02310) explores chunking to limit decode interference. | Start a cold long prompt while a short response streams. Compare 2,048, 1,024 and 512 rows, actual span, time to first answer and longest streaming gap. |
| [Continuum](https://arxiv.org/abs/2511.02230) considers cache residency during tools. [Autellix](https://arxiv.org/abs/2502.13965) schedules across whole agent programs. | Alternate two Pi sessions with tool delays of 1, 5 and 30 seconds. Measure time to finish both tasks, reprocessed tokens and wait after tools. |
| [Nightjar](https://arxiv.org/abs/2512.22420) studies load-dependent speculation. [CurveK](https://arxiv.org/abs/2612.05252) estimates throughput from acceptance depth. | Stratify by actual simultaneous decode rows. Record accepted and proposed tokens, verification time and output per second. Compare zero drafts explicitly. |
| [Bevy](https://arxiv.org/abs/2611.04794) interleaves offloaded expert work. [Adaptive expert assignment](https://arxiv.org/abs/2610.23006) weighs CPU execution against GPU transfers. | Keep automatic DMA first. Collect CPU use, GPU activity, PCIe traffic and cache misses where available. Investigate scheduling inside the expert layer only after observing transfer stalls. |
| [SLOWeave](https://arxiv.org/abs/2609.07883) predicts a prefill size from streaming deadlines. [DLFP](https://arxiv.org/abs/2609.38386) reports negative generalization results on larger models. | Compare fixed and adaptive steps using completed GPU work and client timestamps. Time between scheduler calls can miss work still running on the GPU. |
| [HiState](https://arxiv.org/abs/2610.41508) and [Premix](https://arxiv.org/abs/2612.17776) study prefix recovery in hybrid models. | Compare on-device reuse, host checkpoint restore and replay after an earlier edit. Rank checkpoints by recomputation time saved per byte and observed return probability. |
| [Tandem](https://arxiv.org/abs/2612.14344) optimizes program completion. [TraceLab](https://arxiv.org/abs/2606.30560) characterizes coding-agent sessions. | Replay public timing and length distributions with synthetic content. Track the slower agent, including tool round trips and returns from idle. |

These papers evaluate different systems. Their performance gains cannot be added or assigned to this GPU.

## Alternatives and limits of the evidence

- [DS4's multi-session design](https://github.com/antirez/ds4/blob/3ac9b79bea2dbd8375c47ddf347fe35535197038/docs/SERVER.md#multiple-sessions) separates session state and shares workspace where supported. Its single-GPU CUDA path at that revision executes rows in order and normally yields after 128 prefill tokens under contention. Borrow the fairness experiment. A 128-token quantum can be costly when each pass has to fetch experts.
- [vLLM's hybrid cache design](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/) provides a reference for common prefix availability across different layer types. The [Nano recipe](https://recipes.vllm.ai/mistralai/NemoChonk-Nano-95B-A7B-Preview) targets one H200, B200 or B300, or two H100s. Switching stacks would require separate evidence for host expert offload, the artifact, steering and 32 GiB operation.
- A separate local Q38 calibration illustrates a measurement trap. With two repeats per condition, the second warm request's median time to first token fell from 3.95 to 0.69 s with two slots. Pair completion took 1.5% longer warm and 5.9% longer mixed. The second mixed request waited 6.9% longer. This small, unpublished comparison motivates separate workload classes. It predicts no MN5 speedup.

## Reproducible decision protocol

The following is the original qualification protocol. The [initial GPU results](PARALLEL_RESULTS.md) cover a subset of it. Run in a dedicated test window. Leave the interactive session alone.

1. **Freeze the environment.** Record revision, artifact digest, steering vector digest and strength, reasoning effort, sampling, CPU affinity, power, PCIe width under load, DMA policy, cache budget, GPU memory and selected span. Use the same host, server build and tokenizer. Start with the native writers profile for Pi. Compare stock separately. Count input and output tokens including hidden reasoning. Do not retain private prompts.
2. **Screen cheaply.** Compare one configured lane against two with just one client, then two clients against both capacities. Use explicit MTP2 first. Compare MTP1 and plain on the two-lane finalist. Include an idle-to-busy-to-idle transition within a long response. Observe actual draft counts. The existing single-client benchmark assumes drafts whenever enabled and needs a different validator for a batched run.
3. **Check isolation before speed.** Give each client distinct random markers at 5%, 50% and 95% of its context, conflicting instructions and independent tool call IDs. Check answer ownership, schema, stream termination and usage. Cancel during queueing, prefill and decode. Disconnect a client, retry only a fresh harmless request, reuse its lane and check the survivor. Exercise a third queued client, saturation, timeout, malformed requests and return after compaction. Compare deterministic reference answers and report task failures separately from floating-point differences.
4. **Exercise depth and contention.** Start at 4K and 32K, promote finalists to 128K and 262,144 tokens per lane. Test disjoint cold prompts, common-prefix forks, warm continuations, long plus short in both orders, and two deep sessions returning after tools. Start together and stagger B after A's first visible text. Use short outputs for retrieval and sustained 4,096-token runs for overlap. Confirm both lanes actually reach depth together. Add four lanes only after the two-lane checks pass.
5. **Measure user experience.** Timestamp enqueue, admission, cache restore, first generated token, first visible answer or actionable tool call, successive visible deltas, last token and tool completion. SSE chunks may combine tokens. Separate server token gaps from client stream gaps and exclude deliberate tool sleeps from stream gaps. Compare direct loopback with two independent Pi clients over one tunnel. For variable reasoning lengths report task success, useful completed pairs/hour, slower-client latency and per-client slowdown versus the identical solo task. For fixed lengths report total emitted tokens divided by the common wall interval and separately decode throughput during true overlap. Never sum independently timed rates.
6. **Control uncertainty.** Randomize paired order, reset or intentionally prime caches, and separate startup, cold and steady state. Use three fresh launches for a screen. For finalists collect at least 30 paired observations per key workload across launches, retain raw timings and report medians, p95, maxima and paired uncertainty by launch. A small screen cannot establish tail reliability. Extend close calls and avoid p99 claims from sparse samples. Count errors, timeouts and early stops.

Proposed promotion criteria for an optional two-lane profile, subject to measured noise:

- No cross-session content, broken tool calls, hangs, silent truncation or memory failure. Both long requests make progress. Require at least 90% of solo decode speed with the second lane idle.
- Improve successful pairs/hour by at least 15% **or** reduce second-client time to first visible answer or tool by at least 20%. Allow at most 5% regression in median pair completion time in either warm or mixed traffic.
- Set an initial streaming target of p95 below 500 ms for each response's longest visible gap during ordinary text generation under mixed load. Report worst cases and the solo baseline. If the solo baseline already misses it, diagnose client buffering and transport before changing scheduling. Keep the one-lane default when evidence is inconclusive.

First engineering priority after the baseline is the source of the largest measured delay. For long uninterrupted prefill, cap the contested step. For slow tool returns, improve exact checkpoint placement. For poor simultaneous decode, inspect expert movement and draft verification. For a third client blocked behind two long jobs, measure queue policy and the cost of another lane before considering preemption.
