# MN5

**Run Mistral 5 Nano Preview on a single RTX 5090.** Chat in the terminal, connect a coding agent, or serve an OpenAI-compatible API from a local machine or an SSH host.

MN5 serves one conversation by default. Use [parallel sessions](#parallel-sessions) for two or four simultaneous generations on one GPU. The default profile leaves room for **262,144 input tokens** and **8,192 output tokens**. It keeps experts in system RAM, uses an FP8 KV cache and verifies up to two MTP draft tokens at a time. [NInfer-all](https://github.com/iamwavecut/ninfer-all) provides the inference engine. MN5 supplies the launcher, model profile, benchmarks and optional CUDA steering.

[Quick start](#quick-start) · [Terminal](#everyday-use) · [Remote GPU](#remote-gpu) · [Pi](#use-with-pi) · [API](#http-api) · [Benchmarks](BENCHMARKS.md) · [Steering](STEERING.md) · [Parallel sessions research](PARALLEL.md)

[Optimization study in Italian](research/README.md) covers speed, startup, answer quality, context length and concurrency. It includes offline measurements, a memory calculator and test workloads for a dedicated GPU host. The [second study](research/secondo.md) adds Pi tool replays, paired reasoning tasks and memory estimates for NInfer 2026-12-20.3.

## Quick start

On the GPU machine, install Python 3.11 or later, Git, curl, GNU tar and zstd. On Ubuntu 24.04 with a working NVIDIA driver, run the following.

```bash
sudo apt-get update
sudo apt-get install -y git python3 curl tar zstd
git clone https://github.com/riccardi-samuele/MN5.git
cd MN5
./mn5-server
```

See the [startup and download study](COLD_START.md) for measured transfer times and host selection.

The first launch downloads the runtime and **61.1 GB of weights** to `~/.cache/mn5`. Review the [original model terms](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and [WaveCut conversion](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all) before downloading. The launcher downloads the runtime and weights concurrently, verifies SHA-256 and starts the server. It hashes incoming weights while writing them. No compilation or Python packages are needed for the default profile.

On a trusted local disk, use `./mn5-server --trust-cache` to speed up repeat starts. The first download still verifies all weights. Later launches can reuse the saved digest when the file identity, size and timestamps match. This trusts local metadata and cannot detect silent disk corruption or a forged receipt. Omit the flag for a full check, especially on shared storage. Runtime verification still runs.

Leave the server running. When it prints `listening on`, open another terminal in the same checkout.

```bash
./mn5 --status
./mn5 -p "Explain Redis streams in one paragraph."
./mn5
```

### Hardware

| Component | GPU host |
|---|---|
| OS | Linux x86-64, tested on Ubuntu 24.04 |
| GPU | One RTX 5090, 32 GB VRAM, device 0 |
| Driver | Compatible with the CUDA 13.4 runtime. Tested with 620.73.04 |
| System RAM | Budget 96 GiB or more for a first deployment. This is a planning estimate. We measured 44.6 GiB pinned for experts alone |
| Storage | Allow 65 GiB free for the default runtime and model |
| CPU | The default profile uses 12 CPU workers. Memory bandwidth and PCIe speed affect throughput |

A client using SSH needs Python 3.11+, OpenSSH and this checkout. Only the server machine downloads the weights.

## Everyday use

| Command | What it does |
|---|---|
| `./mn5-server` | Start the local API, downloading missing files on first use |
| `./mn5` | Start a conversation with the running server |
| `./mn5 -p "What is a radix tree?"` | Stream one answer and exit |
| `./mn5 --effort high -n 8192` | Open chat with more reasoning and a larger response budget |
| `./mn5 --status` | Check the model, context size and busy slots without generating text |
| `./mn5 remote gpu` | Forward a running server through an SSH alias |
| `python3 mn5.py prepare` | Download and verify the runtime and weights ahead of time |

Type `/clear` to start a new conversation or `/exit` to leave the chat. The client keeps messages in memory until you clear or exit. The server stays available. To stop it, press Ctrl+C in the server terminal and repeat if prompted.

Use `./mn5-server --root /mnt/models/mn5 --port 9000` for another disk or port. In the client, use `./mn5 --port 9000`. The output budget includes reasoning tokens. Choose `low`, `high` or `max` with `--effort`.

## Parallel sessions

Start **one** server and open an independent chat or Pi process in each terminal. Pick a launch command.

```bash
# Stock runtime, no local compilation
./mn5-server --sessions 2

# Native server with shared checkpoints and adaptive prefill
./mn5-server --sessions 2 --interactive

# Same policy on an SSH host with the optional writer projection
./mn5 remote --start /workspace/MN5 gpu --sessions 2 --interactive --writers
```

For `--interactive`, `--refresh-drafts` or `--writers`, [build the native server](STEERING.md#build-on-the-gpu-host) on the GPU host first. Rebuild after updating an older checkout. Run `./mn5 --status` on the client to see how many slots are occupied. Use the same endpoint for both [Pi terminals](#use-with-pi), with separate histories. A third request waits when both slots are busy, subject to the runtime's queue and timeout limits. Use separate working directories when agents edit unrelated files.

Each slot can use 270,336 positions. The rendered prompt, tool definitions and output must fit together. Busy slots share compute and expert cache. Choose `--sessions 4` experimentally for more clients. Reduce to two or one on memory pressure. Changing capacity requires restarting the server and loses in-memory checkpoints. Keep this unauthenticated service private to one trusted operator. All slots share one model, steering profile and prefix cache.

`--interactive` limits uninterrupted prompt work during generation and creates exact checkpoints for sufficiently long common prefixes. A cold prompt can still delay another stream. The default `--draft mtp2` narrows as more clients generate. Use `--draft mtp1` or `--draft plain` for comparison. Experimental `--refresh-drafts` periodically rechecks the choice of speculation under load. It is off by default. See [measurements and reproduction](PARALLEL_RESULTS.md).

## Thinking and answer space

The terminal defaults to low effort and 4,096 total output tokens. Pi can request 8,192. Nano chooses how much to reason within that limit. The chat server closes an open reasoning block after 5,056 model reasoning tokens by default, or earlier when space is tight. At 8,192 this leaves room for the closing sequence and about 3,072 answer tokens. At 4,096 the engine reserves 1,365 tokens for the answer. Unused reasoning space is available to the answer.

The native loop guard checks for repeated passages every 512 reasoning tokens and asks Nano to conclude when it detects a loop. A forced close can still produce an incorrect or incomplete answer. Very short requests may lack space for the closing sequence.

```bash
./mn5 --effort high -n 8192 --thinking-budget 2048
```

With the chat API, set `thinking_budget` to a positive integer to override the default cap for one request. The answer reserve still applies. The engine limits this reserve to the smaller of 3,072 and the greater of 64 or one third of available output capacity, rounded down. Effort controls the model's preference independently. The pinned runtime maps incoming `medium` to `high` and `xhigh` to `max`. With the generated profile, Pi 0.82.1 sends `high` for both `xhigh` and `max` before the server sees the request. See the [Pi profile comparison](research/pi.md) or use `./mn5 --effort max -n 8192` to request maximum effort directly. Local and SSH clients use the same server policy.

## Remote GPU

Set up an SSH alias such as `gpu` with a verified host key. Install the same dependencies and clone MN5 on the GPU host. Clone MN5 on the client too. From the client checkout, choose **one** of these commands.

```bash
# Start the server in the remote checkout and forward its API
./mn5 remote --start /workspace/MN5 gpu

# Or connect to a server that is already running on the GPU host
./mn5 remote gpu
```

Replace `/workspace/MN5` with the remote checkout's absolute path. Leave the SSH terminal open. Run `./mn5` in another local terminal after the model loads. For a custom configuration, put SSH options before the host and server options after it.

```bash
./mn5 remote --port 9000 --remote-port 8080 --start /workspace/MN5 gpu --root /mnt/models/mn5
```

Closing a tunnel to an existing server leaves that server running. Closing SSH does not pause a cloud instance. Manage GPU billing separately.

## Use with Pi

With Pi installed and the API reachable, run these commands on the client. The profile lives in its own directory and leaves your regular Pi settings intact.

```bash
python3 pi_profile.py
PI_CODING_AGENT_DIR="$HOME/.mn5/pi" pi --provider mn5 --model nemochonk-nano --thinking low
```

For another forwarded port, pass `--port` to the profile generator. If you already have a different profile there, use `--dir` and set `PI_CODING_AGENT_DIR` to the same directory.

The generator links `mn5-context.ts` from this checkout. Keep the checkout in place.
To add just the extension to an existing Pi profile, run
`python3 pi_profile.py --extension-only --dir "$HOME/.pi/agent"` and restart Pi or use `/reload`.

For `mn5/nemochonk-nano`, the extension shortens older `bash` and `read` results
in outgoing requests. It prioritizes the latest 96,000 characters, then budgets
192,000 characters for older results with a 12,000-character cap per text block.
Each block keeps up to 384 characters even after the budget runs out. The model
can request a smaller range for missing details. Session files retain full results.
These are character budgets and cannot guarantee that a request fits the token window.

On Pi 0.82.1, a response cut short by the length limit followed by a successful
automatic threshold compaction gets one continuation per user request. Pending
messages take priority. Pi handles overflow retries itself. Manual compaction and
completed responses do not trigger continuation.

Run the offline checks with Node 22.23 and the Pi CLI using
`node --experimental-strip-types --test tests/pi-context.test.mjs` and
`PI_TEST_BIN="$(command -v pi)" python3 -m pytest -q tests/test_pi_context.py`.

## HTTP API

Use `http://127.0.0.1:8080/v1` as the base URL and `nemochonk-nano` as the model ID. The server listens on loopback without authentication. Keep the port private and use SSH for remote access.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-nano","messages":[{"role":"user","content":"Write a Python binary search."}],"reasoning_effort":"low","max_tokens":1024}'
```

## Performance

**208.06 tok/s decode** across six 4,096-token completions, each following 262,144 fresh input tokens. Mean time to first token was 33.29 s. The test host paired one RTX 5090 with an AMD EPYC 9754 and PCIe 5.0 x16. The original code corpus was private.

The downloadable CPython workload reached 206.10 tok/s without steering and 204.22 tok/s at strength 0.1. One baseline response ended early. [Methodology and commands](BENCHMARKS.md) · [Original measurements](benchmarks/256k.csv) · [Public workload](benchmarks/steering.csv)

## Optional steering

Build the [native CUDA server](STEERING.md#build-on-the-gpu-host) first. Select one runtime profile per process. Both keep the original Nano Preview weights. The default launcher leaves steering disabled.

```bash
# Three directions per block, applied before residual writes
./mn5-server --writers

# Alternative experiment with a single bilingual contrast direction
./mn5-server --vector vectors/contrast-v1.f32 --scale 0.1
```

## Troubleshooting

- **Connection refused** — Wait for the server to finish checking and loading the model. Check the port on both ends with `./mn5 --status`.
- **Interrupted download** — Run the same command again. The downloader resumes partial files.
- **No visible answer** — Try `./mn5 --effort low -n 8192` to leave more room for the final answer.
- **Out of memory** — Close other GPU workloads and check system RAM as well as VRAM. A benchmark starts its own server, so stop the interactive server first.

## Credits

[Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) released Nano. [WaveCut](https://github.com/iamwavecut/ninfer-all) provides NInfer-all and the MXFP4 conversion. [DwarfStar](https://github.com/antirez/ds4) inspired the terminal workflow and directional steering approach. [nano.json](nano.json) records the exact runtime release, artifact revision and checksums.

## License

MN5's original code and documentation are available under the [MIT License](LICENSE). Keep the copyright and license notice when redistributing copies or substantial portions. If you share results, please credit Samuele Riccardi and link to [MN5](https://github.com/riccardi-samuele/MN5).

NInfer-all, model weights, conversions and third-party steering data retain their own licenses and terms.
