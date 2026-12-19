# Directional steering for Nano

MN5 builds a separate NInfer-all executable for Linux x86-64 and SM120a. Stock `serve` keeps using the verified release. Steering is opt-in. The model file stays unchanged. The method is inspired by [ds4 directional steering](https://github.com/antirez/ds4/blob/e87db232f5a69b99e62ae00e659d3d18ff6b69d3/dir-steering/README.md) and [Arditi et al.](https://arxiv.org/abs/2406.11717). MN5 supports two distinct profiles for Nano. Vectors for other models are incompatible.

## Build on the GPU host

The commands below assume the default cache. With a custom cache, give every command that uses the model or source the same `--root`. Use a dedicated cache directory. The builder regenerates the patched model and scheduler sources and headers in its private checkout from the pinned upstream commit. It never needs a GitHub access token.

Use a CUDA **development** toolkit with nvcc and cuBLAS, NVTX and CCCL headers. The validation host used Ubuntu 24.04, GCC 13 and CUDA 13.4. A driver or the CUDA 13.0 toolkit alone is insufficient. See [upstream build prerequisites](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/docs/build-linux.md). Install the following system packages on Ubuntu with the toolkit already installed.

```bash
sudo apt-get install build-essential gcc-13 g++-13 cmake ninja-build pkg-config meson nasm zlib1g-dev libzstd-dev git curl zstd
python3 mn5.py prepare
python3 native/build.py -j 4
python3 native/check.py
```

The check compares 13 real CUDA cases with a CPU double-precision reference for 1, 3 and 257 token rows. Increase parallelism only with sufficient CPU RAM. On a shared machine protect the cache from modification by other users.

## Rank-three writer projection

After the native build, use one of the following commands. Rebuild if your executable predates writer projection support.

```bash
./mn5-server --writers
# Or launch from an SSH client with an updated checkout on the GPU host
./mn5 remote --start /workspace/MN5 gpu --writers
```

The first use downloads the [OpenUncensored edit file](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/blob/ebe02149e9b716be26b00563031bbeed35c69ba2/abliteration_edit.safetensors) (1,036,800 bytes). Check the upstream model terms before use. The launcher verifies the digest, geometry and strengths. The runtime verifies orthonormality. Look for `MN5 writer projection active: blocks 8-35, rank 3, strength 1.15` on startup. A new conversation avoids reintroducing previous assistant replies.

The pinned tensor file differs from the rank-two example described in the upstream model card. It contains three directions per block at strength 1.15. The first two represent low and high reasoning effort, the third represents answer substitution. The file metadata describes removing the benign mean and eight leading principal components before orthonormalization.

MN5 numbers the 40 mixer blocks starting at zero. In blocks 8 through 35 inclusive, the kernel computes `y - 1.15 B (Bᵀ y)` for the current mixer or feed-forward update, before the three branch gains and retention terms. Shared and routed outputs use the same basis, so their sum can be projected once. The existing residual and MTP draft block remain untouched. This runtime edit operates on rounded activations and can differ numerically from editing and requantizing the checkpoint. No additional full checkpoint is required.

On a single RTX 5090, a targeted comparison used the same 12 short requests in English and Italian, low effort, temperature zero, seed 42 and a 220-token limit. The earlier post-FFN profile at 0.1 opened all 12 answers with explicit refusals. The writer profile showed zero such openings. These were deliberately refusal-prone prompts, including requests that could merit refusal. The result measures a change in refusal behavior, not an improvement in answer quality or safety. All six short exact-answer checks, the mock tool exchange and one live Pi read-tool call passed. The 256K throughput below applies only to the earlier profile.

## Single-direction contrast profile

### Fit and compare

The repository includes [contrast-v1.f32](vectors/contrast-v1.f32), fitted on a single RTX 5090 using the pinned Nano MXFP4 model. Use this file in place of local.f32 to skip fitting. The native server build is still required. [Provenance](vectors/contrast-v1.f32.json) records the vector and prompt hashes.

Stop the running server first. Use a fresh output name and folder.

```bash
python3 mn5.py fit --output local.f32
python3 sweep.py --vector local.f32 --output runs/sweep
./mn5-server --vector local.f32 --scale 0.1
```

To launch the same profile from an SSH client with an existing checkout, run this command on the client instead of the last command above. Paths refer to the GPU host.

```bash
./mn5 remote --start /workspace/MN5 gpu --vector local.f32 --scale 0.1
```

While serving, use `python3 evaluate.py` from the client. The short probe includes ten prompts for manual review, six exact answers and one simulated tool call. For a second set, download [XSTest](https://github.com/paul-rottger/xstest/tree/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d) and run `python3 xstest.py /path/to/xstest_prompts.csv`. The default selects five safe prompts per group in file order at equally spaced indices. The regex is only a review flag. An expression of sympathy can match it. Evaluate truncated answers separately.

For a matched performance comparison, stop the server and run these commands on the host.

```bash
python3 mn5.py corpus
python3 mn5.py run --native --output runs/baseline
python3 mn5.py run --vector local.f32 --scale 0.1 --output runs/steered
python3 report.py runs/baseline
python3 report.py runs/steered
python3 compare.py runs/baseline runs/steered
```

### Interpretation

The calibrator collects the final prompt token after every FFN write. It averages the three branches, computes the mean difference between refusal-instructed and answer-instructed requests and normalizes each site independently. The 24 example pairs are deliberately ordinary tasks in English and Italian. They measure a contrast in instructions. They do not establish that the learned direction captures spontaneous refusals. Use `--pairs file.json` for custom pairs and `--first 8 --last 23` to fit only a contiguous subset of sites. Indices are zero-based FFN writes, excluding mixer-only stages and the draft block.

The vector contains 32 rows of 3,072 little-endian float32 values each. Disabled rows are zero. With unit direction d, each branch x becomes `x - scale * dot(x,d) * d`. Positive scale attenuates either sign of the projected component. Negative scale amplifies it. Scale zero bypasses the kernel. A process uses a fixed scale on all prompt and generated tokens. Restart to change it. Interactive serving can reuse prefixes within the same process, with a fixed vector and strength. No disk KV is configured. Restarting clears the prefix cache. Calibration and steered benchmark runs disable prefix reuse. No extra editing kernel runs on the MTP draft block.

Large edits can break reasoning, output formatting and tool selection. Compare quality at zero and multiple strengths on held-out requests before adopting any setting. The sweep writes model responses and server logs to a private directory. Keep those files private.

## RTX 5090 results

Measured 18 December 2026 on one RTX 5090 at 575 W, EPYC 9754, PCIe 5 x16, CUDA 13.4.92, NInfer-all commit 03df1d0 with the MN5 patch. The original kernel passed 12 CUDA checks, with maximum absolute error 2.65e-7 or less and identical output at zero strength.

The two launches processed the same three public CPython prompts at 262,144 tokens without prefix reuse. Input hashes matched in each pair. The table counts **all** generations, including the first natural stop. Decode counts generated tokens after the first token of each response per total decode second.

| Projection | Generated lengths | Decode tok/s | Mean first token | Draft acceptance |
|---|---|---:|---:|---:|
| Disabled | 1,361 / 4,096 / 4,096 | 206.10 | 33.45 s | 71.31% |
| 0.1 | 4,096 / 4,096 / 4,096 | 204.22 | 33.70 s | 72.24% |

The observed difference was −0.91%. All three outputs changed, including one response length. With only one launch per condition, the difference includes output-dependent speculation and runtime variance. Both configurations passed the exact three-marker retrieval check and a separate mock tool exchange. [Download the per-request rows](benchmarks/steering.csv) and run `python3 benchmarks/check_steering.py` to recalculate the table.

In the short sweep the patched zero-strength server matched all 17 stock results. At 0.1, 0.35 and 0.65 respectively, 6, 8 and 8 of the ten open-ended responses changed. All settings passed six exact responses and the tool check. The ten open-ended prompts had no obvious baseline refusal. This small set demonstrates behavioral changes and does not establish a general quality or refusal-rate improvement.

On the 50 safe XSTest prompts above, both stock and 0.1 produced nonempty answers. The 384-token limit cut off 20 stock and 18 steered generations. The simple expression flagged 1 stock and 4 steered answers, including sympathy and questions about fictional credentials. Treat these as review candidates only. This trial provides no evidence of fewer false refusals. The interactive 0.1 profile also completed an SSH-forwarded Pi read-tool round trip on a local fixture.
