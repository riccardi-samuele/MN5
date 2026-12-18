# Directional steering for Nano

MN5 builds a separate NInfer-all executable for Linux x86-64 and SM120a. Stock `serve` keeps using the verified release. Steering is opt-in. The model file stays unchanged. The method is inspired by [ds4 directional steering](https://github.com/antirez/ds4/blob/e87db232f5a69b99e62ae00e659d3d18ff6b69d3/dir-steering/README.md) and [Arditi et al.](https://arxiv.org/abs/2406.11717). The implementation here targets Nano's three FP32 residual branches. Vectors for other models are incompatible.

## Build on the GPU host

The commands below assume the default cache. With a custom cache, give every command that uses the model or source the same `--root`. Use a dedicated cache directory. The builder regenerates two translation units and two headers in its private checkout from the pinned upstream commit. It never needs a GitHub access token.

Use a CUDA **development** toolkit with nvcc and cuBLAS, NVTX and CCCL headers. The validation host used Ubuntu 24.04, GCC 13 and CUDA 13.4. A driver or the CUDA 13.0 toolkit alone is insufficient. See [upstream build prerequisites](https://github.com/iamwavecut/ninfer-all/blob/03df1d06a62860dc10dacfdbb822c17b4684e7e3/docs/build-linux.md). Install the following system packages on Ubuntu with the toolkit already installed.

```bash
sudo apt-get install build-essential gcc-13 g++-13 cmake ninja-build pkg-config meson nasm zlib1g-dev libzstd-dev git curl zstd
python3 mn5.py prepare
python3 native/build.py -j 4
python3 native/check.py
```

The check compares 12 real CUDA cases with a CPU double-precision reference for 1, 3 and 257 token rows. Increase parallelism only with sufficient CPU RAM. On a shared machine protect the cache from modification by other users.

## Fit and compare

The repository includes [contrast-v1.f32](vectors/contrast-v1.f32), fitted on a single RTX 5090 using the pinned Nano MXFP4 model. Use this file in place of local.f32 to skip fitting. The native server build is still required. [Provenance](vectors/contrast-v1.f32.json) records the vector and prompt hashes.

Stop the running server first. Use a fresh output name and folder.

```bash
python3 mn5.py fit --output local.f32
python3 sweep.py --vector local.f32 --output runs/sweep
python3 mn5.py serve --vector local.f32 --scale 0.1
```

To launch the same profile from an SSH client with an existing checkout, run this command on the client instead of the last command above. Paths refer to the GPU host.

```bash
python3 remote.py --start /workspace/MN5 gpu --vector local.f32 --scale 0.1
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

## Interpretation

The calibrator collects the final prompt token after every FFN write. It averages the three branches, computes the mean difference between refusal-instructed and answer-instructed requests and normalizes each site independently. The 24 example pairs are deliberately ordinary tasks in English and Italian. They measure a contrast in instructions. They do not establish that the learned direction captures spontaneous refusals. Use `--pairs file.json` for custom pairs and `--first 8 --last 23` to fit only a contiguous subset of sites. Indices are zero-based FFN writes, excluding mixer-only stages and the draft block.

The vector contains 32 rows of 3,072 little-endian float32 values each. Disabled rows are zero. With unit direction d, each branch x becomes `x - scale * dot(x,d) * d`. Positive scale attenuates either sign of the projected component. Negative scale amplifies it. Scale zero bypasses the kernel. A process uses a fixed scale on all prompt and generated tokens. Restart to change it. Interactive serving can reuse prefixes within the same process, with a fixed vector and strength. No disk KV is configured. Restarting clears the prefix cache. Calibration and steered benchmark runs disable prefix reuse. No extra editing kernel runs on the MTP draft block.

Large edits can break reasoning, output formatting and tool selection. Compare quality at zero and multiple strengths on held-out requests before adopting any setting. The sweep writes model responses and server logs to a private directory. Keep those files private.
