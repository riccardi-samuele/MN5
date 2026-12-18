# MN5

Serve and benchmark **Mistral 5 Nano Preview** on one **RTX 5090**. MN5 pins the model and runtime, configures CPU expert offload and runs single-stream benchmarks. [NInfer-all](https://github.com/iamwavecut/ninfer-all) supplies the inference engine, API server and CUDA kernels.

On Linux x86-64 with Python 3.11+, curl, GNU tar, zstd and a CUDA 13.4 compatible driver, run the following commands. Allow at least 65 GiB of free disk and substantial system RAM. The model file alone is 61.1 GB. Review the [original model](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and [MXFP4 conversion](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all) terms before downloading.

```bash
python3 mn5.py prepare
python3 mn5.py serve
```

The foreground server listens on 127.0.0.1:8080. Use Ctrl+C to stop it. Run the benchmark separately with the GPU free.
