# MN5 startup and download study

Measurements on 18 December 2026, one rented RTX 5090, EPYC 9754, Linux, reported ingress 839 Mbit/s. The pinned [profile](nano.json) uses one 61,109,582,336-byte file (61.11 GB, 56.91 GiB) plus a 628,844,822-byte runtime archive. A new host needs both. The client laptop needs neither when using [SSH](README.md#remote-gpu).

## What happened on this machine

| Observation | Elapsed | Evidence |
| --- | ---: | --- |
| Original weights file creation to last write | 563.15 s | Filesystem timestamps, 15:45:54.871 to 15:55:18.021 UTC. Proxy for transfer time, not a downloader stopwatch |
| Original runtime archive | 114 s | curl log, concurrent with the original weights transfer |
| First recorded pilot listener after weights file creation | 628.45 s | First pilot log at 15:56:23.319 UTC. Includes intervening work |
| Full SHA-256 read of retained weights | 49.42 s | Python 3.12 hashlib.file_digest, digest matched nano.json |
| Native engine start to listener with weights retained | 15.84 s | 20:58:03.849 to 20:58:19.693 UTC, writer projection enabled |
| Resume request preparation to first successful test response | About 55 s | Includes provider startup, SSH checks and manual orchestration |

The retained server was launched directly from the existing native build. The standard launcher checks the weights before starting, which can add a full read even on a cache hit. The timings above do not include a new native CUDA build. The optional writer profile requires that build.

## Transport experiment

All samples used disjoint ranges of the exact pinned file over HTTPS on the GPU host. Each HTTP trial used 512 MiB split equally between independent curl workers, following redirects from the original resolve URL. We checked Content-Range, exact length and every byte against the retained file before deleting each sample. Wall time includes setup and buffered writes, excludes the subsequent comparison. No access token was needed for curl.

| Transport | First sample (Mbit/s) | Second sample (Mbit/s) |
| --- | ---: | ---: |
| curl, 1 connection | 801.5 | 851.2 |
| curl, 2 | 862.2 | 865.5 |
| curl, 4 | 852.7 | 874.8 |
| curl, 8 | 875.2 | 850.3 |
| hf_xet 1.8.2, default | 729.2 | 796.6 |
| hf_xet 1.8.2, high performance | 732.3 | 788.2 |

Reproduction details: curl worker counts in order were 1, 4, 8, 2, 8, 4, 1, 2 on 512 MiB windows numbered 3 through 10 from zero. The [Xet streaming API](https://huggingface.co/docs/xet/download-protocol) used windows 12–15, a fresh session per mode, the public read token and Xet hash from the pinned revision, ordered writes and the same byte comparison. The first sample includes authentication. The second reuses the session. These are small samples, not full-file Xet or hf_hub_download runs. The [native Xet client](https://huggingface.co/docs/hub/en/xet/using-xet-storage) adapts its concurrency. It deserves another test on faster networks.

A separate single-stream curl test piped 1 MiB blocks through Python SHA-256 and a temporary file, including flush and fsync. Two 1 GiB windows at offsets 10 and 11 GiB took 9.945 and 10.164 seconds (863.8 and 845.1 Mbit/s). Both digests matched the same regions of the verified file. The entire runtime fetched this way in 10.614 seconds (474.0 Mbit/s) and matched the release digest. Runtime delivery varied sharply between sessions. No full second weights file was downloaded.

## Transfer floor

Use 488,876.66 divided by sustained payload Mbit/s for seconds of weights transfer. Add runtime, integrity checks, initialization and first prefill as applicable. Advertised bandwidth alone cannot guarantee these times.

| Sustained payload | Weights only |
| --- | ---: |
| 839 Mbit/s | 9 min 43 s |
| 1 Gbit/s | 8 min 09 s |
| 2.5 Gbit/s | 3 min 16 s |
| 5 Gbit/s | 1 min 38 s |
| 10 Gbit/s | 49 s |

At 5 Gbit/s, SHA-256 must sustain 625 MB/s. Our full-file read and hash averaged 1.24 GB/s. At 10 Gbit/s the same verifier may itself limit throughput. A two-minute target including a 16-second engine start needs at least 4.70 Gbit/s of useful sustained ingress before other delays.

## Installer measurements after the changes

The standard launcher now downloads weights and prepares the runtime concurrently. One ordered SHA-256 worker overlaps with reading the next 1 MiB block and writing to disk. A process lock serializes preparations for a shared cache directory. On interruption the next run hashes the retained prefix before requesting the suffix. A full HTTP 200 on resume replaces the prefix. A mismatched 206 range fails before appending. The launcher checks the pinned byte count and hash, flushes the file and uses an atomic rename. We also verified a real HTTP 206 resume from byte 192,137 on a 1,036,800-byte Hugging Face artifact.

### Empty-cache transfer from GitHub and Hugging Face

A full run with the initial streaming implementation (5be7c28) took **537.06 seconds (8 min 57 s)** to prepare both artifacts. The 61,109,582,336-byte file passed the pinned SHA-256 check. The runtime transfer took 473 seconds inside that interval, followed by extraction, verification and the version check. Effective weight throughput across the whole preparation was 910 Mbit/s.

We invoked the same concurrent preparation function used by the installer, with separate empty destinations. The disk lacked space for a second model, so the weights used a temporary RAM filesystem and the runtime used the workspace disk. The running Pi server retained its original weights. This measurement excludes provisioning and model loading. It is a single external transfer, not a controlled comparison with the earlier download. The final hash worker and cache receipt were tested separately below.

### Time spent on transfer and integrity verification

We served the first 4 GiB of the retained file over loopback HTTP using Python sendfile on the GPU host. Each trial used an empty target on the workspace filesystem. The old path (da98ee2) runs curl then rereads the file for SHA-256. The new path (4d259f2) verifies in flight and includes fsync. Both used the same reference digest. Trial order was old, new, new, old, old, new.

| Path | Trial seconds | Median | Effective verified throughput |
| --- | --- | ---: | ---: |
| curl followed by SHA-256 | 6.970, 6.936, 6.945 | 6.945 s | 4.95 Gbit/s |
| Overlapped SHA-256 | 3.363, 3.302, 3.330 | 3.330 s | 10.32 Gbit/s |

The 52% reduction measures this local transfer and verification workload. It excludes external TLS, provider provisioning, runtime installation and GPU initialization. The external connection on this host is much slower.

A separate 1 GiB loopback comparison isolated the hash worker. Median verified throughput rose from 7.51 Gbit/s with synchronous in-stream hashing to 9.86 Gbit/s with one hash worker. The two paths used the same Python HTTP client.

The final downloader (4d259f2) also copied and verified the complete 61,109,582,336-byte file from the workspace over loopback HTTP to temporary RAM storage in **58.38 s (8.374 Gbit/s)**. This test exercises the full file and receipt logic on one machine. It excludes Internet transfer, runtime preparation and engine loading.

### Repeat starts

A fresh full read and SHA-256 of the retained 61.1 GB file took 49.304 s. Two checks of a matching local receipt with `./mn5-server --trust-cache` each took under 0.1 ms. The writer launcher took 70 ms up to the point of executing the server in a dry run. The server itself still has to load the model. The live GPU process was left running during these tests.

The receipt contains the expected SHA-256, device, inode, size, mtime and ctime in nanoseconds. Trusting it trades detection of silent corruption and malicious local changes for speed. It is optional. Keep the default full verification on untrusted storage.

## Deployment priorities

1. **Reuse verified weights on a retained host.** Keep the local disk or a compatible volume when economical. Check the actual storage quote and GPU availability. With a remote server, avoid transferring weights through the laptop.
2. **Select the host for cold starts.** Measure a real range from the target repository. Check effective CPU, RAM, PCIe, disk capacity, driver and traffic price alongside bandwidth. Cheap GPU time can be offset by slow ingress. Measure decode separately on a different CPU.
3. **Use the standard installer for an empty cache.** Keep enough room for both weights and extracted runtime. If interrupted, rerun with the same cache directory.
4. **Pre-stage the runtime when possible.** An existing verified binary avoids the archive download. A prepared runtime image only helps if its own pull is cheap.
5. **Adapt concurrency only when needed.** Try two streams if one stalls. Increase only with repeatable gains. For parallel downloads use bounded ordered reassembly for hashing, validate every range, refresh expired redirects, back off on 429/5xx and fall back to a clean single stream if range requests are ignored. Avoid concatenating a second 61 GB copy.
6. **For a fleet**, benchmark a regional cache or preloaded volume against the origin, including storage, egress, access controls and model distribution terms. A cold machine has no local chunks to deduplicate. A compressed mirror only pays if measured compression savings exceed decompression and maintenance costs.

For future host comparisons, use at least three full cold runs per method on the same host class, rotating trial order. Record provision-to-ready, transfer, verification, first successful response, actual billable traffic, retries and final SHA-256. Keep warm launches separate.
