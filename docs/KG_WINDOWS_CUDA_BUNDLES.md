# Windows CUDA source bundles

The `Windows CUDA source bundles` workflow builds two Windows x64 CUDA profiles
from the actual pull request head commit, or the selected `workflow_dispatch`
commit. It uploads artifacts for review and does not publish a GitHub release.

| Asset target | CUDA toolkit | cuDNN | Architectures |
| --- | --- | --- | --- |
| `windows-nvidia` | 12.8.0, nvcc 12.8.61 | 9.8.0.87 | 50, 52, 53, 60, 61, 62, 70, 72, 75, 80, 86, 87, 90, 120 |
| `windows-nvidia-cuda13` | 13.2.2, nvcc 13.2.86 | 9.24.0.43 | 75, 80, 86, 87, 88, 89, 90, 100, 110, 103, 120, 121 |

The two `scripts/windows_cuda*.lock.json` files own the exact NVIDIA package
URLs, sizes, and SHA-256 values. CUDA 13 requires the separate `cuda_crt` and
`libnvvm` compiler components and keeps CCCL headers under `include/cccl`.
The installer handles both NVIDIA's `bin/` and `bin/x64/` runtime layouts.
zlib 1.3.1 and libzip 1.11.4 are built from hash-locked source using the static
MSVC runtime (`/MT`); the engine executable must not import `z.dll`, `zip.dll`,
or the dynamic MSVC runtime. NVIDIA DLLs retain their own vendor dependencies.

CI uses Windows Server 2022, the MSVC 14.44 x64 toolset, Python 3.12, CMake
3.31.6, and Ninja 1.11.1.3. The receipt records the full installed compiler and
Windows SDK versions. These inputs provide a reproducible build recipe; they
do not promise identical executable bytes across changes to the hosted runner,
Windows SDK, or compiler patch version.

## Local build

Start PowerShell 7 with an MSVC 14.44 x64 developer environment, and make Python
3.12 or newer, CMake 3.31.6, Ninja, `curl.exe`, and `dumpbin.exe` available on
`PATH`. The CUDA toolkit does not need to be installed system-wide. Use a clean
checkout and place output and cache directories outside it.

```powershell
$sourceSha = git rev-parse HEAD
$buildRoot = 'C:/katago-builds/windows-nvidia-cuda13'
$cacheRoot = 'C:/katago-builds/downloads'
$env:PYTHONDONTWRITEBYTECODE = '1'
python -B scripts/build_windows_cuda_bundle.py --source . --source-sha $sourceSha `
  --target windows-nvidia-cuda13 --output $buildRoot --cache $cacheRoot --jobs 2
if ($LASTEXITCODE -ne 0) { throw 'CUDA build or package verification failed' }
```

Use a fresh output directory for every build. Downloads may be reused only
after rechecking their locked hashes and sizes. `--sdk <prefix>` reuses a
previous SDK only after validating its lock identity and every SDK file.
The SDK and portable staging directory use hard links on the same local
filesystem to avoid duplicate copies of large runtime DLLs.

## Evidence and release contract

The builder assembles a full portable runtime, inspects PE/x64 headers and the
imports of the executable and every vendor DLL, and rejects imports outside
the Windows/NVIDIA-driver allowlist or declared bundle. It starts `version`
with only the Windows system directory on `PATH`, checks the embedded full
source SHA and CUDA backend, and runs `runtests` and `runoutputtests` from the
source test directory. CUDA/cuDNN and MSVC hashes, compiler identity, and
runtime import audits are retained in `source-package.json`. Failures keep
their diagnostic receipt and logs; no verified release artifact is uploaded.

The release ZIP is deliberately small because KG-next installs its separately
locked NVIDIA runtime. The names are:

```text
katago-source-<source-sha-first-12>-windows-nvidia.zip
katago-source-<source-sha-first-12>-windows-nvidia-cuda13.zip
```

Each ZIP contains `katago.exe`, `default_gtp.cfg`, `analysis_example.cfg`,
`licenses/**`, and `source-release.json`. The manifest has `schemaVersion: 1`,
`origin: project-source-build`, `sourceRepository:
https://github.com/22nsuk/KataGo`, the actual full `sourceCommit`, the target,
`backend: CUDA`, and the exact `runtimeProfile`. Its `files` list covers every
other archive member with relative filename, size, and SHA-256. `executable`
binds the engine to that list. The separate `auditedRuntimeFiles` and `peAudit`
fields describe the full runtime checked before trimming; those DLLs are not
members of the slim ZIP. The configs are copied from the same engine commit.

`artifact-summary.json` supplies the archive/executable/manifest sizes and
SHA-256 values for KG-next's per-asset catalog. Its suggested immutable release
tag is `kg-next-<source-sha-first-12>`. A release should contain artifacts from
one exact SHA. Publishing, GPU acceptance, and GUI catalog promotion remain
separate explicit steps.

Hosted CI has no NVIDIA GPU. Both manifests therefore report
`hardwareAcceptanceStatus: PENDING_HARDWARE` and an explicit reason. CPU tests,
PE inspection, and `version` are not GPU inference evidence. Run the real
`python/probe_kg_root_reuse.py` probe on a supported NVIDIA GPU, with the locked
runtime and test model, for both colors and one/four threads before claiming
GPU acceptance. Preserve executable hash, GPU/driver, profile, and probe logs
as described in [KG_CUDA13_WINDOWS.md](KG_CUDA13_WINDOWS.md).

## CUDA optimization and timing controls

The CUDA implementation follows upstream's adopted
[`dae514b1`](https://github.com/lightvector/KataGo/commit/dae514b126aaa7e4195e0052687c20a164841131)
and its warmup/logging follow-ups
[`d5df15d9`](https://github.com/lightvector/KataGo/commit/d5df15d9e799d7b3b9196823b5f3168ad921a153)
and [`00eacf8c`](https://github.com/lightvector/KataGo/commit/00eacf8c08195bf232492ef430cbecd78011a64d).
This includes FP16 kernel vectorization, CUDA Graph replay, and FP16 attention
accumulation. The GEMM autotuning proposed in upstream PR #1282 was not adopted.

Both bundles compile the vendored CUTLASS kernels (`cpp/CMakeLists.txt` passes
`/Zc:preprocessor` and `/Zc:__cplusplus` to cl.exe for those sources). With the
default `cudaUseFusedFFN = auto`, an FP16 handle on a compute capability 8.0+ GPU
uses the fused FFN kernel for the transformer FFN shapes it supports, once its
startup probe passes. The log then says `using CUTLASS fused FFN kernel`.

`cudaUseInt8` comes from upstream PR
[#1335](https://github.com/lightvector/KataGo/pull/1335), merged here at its head
`28e17f26` while it was still open upstream. It replaces the INT8 projections of
upstream PR #1315, which used the same key. It defaults to `false`. With `true`, an
FP16 handle on a compute capability 8.0+ GPU runs whole transformer blocks in INT8
for nets with 32 channels per attention head on boards up to 19x19, and the log says
`using INT8 for transformer blocks`. Otherwise it stays in FP16 and logs the reason.
[Compiling.md](../Compiling.md#int8-for-transformers-in-cuda) has the requirements
and the related keys. This fork adds two changes to that PR:

- Nets whose blocks have 384 channels and an FFN width of 1152 use kernels with
  smaller tiles for batches of up to 8 (`SMALL_TILE_BATCH_*` in
  `cpp/neuralnet/fastcuda_kernels.cu`). The limits were chosen on an RTX 4090.
- Calibration scales the inputs of the QKV and FFN projections before quantizing
  them, and rounds the weights with the largest inputs first
  (`cpp/neuralnet/fastcuda_calibrate.cpp`).

Use INT8 with one NN server thread per GPU (`numNNServerThreadsPerModel = 1`), and do
not run other work on that GPU at the same time. On an RTX 4090 (driver 616.92,
Windows), INT8 occasionally returned wrong outputs or stopped with an illegal memory
access while a second server thread or another process used the GPU. The cause is
unknown. INT8 alone and FP16 showed no such error in the same test, which does not
prove that they are free of it. `benchmark` therefore does not test two server threads
with INT8, and `testgpuerror` evaluates INT8 and FP32 one after the other.

`numNNServerThreadsPerModel` counts threads per net, so it does not prevent the
overlap when one process loads several nets on a GPU. `match` does that when the
bots use different nets. `contribute` does it by default: it also plays rating games
(`maxRatingMatches = 1`) and tests new nets while games run. Leave INT8 off for both
until the cause is known, above all for `contribute`, whose games become training
data.

To decide on `cudaUseInt8` for a GPU, run `benchmark` or `benchmarknn` twice, with
`-override-config cudaUseInt8=true` and with `false`, and check the error with
`testgpuerror -override-config cudaUseInt8=true`. `benchmark`'s Elo estimate
compares thread counts within one run at one precision, so do not apply it to the
visits/s difference between the two runs.

`cudaUseCudaGraphs` defaults to `auto` for FP16 handles, as upstream v1.19.0
does: graphs are on except on compute capability 8.6 GPUs (RTX 30xx, RTX
A2000-A6000, A10, A40), where upstream saw rare illegal memory accesses in graph
replays when a process with two or more NN server threads shares the GPU with
another process. `true` forces graphs on. `false` disables graph capture and
avoids the GPU memory retained by per-batch graphs. The `using CUDA graphs for
forward passes` startup message reports configuration; with the default on a
compute capability 8.6 GPU, `not using CUDA graphs, off by default` appears
instead.

`cudaMmaAttentionFP16Accum` defaults to `true`, as upstream does. The
tensor-core attention kernel is upstream's. With `true` it accumulates the QK dot
products and the unnormalized weighted values (PV) in FP16: slightly faster on
consumer GPUs, but a raw QK dot product or a PV tile sum beyond the FP16 range
overflows, and finite rounding errors can change attention weights even for
models within the exporter's bounds. The exporter defaults to an attention logit
bound of 7500 and checks the PV tile bound against 60000. Setting it to `false`
accumulates both in FP32, which keeps score differences when large terms cancel.

Search `benchmark` and `genconfig` prepare all batch sizes needed for timing,
including a second pass to capture CUDA graphs. This increases startup time and
GPU memory use with the maximum batch size. `benchmark -no-timing-warmup`
skips that additional timing preparation while retaining required backend startup.

`benchmarknn` runs the backend's normal startup warmup on each NN server thread,
as upstream does, then the requested `-warmup` count (default 20) at the benchmark
batch size. A CUDA graph is captured the second time a batch size is used, and the
CUDA startup warmup runs only batch size 1 unless the handle may use cuDNN graph
SDPA attention. So with CUDA graphs and a batch size above 1, use at least two
optional warmups for steady-state comparisons: with `-warmup 0` or `-warmup 1` the
first graph capture falls in the measured region. Before `ec1deee6` the fork also
ran one startup pass at the benchmark batch size, so results with `-warmup 0` or
`-warmup 1` from earlier revisions are not comparable with later ones. Keep the
same model, runtime, board sizes, batch size, thread counts, and warmup settings
when comparing revisions. Measure initial startup time and peak GPU memory
separately from search and NN throughput; a successful build establishes no speedup.

Before GPU acceptance, run the existing `runcudaopttests.sh` / `testgpuerror`
checks with Eigen references, including Transformer and HumanSL models, graph
on/off and FP16/FP32 accumulation, and multi-thread startup. Preserve the exact
engine/model hashes and runtime/GPU details with repeated-run results. CUDA 12/13
bundle CI and the Eigen startup tests do not execute these GPU paths.

The standalone CUDA regression checks FP32 accumulation (`false`) on head
dimensions 32 and 64 with large values, raw scores beyond the FP16 range, and
cancelling scores. From the repository root, compile for your GPU (RTX 4090
shown) and run:

```sh
nvcc -std=c++17 -arch=sm_89 cpp/tests/testcudaattentionrange.cu -o testcudaattentionrange
./testcudaattentionrange
```

The export-limit regression uses real tiny Transformer checkpoints on CPU and
requires PyTorch and pytest. Run it from the repository root:

```sh
python -m pytest -c pytest.ini python/tests/test_export_attention_bound.py
```

## Build helper checks

```powershell
python -B -m unittest discover -s scripts -p test_windows_cuda_bundle.py -v
```

These checks reject modified dependencies, unsafe/colliding archive paths,
missing DLL imports, dynamic zlib/MSVC imports, mismatched source identities,
incomplete file inventories, and modified ZIP members. They also cover both
official runtime layouts and deterministic ZIP construction for fixed inputs.

## CI cache policy

CI caches only the original hash-locked downloads, keyed by target profile and
that profile's lock-file hash. A cache hit does not skip input verification,
SDK assembly, builds, native tests, PE inspection, or ZIP verification.
For cache scope, manual warmup, cancellation and retention, see
[the fork CI guide](KG_CI.md). The cache is not a release or GPU approval record.
