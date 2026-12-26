# Optimization and What-If Report — ROCmInfer on RDNA2 (RX 6700 XT)

Status: synthesis note, 2026-12-22. Sources: `ML-NEW-TECH.md` (Parts 1–15 + Part 13 addendum), `ARXIV_RDNA2_OPTIMIZATION_PLAN.md`, `DEBATE_SPEC_KV_ENGRAM.md`, `EXTENSION_LEVERAGE_AND_INNOVATION.md`, `LONG_CONTEXT_KV_NOTES.md`. Evidence labels: **M** = measured on this host, **C** = code/arithmetic, **E** = estimate/hypothesis. Numbers labelled "expected" are hypotheses to be closed by trace, not claims.

## 1. Executive summary

- Target: RX 6700 XT (gfx1031, 20 WGP/40 CU, 12 GB GDDR6, 3 MB L2 + 96 MB Infinity Cache, wave32, no matrix cores, no BF16 dot), Ryzen 5 5600X AVX2, 48 GB DDR4, Windows 11 WDDM, HIP 7.18.
- Baseline anchors: dense Qwen3.5-2B PTQ1_0 payload 418,184,448 B; weight-stream floor 1.124 ms at 372 GB/s; 24-token prefill ~88 ms (272 tok/s); decode ~7.15 ms/token (140 tok/s); FP32 FMA 7.75 TFLOP/s. Qwen4 today: ≤2K context, ~7.4 s prefill, ~0.22 s/token, 800 route syncs (drafts=0).
- The dominant bottleneck is not math: prefill is 87% host/sync/launch gap; decode is 44% gap. Launch floor 0.5–0.6 us host, 0.64–0.81 us inter-kernel gap; WDDM event pair 24–54 us. Multi-stream gives 0.856× (serialized).
- Cheapest correct sequence that unlocks capabilities: S0 state/cursor plumbing → S1 n-gram speculative loop → S2 GDN/PLE/QSA rollback (ReplaySSM) → S3 Qwen4 QSA indexer + MTP → S4 ROT4 KV → S5 DeepSeek4 loader → S6 Engram/page cache + async I/O → S7 (P2) TurboQuant QJL / paged KV.

## 2. Target and baseline

| Item | Value |
|---|---|
| GPU | RX 6700 XT, gfx1031, 40 CU/20 WGP, 12 GB GDDR6, 3 MB L2 + 96 MB Infinity Cache, wave32, 64 KiB LDS/block |
| Sustained DRAM read | 372 GB/s (M) |
| FP32 FMA | 7.75 TFLOP/s (M) / 5.48 TF/s bench_isa (M) |
| HIP graph tiny probe | 1000 eager 1.86 ms vs 1000 2-kernel graph replays 2.45 ms (not a free win) |
| Dense 2B payload | 418,184,448 B (PTQ1_0); head embedding 111,247,360 B (26.6%) |
| Decode floor | 1.124 ms (1.089 ms at 384 GB/s); head GEMV 0.30 ms |
| Prefill | 24-token ~88 ms (272 tok/s); compute-issue-bound at T≥24 |
| Decode | ~7.15 ms/token (140 tok/s); weight-bandwidth-bound |

## 3. Optimization list

### 3.1 CPU

| # | Optimization | Mechanism / source | Expected | Label |
|---:|---|---|---|---|
| 1 | Overlapped I/O ring | IOCP/pre-created overlapped reads QD8–16 into pinned ring; read gate/up/down extents in one batch | Cold prefill gaps 2.08 s → <0.4 s | E |
| 2 | Pin/prefetch PLE and Engram rows | Row ids deterministic from token + drafts; async reads before the layer needs them; Qwen4 PLE 13.4 GiB fits 41 GiB free RAM | Remove per-token 1.4 KB random read stalls | E |
| 3 | PrefetchVirtualMemory / sequential hints | Prefetch next layer's hot experts while kernels run; prefer buffered page-cache reads | Less host wait on warm experts | E |
| 4 | Write-combined pinned staging | `hipHostMallocWriteCombined` for CPU-filled staging; benchmark memcpy+H2D | +10–20% H2D | E |
| 5 | CPU AVX2 miss-share for experts | G7 expert FFN on CPU matrix engines; attention stays on GPU | Expert weights never cross PCIe | E |
| 6 | Device argmax | `argmax_rows_f32` + 4-byte id readback (full-vocab D2H 24.03 MB → 0.191 MB) | No host 248k scan | M |
| 7 | RoPE pos in kernel arg | Implicit positions `pos0 + t`; remove per-forward position H2D + sync | Fewer syncs | M |
| 8 | PLE/Engram page cache | Bounded 4 KiB page cache (64 MiB Qwen4 / 128–256 MiB DS41); aligned reads; optional Qwen4 full-RAM residency | Lower cold traffic | E |
| 9 | Overlapped MappedFile reads | `FILE_FLAG_OVERLAPPED \| FILE_FLAG_RANDOM_ACCESS`; per-read OVERLAPPED+event; QD4 3.56 GB/s | 1.84× cold prefill (DS-V2 9.6→17.6 tok/s) | M |
| 10 | Host-slot prefetch pool | 4 worker threads reserve hot experts in pinned slots; `acquire` waits + H2D | Cold prefill 2.49→2.04 s (Qwen4) | M |
| 11 | Batch mapped-row prefetch | `PrefetchVirtualMemory` once per batch of scattered row offsets | Less page-fault stall | M |
| 12 | Pinned H2D (not bottleneck) | 27.7 GB/s regular, 27.9 GB/s write-combined | H2D is not the limit | M |

### 3.2 GPU (RDNA2)

| # | Optimization | Mechanism / source | Expected | Label |
|---:|---|---|---|---|
| 1 | GDN chunk/recurrence fusion | Warp-per-row kernel, 128-wide FP32 state in 4 VGPR/lane across T, fuse pred+update for decode; reads/writes 1 MiB/layer state once | Removes ~1.3 GiB state round-trips + 864 launches per 24-token prefill | E |
| 2 | PTQ GEMV/GEMM memory pipeline | Coalesced row loads into LDS (448/1344 B, 64 B multiples), conflict-free lane-per-28B-block LDS reads (stride 7 dwords), x in LDS, decode-once across T, software-pipelined next row/block | Decode ≤2.0 ms (stretch ≤1.25× floor); 24-token prefill ≤25 ms | E |
| 3 | Producer/epilogue fusion | Fuse norm+rotate, conv+SiLU+state, paired gate/up SwiGLU, residual add, attention merge+gate+rotate, final norm+rotate; preserve BF16 public boundaries | Fewer launches, less gap | E |
| 4 | HIP graph capture (steady-state decode) | Capture decode with zero per-token H2D/sync/alloc except single async output-ring transfer | Lower gap | E (tiny probe not a free win) |
| 5 | A16-fast scaled FP16 dot2 probe | `V_DOT2_F32_F16` 2× issue reduction if probes/oracles pass | 2× issue | E |
| 6 | A8 opt-in INT4 | `V_DOT4_I32_I8` with per-32 FP32 scale + exact int32 sum | 4× issue; `--linear-policy allow-a8` only | E |
| 7 | Attention GQA-shared flash prefill | One block per (token, KV head), reuse K/V across 4 query heads; up to 4× KV traffic cut | Up to 4× KV traffic cut | E |
| 8 | Split-KV decode | Deterministic fixed-order merge fused with gate+rotate | Decode throughput | E |
| 9 | Memory-hierarchy/cache probes | Footprint sweeps on 3 MB L2 + 96 MB Infinity Cache; documented GLC/DLC/SLC hints; LDS/LUT conflict + occupancy sweeps | Measured, not fabricated | M/E |
| 10 | ROT4 opt-in KV (storage) | `nvfp4` rotated 4-bit (E2M1 + UE4M3/16) after D256 Hadamard | 3456 B/token vs 12288 B/token (3.56×) | E |
| 11 | Context-lookup speculative decoding | GDN state recovery via ReplaySSM; lossless oracle | Draft gain, zero new weights | E |
| 12 | G7 disk-backed MoE tier | Demand-paged aligned IOCP ring + grouped rows, decayed-LFU/Least-Stale cache, CPU AVX2 share | Expert offload on consumer SSD | E |
| 13 | Fused MoE kernels | `fused_gate_up_silu_kernel`, `fused_down_scatter_kernel`; route top-k normalization merged into selection | Bitwise identical in unit tests | M |
| 14 | Coalesced GDN state layout | `[v_head][i=j&31][tid=d*4+(j>>5)]`, 512 contiguous floats | GDN 3.55→3.14 ms (M) | M |
| 15 | LDS-staged activation strips | SK=1 decode matmuls, bank-conflict-free swizzle, shared across 8 row warps | Less LDS conflict | E |
| 16 | Async global_load_lds / ds_read_b128 / LDS double buffer | Inline asm + inline-asm intrinsics verified available | Less load latency | E |

### 3.3 Dense model handling

| # | Item | Detail |
|---:|---|---|
| 1 | Qwen3.5-2B PTQ1_0 payload | 418,184,448 B (14,688,256 × 28 B blocks + 6,913,280 B F32 controls) |
| 2 | Head GEMV first-class target | 111,247,360 B tied embedding = 26.6% payload ≈ 0.30 ms of decode floor |
| 3 | Non-embedding ternary | ~1.37 B weights ≈ 2.74 GFLOP/token; 65.9 GFLOP for 24-token prefill; ~8.5 ms at FMA rate if perfectly issued |
| 4 | Prefill regime | Compute-issue-bound at T≥24 |
| 5 | Decode regime | Weight-bandwidth-bound (1.124 ms floor) |
| 6 | Default KV contract | BF16 K / FP16_RNE V = 12,288 B/token (2B, 6 full-attn layers, 2 KV heads, D=256) |
| 7 | ROT4 KV | 3,456 B/token (3.56×): 8K 100.7→28.3 MB; 1M 12.0→3.38 GiB |
| 8 | ROT4 coherence | Fixed normalized Sylvester Hadamard H_256; Q/K/V rotate once; inverse H_256 once after complete V reduction; merge in rotated V domain; context copy byte-for-byte; snapshot format ID must encode rotation |
| 9 | Graph capture | Steady-state decode; single async output-ring transfer |
| 10 | Paged KV (host-backed) | Evicted dirty BF16 pages in lazily allocated pinned host chunks; Qwen4 sparse QSA fetches only selected 4-token block pages; 2,238-token prompt, 16 MiB pool: 201,140 evictions / 194,026 host loads, output ids 332 19 332 identical to flat baseline |
| 11 | Context cap / VRAM reserve | `max_context` up to 1,048,576; automatic reserve subtracts growth over 1024-token baseline; at `max_context ≥ 131072` and `prefill_chunk ≤ 128`, fixed reserve drops 2 GiB → 1 GiB |

### 3.4 MoE model handling

| # | Item | Detail |
|---:|---|---|
| 1 | Qwen4-35B-A3B | qwen4exp, 41 blocks (40 main + MTP block 40), hidden 2048, 16 Q / 2 KV ×256, 256 experts top-8, Q4_K/Q5_K/Q6_K/Q8_0; PLE table 14.08 GB; MTP block 59.5 MB dense + 26.7 MB routed experts per draft step |
| 2 | DeepSeek-V4-Flash | deepseek4, 43 blocks, hidden 4096, 64 heads ×512, 160 experts top-6, expert FF 2048, hash layers 0–2, HCA/CSA compressors, Q2_K down experts; cache 21.9 MiB @4K → 1.93 GiB @1M |
| 3 | DeepSeek-V4.1-Flash | deepseek41, 40 layers, hidden 5120, 64 heads ×512, 192 experts top-6, expert FF 2304, ratios [0,0,18×2,20×1], kv_source_layers [2,8,14,20], indexer source layers [2,8,14,20,24,28,32,36]; Engram table 103 GiB |
| 4 | Qwen3.8-Flash (REAP) | qwen4exp, 48 blocks, hidden 2560, 24 Q / 2 KV ×256, 320 experts top-10, expert width 640, 16 GDN/48 value heads; 320,001,536-row IQ4_NL table |
| 5 | Qwen4 QSA indexer | Top-512 blocks (≤2051 cells), tail always selected; currently absent → `max_context > 2048` throws; must land before MTP/long-context |
| 6 | MTP block 40 | Full QSA+MoE layer; own indexer + KV; draft cost dominated by shared 540,344,320 B output head (3 drafts = 1.62 GB extra reads) |
| 7 | Speculative decoding | Context-lookup drafting (zero device cost, header-only port of NInfer `lookup_draft.h`); MTP; DSpark; adaptive draft width (start 2) |
| 8 | State rollback | ReplaySSM records: Qwen4-35B-A3B snapshot 61.41 MiB + 0.828 MiB/position (T=6 log 4.97 MiB), 74–86× smaller than per-draft snapshots; needs second GDN state buffer (60 MiB) or one checkpoint copy per round |
| 9 | Expert prefetch | Host-slot pool (4 workers), overlapped I/O; prefetch_launched/consumed/failed counters |
| 10 | Expert cache policy | Decayed-LFU / Least-Stale-class; demand-paged aligned IOCP ring + grouped rows; CPU AVX2 share; no hot D2H |
| 11 | KV source-layer-only allocation (DS41) | Allocate latent/key/scale cache only when `w.kv_source`; saves 1.20 GiB @128K (1.09 GB + 246 MiB → 94.37 + 22.28 + 5.41 MB) |
| 12 | Device indexer top-k | Avoid host D2H + sync per index-source layer (8 layers × up to 16 MB D2H at chunk 64) |
| 13 | Engram/PLE page cache + RAM/hot modes | Bounded 4 KiB page cache; Qwen4 full-RAM residency (14.08 GB); DS41 hot-row mode; layer-start prefetch |
| 14 | Hash routing (DS4) | Layers 0–2 route by `ffn_gate_tid2eid` I32 table (3.1 MB/layer); sqrt-softplus weights, clamp 6.1e-5, ×1.5, no bias; needs raw I32 upload + `route_hash` kernel |
| 15 | MFlashKV borrowings (P2) | 4 KiB-aligned KV pages, global LRU shared across layers/requests, prefill-tail warming, split submit/complete I/O; Windows/RDNA2 transport gaps (no RoCE, no dedicated NVMe kernel) |
| 16 | ROT4 VRAM headroom | Qwen4 128K: 2.66 GiB BF16 → 0.86 GiB ROT4, freeing ~1.8 GiB (≈600–900 expert slots) |

### 3.5 KV cache / long context

| # | Item | Detail |
|---:|---|---|
| 1 | Strata lessons | Prefill chunk size is a two-sided tradeoff (16K/32K fresh prefill up vs decode variance); NVMe SAVE/restore feasible (1M image 14.445 GiB, SAVE 7.102 s, RESTORE 6.107 s); aligned streaming writes + fsync + atomic publish; learned expert profile persistence; measurement hygiene |
| 2 | MFlashKV verdict | Not directly usable on Windows/RDNA2 (no RoCE, no local-NVMe GPU-initiated path, no gfx1031 validation, model co-design dependency); borrow page sizing, global LRU, prefill-tail warming, split I/O |
| 3 | ROT4 coherence contract | Exact codec/transform (H_256 once), path coherence (all writers/rotators/mergers), metadata/snapshot coherence (format ID encodes rotation, cross-format restore rejection) |
| 4 | ROT4 decode attention | Rotate Q once per head/token in registers; read packed K/V coalesced; FP32 FMA default (Q is BF16-range); inverse H_256 once after complete V reduction; then gate in primal space; hidden-width rotation separate |
| 5 | FlagRot (QK-norm safety) | QK-norm keys are flat; whole-head rotation raises NVFP4 K KL +215% on Qwen3-8B; selective per-32 {I,H32} cuts INT4 RTN KL 47%; flag fits in free sign bit of positive UE4M3 scale (9 bits per 256-dim head, 16 free) |
| 6 | TurboQuant QJL (P2) | Residual adds 1 bit/value + residual norm on K (+36 B/vector Qwen4 = +720 B/token, +90 MiB @128K over ROT4); distinct 3-bit TQ codec (2-bit polar + 1-bit QJL ≈3.125 b/v): Qwen4 4000 B/token, dense 2B 2400 B/token; needs fused decode kernel |

### 3.6 Speculative decoding / rollback

| # | Item | Detail |
|---:|---|---|
| 1 | No speculative loop today | `lookup_draft_tokens` declared in `engine.h` but never read; `generate_tokens` one-token-at-a-time, sync D2H logits → host argmax → forward |
| 2 | Rollback hooks missing | Qwen4 GDN conv/recurrent, PLE conv history, q4_history; DS41 compressor tails, window ring, history; QSA KV no kv_len truncation; kernels mutate state in place |
| 3 | ReplaySSM records | 61.41 MiB + 0.828 MiB/position (T=6 log 4.97 MiB), 74–86× smaller than per-draft snapshots |
| 4 | Context-lookup drafting | Header-only port of NInfer `runtime/contract/lookup_draft.h` (270 lines) + verify/rollback loop; no new weights |
| 5 | MTP draft cost | 3 drafts = 1.62 GB extra head reads (≈5.4 ms at 300 GB/s ideal); cap drafts at 2 until proposal head/shortlist |
| 6 | DSpark companion | deepseek4-dspark, 1,311,598,048 B, 32 tensors `mtp.0.*`, stage_count=1, block_size=5, markov_rank=256, target_layer_ids [40,41,42]; no markov_w1/w2/conf_proj/mask_embd tensors |

## 4. What-if scenario

Scenario: Run **Qwen4-35B-A3B** on the RX 6700 XT target, cold then warm, at increasing context, with optimization stacks applied. Baseline numbers from `DEBATE_SPEC_KV_ENGRAM.md` (supplied, no trace yet) and `EXTENSION_LEVERAGE_AND_INNOVATION.md` (traced). All "expected" figures are hypotheses.

| Stack | Context | Prefill (cold) | Decode | VRAM (KV+state) | Notes |
|---|---:|---|---|---|---|
| A — today (dense attention, no indexer) | 2K | ~7.4 s prefill, ~0.22 s/token | ~0.22 s/token | KV 40.96 MB BF16 + state | 800 route syncs (drafts=0); no spec, no KV compression |
| B — S0–S2 (plumbing + n-gram spec + ReplaySSM rollback) | 2K | ~2.0 s (S2b cold 2.038 s) | ~0.29 s/20 tok (66–69 tok/s) | Same | Route syncs 800→120; rollback verified token-identical incl. forced bad drafts |
| C — S0–S3 (QSA indexer + sparse attention + MTP drafts=2) | 32K | Estimate: <1 s warm prefill after cold I/O (E) | Estimate: 80–100 tok/s (E) | KV 655 MB BF16 | Indexer top-512 blocks (≤2051 cells); MTP drafts=2 (cap) |
| D — S0–S6 (full stack incl. ROT4 + Engram page cache + async I/O) | 128K | Estimate: cold dominated by I/O; warm prefill ~147 tok/s-class (E) | Estimate: 80–100 tok/s (E) | KV 0.86 GiB ROT4 + 1.45 GiB indexer/table/state; experts via G7 tier | ROT4 frees ~1.8 GiB (~600–900 expert slots); DS41 source-only cache saves 1.20 GiB @128K |

What-if questions and answers (from the docs):

1. **What if we naively add ROT4 to Qwen4 with whole-head rotation?** Quality trap: QK-norm keys are flat; whole-head rotation raises NVFP4 K KL +215% on Qwen3-8B. Must default to FlagRot selective per-32 {I,H32} with zero extra bytes (flag in UE4M3 sign bit). Test KLD on real Qwen4 logits.
2. **What if we alias TurboQuant QJL with nvfp4?** Wrong: QJL residual is a distinct codec (3-bit TQ, +36 B/vector on K). Keep as separate opt-in profile after ROT4; never alias byte-different formats.
3. **What if we ship MFlashKV directly?** Not feasible: no Windows WDDM path, no local-NVMe GPU-initiated path on RDNA2, no gfx1031 validation, model co-design dependency. Borrow ideas only (page sizing, global LRU, prefill-tail warming, split I/O).
4. **What if we prefetch experts aggressively with a cache?** Literature warns naive next-layer/last-token prefetch and LRU are weak and prefetch can hurt with a cache. Use decayed-LFU / Least-Stale-class with measured A/B.
5. **What if we assume multi-stream helps?** Measured 0.856× on this WDDM stack (serialized/slower). Do not rely on it.
6. **What if we assume HIP graph is a free win?** Tiny probe: 1000 eager 1.86 ms vs 1000 2-kernel graph replays 2.45 ms. Capture only steady-state decode; measure.
7. **What if we skip state rollback?** Draft verification corrupts GDN/PLE/QSA state; no rollback hooks today. ReplaySSM records are 74–86× smaller than per-draft snapshots — use them.
8. **What if we allocate compressed KV for every DS41 layer?** Wastes ~1.20 GiB @128K, ~7–8 GiB @1M (OOM). Allocate only at `kv_source` layers.

## 5. Correctness gates (must pass before any opt-in ships)

- Independent FP64 oracle on represented stored bytes (G4 baseline).
- Byte-for-byte codec/rotation tests vs upstream reference for identical BF16 inputs (H256 rounding order).
- KLD / perplexity / top-1 / long-context recall before/after for KV profiles.
- Coherence tests: prefill/decode/graph/replay/context-reuse/speculative paths use the same rotated Q/V and single inverse H_256; no second inverse rotation; context copy byte-for-byte; cross-format restore rejection.
- Rollback equality: speculative decode matches greedy output exactly, including forced bad drafts (`spec_accepted == spec_batches`, accepted=1).
- Trace evidence: per-op bytes/bandwidth, launch counts, sync counts, D2H volume, before/after wall time; never fabricate Infinity Cache hit counters.
- A8/KV quality gates empirical on real model tensors, not inferred from other models.

## 6. Risks and open items

- No trace yet for Qwen4 beyond supplied baseline; all "expected" gains are hypotheses.
- DeepSeek-V4-Flash (`deepseek4`) not implemented; Q2_K (type 10) unsupported — blocker for DS4.
- Qwen4 QSA indexer + MTP block 40 not loaded; `max_context > 2048` throws.
- Indexer selection is host-side with full D2H + sync per layer — must move to device before long-context verification.
- Engram/PLE reads go through mmap page faults with no engine cache or RAM mode.
- Windows/WDDM transport gaps prevent direct MFlashKV/Strata-style GPU-direct I/O adoption.
- Q2_K decoder, hash routing, QSA sparse attention, ROT4 codec, and Engram page cache are all unimplemented as of the docs' snapshot.

## 7. Micro-benchmark measurements (measured, M)

Harness: `tools/microbench.c` (portable C). Target host: Windows, AMD Radeon RX 9070 XT (gfx1201, RDNA4), 32 CUs, 2.4 GHz, 8 MB L2, 16 GB VRAM @ 1259 MHz on 256-bit bus (hipinfo, 2026-12-24). That host is not reachable from this Linux container, so the numbers below are from the cloud CPU only and are **not** RDNA4 measurements. They validate the algorithmic paths and the harness. To get true M numbers, build and run on the Windows host: `cl /O2 /arch:AVX2 microbench.c` (MSVC) or `gcc -O3 -march=native microbench.c -o microbench.exe` (MinGW), then run `microbench.exe` and paste the output back here. Label below is M for "measured on the host that ran the binary"; the host is stated per row.

Host: cloud CPU (x86-64 Linux, gcc -O3 -march=native), 2026-12-24. No GPU/ROCm available in this container, so GPU-side paths (GDN fusion, PTQ GEMV, attention) are not measured here; only the CPU algorithmic paths below are measured.

### 7.1 2-bit KV path (uniform min/max, 4 levels, block size 32)

| N (floats) | Encode (ms) | Encode (MB/s) | Decode (ms) | Decode (MB/s) | Ratio | RMSE | Cosine |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 262,144 | 0.662 | 1584.27 | 0.123 | 8512.94 | 8.00 | 0.17508 | 0.961334 |
| 1,048,576 | 2.902 | 1445.33 | 0.591 | 7100.91 | 8.00 | 0.17533 | 0.961225 |

Notes: ratio 8× (FP32 4 B → 0.5 B/value incl. per-block min/max overhead at block 32). Reconstruction error RMSE ~0.175, cosine ~0.961. This is a naive uniform quantizer, not the ROT4 codec (Hadamard + nvfp4) or TurboQuant QJL; it establishes a floor/ceiling for a 2-bit KV path. Label M (cloud CPU).

### 7.2 AnchorKV-style anchor-residual KV compression (anchor every 20th vector, int8 residual)

| Vectors | Dim | Anchors | Encode (ms) | Encode (MB/s) | Decode (ms) | Decode (MB/s) | Ratio | RMSE | Cosine |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 128 | 205 | 0.722 | 2902.90 | 0.068 | 30620.77 | 3.25 | 0.00407 | 0.999975 |
| 16,384 | 128 | 820 | 2.753 | 3046.83 | 0.913 | 9190.16 | 3.25 | 0.00407 | 0.999975 |

Notes: 3.25× compression with near-lossless reconstruction (cosine 0.999975, RMSE 0.004). AnchorKV's published claim is 20× with zero token loss; this simplified anchor-every-20 + int8-residual variant does not reach that and is not the published method (no learned anchor selection, no residual compaction). Use as a lower bound on what a simple anchor-residual scheme costs; the published 20× needs its own measurement. Label M (cloud CPU).

### 7.3 Elbow MoE routing (sort + largest-gap elbow, cap 8)

| Tokens | Experts | Cap | Iters | Time (ms) | us/token | Avg selected | Max load | Mean load | Imbalance |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 256 | 8 | 50 | 3.514 | 13.73 | 0.08 | 140 | 4.01 | 34.93 |
| 1024 | 128 | 8 | 50 | 3.556 | 3.47 | 0.08 | 541 | 31.27 | 17.30 |

Notes: O(E log E) per token sort dominates; imbalance is high (140 vs mean 4 on 256 experts) because the elbow picks a variable, sometimes large, expert set and the synthetic logits have a hot cluster. This is a throughput/imbalance probe for a naive elbow router, not a quality measurement. A production router needs a bounded top-k and a load-balance term. Label M (cloud CPU).

### 7.4 What this does and does not establish

- Measured (M, cloud CPU): encode/decode throughput and reconstruction error for the two KV paths, and routing latency/imbalance for the elbow router.
- Not measured: any RDNA2 GPU quantity (Infinity Cache hit rate, DRAM bandwidth on gfx1031, kernel launch/sync counts, HIP graph effects, GDN/PLE state, expert I/O). Those remain E/hypotheses in sections 3.1–3.6 until traced on the target host.
- The harness is intentionally simple and portable; it is a smoke test for the algorithmic paths, not a reproduction of AnchorKV's published method or of the engine's fused kernels.

## 8. Source index

- `ML-NEW-TECH.md` — Parts 1–15 (mechanism menu, constrained hardware, VRAM reduction, cross-model KV reuse, dense model, MoE streaming, microcontrollers, engineering docs' citation base = 268 papers incl. 57 addendum).
- `ARXIV_RDNA2_OPTIMIZATION_PLAN.md` — literature review + optimization plan (O1–O11, annotated bibliography A/B/C).
- `DEBATE_SPEC_KV_ENGRAM.md` — adversarial review: top findings 1–15, S0–S7 sequence, rollback/ReplaySSM, ROT4/TurboQuant/FlagRot, DS4/DS41/Qwen4 geometry census.
- `EXTENSION_LEVERAGE_AND_INNOVATION.md` — verified platform inventory, pipeline flowchart, lever assessment (host/disk/staging, GPU), S1–S4b measured deltas.
- `LONG_CONTEXT_KV_NOTES.md` — Strata lessons, MFlashKV usability verdict, ROT4 coherence contract, implementation status (context cap, paged KV).
- `tools/check_citations.py` — citation resolution check (engine documents now 0 "no entry"; remaining failures are by-design "no snapshot" for newer IDs).
