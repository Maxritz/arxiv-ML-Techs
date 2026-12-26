# CPU Inference — Two Tables

Two filtered tables of the CPU papers in [`ML-NEW-TECH.md`](ML-NEW-TECH.md): one by engine part, one
restricted to results that were measured on real CPU or hybrid CPU–GPU hardware.

**What this file is.** A digest of digest entries. Every row restates a paper that already has an entry
in `ML-NEW-TECH.md`; the arXiv ID links there, and the ID resolves on `arxiv.org`. Two rows are the
exception: AdaptiveSD (2607.03876) and MoE offloading (2312.17238) were read from their v1 PDFs on
2026-12-10, because their abstracts state no number at all. Those figures are labelled `body` and are
not comparable with the abstract figures around them, since an abstract is where authors put their
best case.

**Conventions.** Same as the rest of the repo:

- Numbers are author-reported, from the abstract, on the authors' own hardware and workload. They are
  leads, not facts, and are not comparable across rows.
- `none` means the abstract states no number. It does not mean the paper is weak.
- `body` marks a number taken from the paper text rather than the abstract. There are two such rows,
  and they are marked because the repo's normal rule is abstract-only.
- Every number carries its condition. A ratio without its workload, batch or cache size is not a result.
- Title is short. The theme tag is in the mechanism column: `[quant]`, `[kv]`, `[prefill]`, `[moe]`,
  `[spec]`, `[mtp]`, `[engine]`, `[measurement]`, `[negative]`.

---

## Table 1 — CPU optimisation and inference, by engine part

Grouped by the part of the engine the paper changes, not by section number in the digest. Rows come
from Parts 2, 5, 6 and §33, §39, §43, §47, §53, §55, §58, §59, §63, §64, §74–§79 and §85 of
`ML-NEW-TECH.md`.

| arXiv | Title | Mechanism (one short clause) | Best reported number | Where it fits |
|---|---|---|---|---|
| [2407.00088](https://arxiv.org/abs/2407.00088) | T-MAC | [quant] Bit-wise LUT replaces multiply-accumulate for low-bit weights, no dequantize step | Up to 4× throughput and 70% lower energy than llama.cpp; BitNet-b1.58-3B at 30 tok/s single-core / 71 tok/s eight-core on M2-Ultra, 11 tok/s on a Raspberry Pi 5 | Low-bit CPU kernel |
| [2512.06443](https://arxiv.org/abs/2512.06443) | Vec-LUT | [quant] One unified LUT across parallel tokens, so a single 1→N lookup serves all of them | Up to 4.2× over LUT baselines across 5 edge devices and 3 LLMs, inside llama.cpp | Low-bit CPU kernel |
| [2607.14618](https://arxiv.org/abs/2607.14618) | PolyQ | [quant] Channel-wise bit allocation plus compile-time clustering into bit-homogeneous blocks | 70.8% less activation-reorder traffic; 2.4–32.1% better perplexity than the baseline at 3 bit | Quantizer and kernel co-design |
| [2607.14622](https://arxiv.org/abs/2607.14622) | ExaGEMM | [quant] Associative in-register computing for 1/2/4-bit GEMM on ordinary CPUs | 13.29× — modelled on gem5 and analytics, not measured on silicon | Low-bit CPU GEMM (modelled) |
| [2609.16338](https://arxiv.org/abs/2609.16338) | BITCOS | [quant] Distribution-adaptive ternary assignment and packing below 1.585 bits/weight | 1.18× on CPU against the conventional five-trit-per-byte packing | Ternary packing |
| [2602.20662](https://arxiv.org/abs/2602.20662) | TOM | [quant] Ternary weights as standard-cell ROM beside SRAM adapters, power-gated | 3,306 tokens/s on BitNet-2B — custom silicon, not a CPU | Low-bit accelerator |
| [2510.15926](https://arxiv.org/abs/2510.15926) | TeLLMe v2 | [quant] Table-lookup ternary matmul on a low-power edge FPGA, prefill and decode | 25 tok/s decode and 0.45–0.96 s TTFT for 64–128-token prompts under 5 W | Low-bit edge accelerator |
| [2608.00720](https://arxiv.org/abs/2608.00720) | CascadeLUT | [quant] LUT-based streaming inference with no multipliers | 4–12.5× lower latency and 3–5× throughput on bandwidth-limited hardware (FPGA) | Low-bit edge accelerator |
| [2603.01058](https://arxiv.org/abs/2603.01058) | TriMoE | [quant] Splits non-hot experts by memory type: AMX CPU path versus DIMM near-data processing | Up to 2.83× over state of the art — modelled split, not one measured machine | Hybrid memory placement |
| [2606.12876](https://arxiv.org/abs/2606.12876) | Drop-by-Drop | [quant] Additive codebooks, one trained artifact served at several bit-widths | none | Precision chosen at deployment |
| [2608.08081](https://arxiv.org/abs/2608.08081) | RotaryQuant | [quant] Bit-width by architectural role, LRU expert paging, fused 3-bit KV path | Gemma 4-26B-A4B and Qwen3-30B-A3B inside 16 GB, 9–19 tok/s at ΔPPL ≤ +0.0012 | Tight-VRAM local serving |
| [2611.08363](https://arxiv.org/abs/2611.08363) | StrataFlux | [quant] Streams refinement bits from RAM and SSD instead of whole coarse tensors | 95.4% of the quantized base's throughput; 2-bit Qwen3-8B AIME 11.0% → 47.1% | Precision as a traffic budget |
| [2611.07105](https://arxiv.org/abs/2611.07105) | NUMA-Torch | [prefill] Compiler-level sharding of weights across sockets, thread pools kept local | 2.63× prefill over the NUMA-unaware path | Prefill on multi-socket CPUs |
| [2610.38809](https://arxiv.org/abs/2610.38809) | CACPU | [prefill] Cache-blocked attention for concurrent long prefills on CPU | 2.01× over PyTorch SDPA, FlexAttention and SGLang attention | CPU prefill kernel |
| [2606.10493](https://arxiv.org/abs/2606.10493) | Cloud-grade SLOs for local MoE | [prefill] Stream-loads prefill on commodity dual-socket CPUs to close the local TTFT gap | Prefill raised to 1,200 tokens/s | Local MoE prefill |
| [2510.08055](https://arxiv.org/abs/2510.08055) | Layered prefill | [prefill] Layer-granular prefill so each chunk does not re-load the same experts | Redundant weight loads are up to 39% of memory traffic; TTFT up to 70% cut | MoE prefill scheduling |
| [2609.21172](https://arxiv.org/abs/2609.21172) | TierKV | [kv] Predictive KV placement across mobile memory tiers instead of low-rank approximation | Up to 17.6× prefill throughput and 12.5–34% less RAM-resident KV, eight models on three SoCs | KV on a tiered device |
| [2402.07033](https://arxiv.org/abs/2402.07033) | Fiddler | [moe] Expert FFNs on the CPU, attention on the GPU, no expert weights over PCIe | 1.26× single-batch, 1.30× long prefill, 11.57× beam search | CPU–GPU expert split |
| [2504.05897](https://arxiv.org/abs/2504.05897) | HybriMoE | [moe] Per-layer expert placement by measured load, cache follows the schedule | 1.33× prefill and 1.70× decode over the prior hybrid framework | CPU–GPU expert split |
| [2612.13878](https://arxiv.org/abs/2612.13878) | Myla | [moe] CPU as a first-class compute engine; per-expert choice to compute or stream | 1.35× geomean over tuned llama.cpp on seven lean systems; decode predicted to 4.8% error | Lean-hardware MoE |
| [2612.10247](https://arxiv.org/abs/2612.10247) | GPU-initiated CPU expert offload | [engine] CPU hand-off moved from host callbacks into a GPU kernel on Intel GPUs | CPU step 277 → 166 µs per layer; 16.2–17.0 ms/token against 24.1–25.6 ms | Hybrid expert execution |
| [2612.15161](https://arxiv.org/abs/2612.15161) | Expert tiering on unified memory | [moe] One copy per expert, SSD reads land in registered host slots the GPU reads in place | 30.0 tok/s at 82 GiB with 60% resident and MTP drafts; 17.6 tok/s without drafts | Unified-memory tiering |
| [2611.14848](https://arxiv.org/abs/2611.14848) | Tideway | [engine] Host RAM and VRAM managed as one pool with phase-aware layouts | 1.97× end-to-end, 2.40× TTFT, 1.61× decode over the fastest baseline | Consumer-device tiers |
| [2611.11533](https://arxiv.org/abs/2611.11533) | Ostinato | [engine] Targets agent traffic: prefix-cached decode plus short tool-return prefills | Median tool-turn waits cut 2.5–6.6×; sessions 1.36–3.83× faster | Local agent serving |
| [2611.27604](https://arxiv.org/abs/2611.27604) | IsoMoE | [engine] GPU kernel replays the CPU kernel's arithmetic bitwise, lossless 12-bit experts | 1.26× average and 1.54× maximum decode speedup; bitwise identical across placements | Placement-invariant hybrid |
| [2611.04794](https://arxiv.org/abs/2611.04794) | Bevy | [engine] Drops prefetching; runs a resident request ahead into another request's fetch gap | 3.46× llama.cpp decode and up to 1.55× the best prefetching baseline | Prefetching replacement |
| [2609.18110](https://arxiv.org/abs/2609.18110) | SSD-LLaMA | [engine] SSD as the primary weight tier with a layout built for it | 1.52–4.19× prefill and 2.10–15.58× decode; >1 token/s for a trillion-parameter MoE on one RTX 5090 with ≤32 GB RAM | Disk as a weight tier |
| [2610.05123](https://arxiv.org/abs/2610.05123) | HiNa-MoE | [moe] AMX micro-kernels that fuse layout transforms into the token gather | Up to 3.37× faster FFN kernels, up to 2.09× end-to-end | Routed FFN on server CPUs |
| [2611.20119](https://arxiv.org/abs/2611.20119) | CECAR | [moe] Routes and schedules toward experts with the smallest predicted reuse distance | 12.5 tok/s for Qwen3-30B-A3B on a 16 GB card with experts on SSD; 4.5× conventional MoE inference | Cache-hit ceiling routed around |
| [2608.27460](https://arxiv.org/abs/2608.27460) | Vector-index output embeddings | [engine] Output projection plus top-k as a vector search over token embeddings | Up to 82% higher batch-1 decode throughput on CPU (Gemma 3 270M) with quality preserved | CPU decode of a large vocabulary |
| [2609.11744](https://arxiv.org/abs/2609.11744) | py-kvcache | [kv] Measures where the GPU/CPU/NVMe break-even for a cached prefix actually sits | At 80k tokens, 2.0× faster than LMCache; on an H100 the average request falls below break-even | KV on the storage tier |
| [2609.26828](https://arxiv.org/abs/2609.26828) | LM-CXD | [kv] Chunk-aware, compute-asynchronous prefetch from a CXL-SSD | Up to 2.6× (4.03× layerwise) lower TTFT than a stock CXL-SSD, within 1.5× of local DRAM | KV on the storage tier |
| [2609.35065](https://arxiv.org/abs/2609.35065) | TempoKV | [kv] Stages a reusable prefix into the fast tier at the right time, not on demand | 63–91% less protected fast-tier byte-time; p95 TTFT up to 48.0% lower | KV staging |
| [2609.01338](https://arxiv.org/abs/2609.01338) | mzCache | [kv] Handles OS eviction of weights and KV under app switching on a phone | 2.1–5.5× lower TTFT than storage-backed partial offload, shipped as an Android app | On-device memory management |
| [2602.03921](https://arxiv.org/abs/2602.03921) | SpecMD | [kv] Least-Stale eviction, built on the finding that expert access is not temporally local | Up to 85× fewer collision misses than LRU; >88% hit rate and 34.7% lower TTFT on OLMoE with a 5% VRAM cache | Cache policy |
| [2608.07911](https://arxiv.org/abs/2608.07911) | MoE caching replay audit | [measurement] Shows replay semantics, probe sets and event order each change the ranking | 44.2–45.9% stable gap to the offline optimum; a causal next-use predictor recovers −11.4% of it | How to read a hit-rate claim |
| [2609.14507](https://arxiv.org/abs/2609.14507) | WriteScope | [kv] Splits the spilled-KV format in two, for streaming to GPU versus computing on CPU | 1M-token aggregate inference on a 32 GB budget; 1.5–2.5× geomean at ≥8K on A100 | CPU–GPU KV load balancing |
| [2609.16161](https://arxiv.org/abs/2609.16161) | LLM Inference in a Flash! | [kv] Computes inside flash with integer-only quantization and dictionary KV compression | Dynamic KV traffic cut 15× across Llama-3.1-8B and Qwen-2.5-7B | Flash as a compute tier |
| [2610.00888](https://arxiv.org/abs/2610.00888) | Post-training MTP heads | [mtp] Shows MTP heads need only a short post-training run, not the whole pretraining run | K=3 chained heads on frozen Qwen3-8B, ~2.5B tokens, match or exceed jointly trained MiMo-7B | Cheap MTP |
| [2610.28619](https://arxiv.org/abs/2610.28619) | AMTP | [mtp] Horizon chosen by online control from verification feedback, no retraining | 4.1× | MTP on a constrained device |
| [2610.28500](https://arxiv.org/abs/2610.28500) | BitMTP | [mtp] Joint NTP+MTP objective with block-causal attention for ultra-low-bit backbones | 2.2× / 3.3× | Low-bit speculation |
| [2610.02800](https://arxiv.org/abs/2610.02800) | BitNest | [spec] Nests the draft inside the target's bit-widths, so speculation adds no extra weight copy | 95.2% average acceptance and 1.48–1.61× end-to-end over FP16 autoregressive on 7B–8B edge models | Speculation with no second model |
| [2511.14102](https://arxiv.org/abs/2511.14102) | Specter | [spec] Multi-step speculation with quantized expert transfer, so each offload carries more work | 1.50× average (up to 1.88×) better TPOT in single-request inference | Hiding the transfer |
| [2609.14643](https://arxiv.org/abs/2609.14643) | BigMoMo | [spec] Breaks token routing from fragmented flash reads and NPU staging on mobile | 4.83× mean decode over on-demand offloading, 1.82× over the best speculative MoE baseline, up to 80B | Phone-class offload |
| [2603.19289](https://arxiv.org/abs/2603.19289) | Speculating experts | [spec] Speculates which experts the next tokens need, not which tokens to draft | Up to 14% lower TPOT than on-demand CPU loading | Prefetch accuracy |
| [2508.21706](https://arxiv.org/abs/2508.21706) | SpecMoEOff | [spec] Uses the verify window as cover for expert transfer | Up to 2.5× decode throughput over state-of-the-art MoE offloading | Hiding the transfer |
| [2510.10302](https://arxiv.org/abs/2510.10302) | SP-MoE | [spec] Draft model as a prefetch oracle, with a cutoff layer that bounds prefetch depth | 1.07–3.5× TPOT (v3 abstract) | Prefetch accuracy |
| [2607.03876](https://arxiv.org/abs/2607.03876) | AdaptiveSD | [spec] Rule hierarchy plus a learned draft controller, built for GGUF models on pure CPU | body: 0.375× → 0.431× speculative speedup over three runs, so below 1; wasted draft compute 18.4–21.8%; mean inter-token latency 618–781 ms | CPU-constrained speculation |
| [2611.08697](https://arxiv.org/abs/2611.08697) | CPU micro-architecture for agents | [measurement] Sweeps P-core frequency, uncore, active cores and SMT on an Intel edge CPU | P-core 2.5 → 5.5 GHz gives 1.154× single-agent and 1.341× eight-agent latency | CPU-side agent latency |
| [2603.12465](https://arxiv.org/abs/2603.12465) | TaxBreak | [measurement] Decomposes host-visible orchestration cost into its three layers | MoE dispatches 8–11× more kernels per token than dense; a faster host cuts orchestration 10–29% and latency up to 14% | Host-side overhead |
| [2606.10154](https://arxiv.org/abs/2606.10154) | Quality is not a safety proxy | [negative] Audits 7-level GGUF ladders across 6 families; quality and refusal decouple | Refusal rate drops 12–68 percentage points while benchmark quality stays stable | Safety under GGUF |
| [2505.06461](https://arxiv.org/abs/2505.06461) | Challenging GPU dominance | [negative] A 1B model on an iPhone: CPU-only against GPU-accelerated llama.cpp | 17 tok/s CPU-only (two threads, F16) versus 12.8 tok/s with the GPU | The accelerator does not always win |
| [2511.07425](https://arxiv.org/abs/2511.07425) | LLM inference on single-board computers | [measurement] 25 quantized models across Pi 4, Pi 5 and Orange Pi 5 Pro on two runtimes | Boards serve up to 1.5B reliably; Llamafile reaches up to 4× the throughput at 30–40% lower power than Ollama | Runtime choice moves the edge |
| [2312.17238](https://arxiv.org/abs/2312.17238) | MoE offloading | [moe] Parameter offload plus LRU expert cache and next-layer expert prefetch | body: 2.09–3.06 tok/s for Mixtral-8x7B at batch 1, 2.2–3.2× naive offloading, inside 12–16 GB VRAM | The start of the line |
| [2602.09113](https://arxiv.org/abs/2602.09113) | Energy savings from speculation | [measurement] Benchmarks energy, not latency, across model size, strategy and dataset | none | What speculation papers omit |

**Rows without a measured number:** two — Drop-by-Drop and the speculation energy study. AdaptiveSD and
MoE offloading (2312.17238) were the other two and were fetched; their numbers are in the two sections
below. The two that remain are unlikely to add one: Drop-by-Drop is a format paper, and the energy study
is a survey of others' results.

---

## AdaptiveSD (2607.03876), read from the PDF

This paper is the only entry here for speculative decoding on a pure-CPU GGUF stack, and its abstract
names its metrics without giving one value for them. The v1 PDF does report values. These are `body`
numbers, on one laptop, over short runs — read them as one measurement, not as a benchmark.

**Setup (paper's Table 1 and §3.6).** HP EliteBook 850 G4; Intel Core i5-7300U at 2.60 GHz, 2 cores and
4 threads; 24 GB DDR4-2133, dual channel. Target Qwen3.5-2B at UD-Q4_K_XL, draft Qwen3.5-0.8B at
Q4_0, `llama-cpp-python` GGUF backend, 4,096-token context, threads set to half the logical CPUs and
not pinned. Benchmarks run 128 tokens per prompt.

| Metric | Value | Condition |
|---|---|---|
| Mean inter-token latency | 752, 781, 618 ms | Three GGUF runs; the drop is a cache-warming trend across runs |
| P95 inter-token latency | 2,242, 2,089, 1,806 ms | Same runs |
| P99 inter-token latency | 3,366, 2,634, 2,388 ms | Same runs; the cause of the tail is not isolated |
| P95 / mean latency ratio | 2.57×, 3.09×, 2.86× | Above the paper's own 2.5× safety line in every run |
| Wasted draft compute (WCF) | 18.4–21.8% | Draft tokens proposed but rejected; efficiency 78.2–81.7% |
| Draft acceptance rate | 65.0–70.7% | Higher than the paper's simulator, which sits near 52% |
| Speculative speedup | 0.375× → 0.431× | Over the three main runs: below 1, so slower than plain decoding |
| Speculative speedup, eight methods | 0.535×–0.771× | n = 15 runs, every method including its own policies below 1 |
| Controller overhead | 0.057 ms per step, 0.098 ms for the full pipeline | Against ~700 ms mean latency, so about 0.01% |

**What these numbers say.** Three things, and the first is the important one:

1. **On this machine, speculation lost to plain decoding.** Every method tested — the paper's four
   policies and four external baselines — stayed below unity speedup. The authors attribute it to
   per-step verification cost on a 2-core CPU, not to any one policy.
2. **The wasted-draft figure is real and useful.** 18.4–21.8% of drafted tokens were thrown away, and
   the controller kept it under its own 25% line. Compare this with papers that report only acceptance
   length. This is the number to quote for wasted draft compute on CPU.
3. **The latency tail is the risk, and it is unexplained.** Mean 618–781 ms against P95 1.8–2.2 s. The
   paper names bandwidth contention and OS scheduling jitter as candidates and says it cannot separate
   them. A per-token timeout in a real engine would fire on those steps.

**What to distrust.** The 1.303× speedup that appears earlier in the paper (15.63 TPS against a 12.0 TPS
baseline) comes from the paper's *simulator*, not the laptop, so it is not a hardware result and is not
in the tables here. The GGUF runs are three runs of 128 tokens per prompt, on an unpinned 2-core CPU, and
the authors state their logs do not record the CPU model, RAM speed, OS or exact GGML build, so the exact
figures cannot be reproduced even by them.

---

## MoE offloading (2312.17238), read from the PDF

This is the paper that starts the offload line: Mixtral-8x7B with the expert weights out of accelerator
memory. Its abstract names no number and it predates the papers in Table 2, so it is read here from the
v1 PDF. These are `body` numbers.

**Setup (§4.3).** Mixtral-8x7B and Mixtral-8x7B-Instruct, 46.7 B parameters, of which 45.1 B (96.6%)
are experts. Attention layers at 4-bit HQQ, experts at 2-bit or 3-bit. Batch 1, sampling on
OpenAssistant conversations. Four machines: A100-80GB-SXM as a reference, RTX 3080 Mobile 16 GB over
PCIe 4.0, RTX 3060 12 GB over PCIe 3.0, and a free-tier Colab T4 16 GB over PCIe 3.0 — except the 3-bit
runs, which used a Microsoft Azure T4. LRU cache size k = 2 on the 3060, k = 4 on the other GPUs. The
expert buffers are split between host RAM and VRAM, the host part pinned.

All values are tokens per second from the paper's Table 2.

| Configuration | A100-80GB | 3080 Mobile | 3060 | T4 |
|---|---|---|---|---|
| Full method, 2-bit experts | 3.06 | 2.66 | 2.28 | 2.09 |
| No expert pre-loading, 2-bit | 2.92 | 2.23 | 2.05 | 1.57 |
| No LRU cache and no pre-loading, 2-bit | 2.27 | 1.76 | 1.55 | 1.17 |
| Naive offloading (`accelerate`), 2-bit | 1.39 | 1.06 | 0.92 | 0.66 |
| Full method, 3-bit experts | 2.85 | 2.48 | 2.04 | 1.60 |
| Naive offloading (`accelerate`), 3-bit | 1.25 | 0.91 | 1.79 | 0.58 |

| Derived ratio | A100-80GB | 3080 Mobile | 3060 | T4 |
|---|---|---|---|---|
| Full method over naive offloading, 2-bit | 2.20× | 2.51× | 2.48× | 3.16× |
| Full method over naive offloading, 3-bit | 2.28× | 2.71× | 1.14× | 2.76× |
| Full method over no-cache path, 2-bit | 1.35× | 1.51× | 1.47× | 1.79× |
| Pre-loading alone, 2-bit | 1.05× | 1.19× | 1.11× | 1.34× |

**Model size and quality (paper's Table 1).** 4-bit attention with 2-bit experts gives 17.54 GB,
WikiText2 4.61 and MMLU 65.58%. With 3-bit experts it gives 21.37 GB, WikiText2 4.05 and MMLU 68.47%.
The all-4-bit model is 23.99 GB and 69.11% MMLU, so the 2-bit mix costs 3.5 MMLU points.

**What these numbers say.** Two things:

1. **The method, not the GPU, sets the rate.** The 3060 desktop at 2.28 tok/s nearly matches the 3080
   Mobile at 2.66 tok/s, because both wait on host-to-device copies over PCIe. The authors say this
   themselves.
2. **The LRU cache does most of the work, and pre-loading does the rest.** Taking the LRU cache away
   costs 1.35–1.79×; switching pre-loading off on top of the cache costs another 1.05–1.34×, most on
   the T4. The cache and pre-loading recall rates themselves appear only as figures in the paper, with
   no value in the text, so the token rates are the only quotable result.

**What to distrust.** Four things:

- **The 1.79 cell for 3-bit on the 3060 is most likely a typo for 0.79.** It breaks the row: 0.91 on the
  3080 Mobile and 0.58 on the T4, and the 3-bit model is smaller than the 2-bit one, so a slower naive
  baseline is not plausible. That cell gives 1.14× where the same comparison gives 2.3–2.8× elsewhere.
  Do not quote it. The 1.14× row above is printed only to show what the cell implies.
- **The introduction says "2-3 tokens per second"; Table 2 and §4.3 say 2-4.** The top value is 3.06.
  Quote the table, not the introduction.
- **The T4 column mixes two machines.** The 3-bit runs came from an Azure T4, not the free Colab T4.
- **The baseline is naive per-layer offloading.** A strawman, but in 2023 there was no tuned MoE
  offload engine to compare against, so the 2.2–3.2× is a gap to the obvious wrong way, not to the
  state of the art. Later papers cite this one for the mechanism and re-measure the baseline.

---

## Table 2 — Measured wins on real CPU or hybrid CPU–GPU hardware

Only rows where a speed or memory win was measured on real CPU, or on a machine where the CPU is part
of the measured path. Excluded on purpose:

- GPU-only results.
- Simulated or modelled hardware: ExaGEMM (gem5), TriMoE, the replay audit, and the HBF papers.
- The Pi 5 KV audit, which reports no win.
- Papers with no number in the abstract.
- AdaptiveSD, which has numbers but measured no win: its speedup stayed below 1 on a 2-core CPU. The
  figures are in the AdaptiveSD section above instead.
- MoE offloading (2312.17238), whose 2.2–3.2× is against naive per-layer offloading and not a tuned
  engine. Its figures are in its own section above.

Order is largest speed ratio first, then the percent-only and memory-only wins. The order mixes
metrics — a decode ratio and a TTFT percent are not the same claim — so read the win column, not the
rank.

| arXiv | Hardware | Win | Condition |
|---|---|---|---|
| [2609.21172](https://arxiv.org/abs/2609.21172) | Mobile SoCs, three of them | 17.6× prefill throughput; 12.5–34% less RAM-resident KV | Eight models, KV spread across mobile memory tiers |
| [2609.18110](https://arxiv.org/abs/2609.18110) | One RTX 5090, ≤32 GB RAM, NVMe SSD | 2.10–15.58× decode token rate, 1.52–4.19× prefill | Trillion-parameter MoE, SSD as the weight tier |
| [2402.07033](https://arxiv.org/abs/2402.07033) | CPU + GPU, expert FFN on the CPU | 11.57× beam search; 1.26× single batch, 1.30× long prefill | No expert weights cross PCIe |
| [2611.11533](https://arxiv.org/abs/2611.11533) | Consumer GPU + CPU, agent sessions | Median tool-turn wait cut 2.5–6.6×; sessions 1.36–3.83× faster | Prefix-cached sessions, short tool-return prefills |
| [2609.01338](https://arxiv.org/abs/2609.01338) | Android phone | 2.1–5.5× lower TTFT | Multitasking, weights and KV evicted between requests |
| [2609.14643](https://arxiv.org/abs/2609.14643) | Two mobile platforms, up to 80B | 4.83× mean decode; 1.82× over the best speculative MoE baseline | On-demand offloading baseline |
| [2611.20119](https://arxiv.org/abs/2611.20119) | 16 GB consumer GPU, experts on SSD | 4.5× conventional MoE inference; 12.5 tok/s | Qwen3-30B-A3B, cache-presence routing rejected |
| [2512.06443](https://arxiv.org/abs/2512.06443) | 5 edge devices including CPU | Up to 4.2× over LUT baselines | 3 LLMs, inside llama.cpp |
| [2610.28619](https://arxiv.org/abs/2610.28619) | Constrained device | 4.1× | MTP horizon set online from verification feedback |
| [2407.00088](https://arxiv.org/abs/2407.00088) | M2-Ultra CPU, Raspberry Pi 5 | Up to 4× throughput; 70% lower energy than llama.cpp; 11 tok/s on the Pi 5 | BitNet-b1.58-3B |
| [2611.04794](https://arxiv.org/abs/2611.04794) | Two local platforms | 3.46× llama.cpp decode; up to 1.55× the best prefetching baseline | No prefetching at all; requests run ahead instead |
| [2612.15161](https://arxiv.org/abs/2612.15161) | DGX Spark, 128 GB unified memory | 30.0 tok/s versus 8.8 tok/s for llama.cpp on the CPU | 60% of experts resident, MTP drafts, 82 GiB; 17.6 tok/s without drafts |
| [2610.05123](https://arxiv.org/abs/2610.05123) | Multi-socket CPU with AMX | 2.09× end-to-end; 3.37× on the FFN kernels | Routed FFNs kept on the CPU |
| [2610.28500](https://arxiv.org/abs/2610.28500) | Ultra-low-bit backbone | 2.2× / 3.3× | Joint NTP+MTP, block-causal attention |
| [2611.07105](https://arxiv.org/abs/2611.07105) | Multi-socket CPU | 2.63× prefill | TorchInductor path, weights sharded per socket |
| [2609.26828](https://arxiv.org/abs/2609.26828) | CXL-SSD tier | Up to 2.6× lower TTFT (4.03× layerwise) | Against a stock CXL-SSD, within 1.5× of local DRAM |
| [2508.21706](https://arxiv.org/abs/2508.21706) | CPU + GPU expert offload | Up to 2.5× decode throughput | Transfer hidden inside the verify window |
| [2611.14848](https://arxiv.org/abs/2611.14848) | Consumer device, VRAM + RAM + SSD | 2.40× TTFT, 1.61× decode, 1.97× end-to-end | Against the fastest baseline |
| [2610.38809](https://arxiv.org/abs/2610.38809) | CPU | 2.01× | Concurrent long prefills against SDPA, FlexAttention and SGLang |
| [2609.11744](https://arxiv.org/abs/2609.11744) | GPU + CPU + NVMe | 2.0× faster than LMCache at 80k tokens | Disk loading beats recompute; the average H100 request does not |
| [2504.05897](https://arxiv.org/abs/2504.05897) | CPU + GPU hybrid | 1.70× decode, 1.33× prefill | Per-layer placement by measured load |
| [2610.02800](https://arxiv.org/abs/2610.02800) | 7B–8B edge models | 1.48–1.61× end-to-end over FP16 autoregressive | 95.2% average acceptance |
| [2511.14102](https://arxiv.org/abs/2511.14102) | CPU + GPU offload | 1.50× average (up to 1.88×) better TPOT | Single-request inference |
| [2612.13878](https://arxiv.org/abs/2612.13878) | Seven lean CPU + GPU systems | 1.35× geomean over tuned llama.cpp | Per-platform adaptation to memory, CPU, arithmetic and PCIe |
| [2611.08697](https://arxiv.org/abs/2611.08697) | Intel edge CPU | 1.341× eight-agent and 1.154× single-agent latency | P-core 2.5 → 5.5 GHz |
| [2611.27604](https://arxiv.org/abs/2611.27604) | CPU + GPU hybrid | 1.26× average, 1.54× maximum decode | Bitwise identical outputs across placements |
| [2609.16338](https://arxiv.org/abs/2609.16338) | CPU | 1.18× | Ternary packing below 1.585 bits/weight |
| [2602.03921](https://arxiv.org/abs/2602.03921) | VRAM cache at 5% of the experts | 34.7% lower TTFT; >88% hit rate | OLMoE |
| [2612.10247](https://arxiv.org/abs/2612.10247) | Intel B60, 24 GB, Qwen3-30B-A3B | 24.1–25.6 → 16.2–17.0 ms per token; CPU step 277 → 166 µs/layer | Device-graph decode, host bridge removed |
| [2608.27460](https://arxiv.org/abs/2608.27460) | CPU | Up to 82% higher batch-1 decode throughput | Gemma 3 270M; quality preserved under AlpacaEval |

**What this table does not show.** No row here was reproduced by this repo. Two of the ratios are
against llama.cpp on the same machine (Bevy, Myla) and are the most directly comparable; the rest are
against each paper's own baseline, which differs by row. A ratio from one row and a ratio from another
do not add up.

---

## Checks

- Every ID above has an entry in `ML-NEW-TECH.md`; the digest is where the number and its condition
  came from.
- `python3 tools/check_citations.py` prints the IDs with no digest entry or no `data/` snapshot. It
  already reports a pre-existing failure for `ML-NEW-TECH.md` at this commit.
