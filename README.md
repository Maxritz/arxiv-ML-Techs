# arXiv ML Techs

A working corpus of arXiv papers on making large language models cheaper to **run** — memory,
bandwidth, quantization, MoE routing, KV cache, offloading, serving — plus the digests and
engineering documents built on top of it.

Nothing here is a survey. The papers were collected against a concrete goal (a local, single-user
LLM engine on consumer hardware), so the filtering is opinionated: work that moves bytes, bits,
latency or energy is in; work that only moves benchmark accuracy is mostly out.

## Three layers

| Layer | Where | What it is |
|---|---|---|
| **Corpus** | [`data/`](data/) + [`tools/fetch_latest_arxiv.py`](tools/fetch_latest_arxiv.py) | Raw ranked arXiv snapshots, one JSON per fetch window, produced by the fetch tool |
| **Digests** | [`ML-NEW-TECH.md`](ML-NEW-TECH.md), [`PRISM_2026_PAPER_MAP.md`](PRISM_2026_PAPER_MAP.md), [`classified/`](classified/) | Papers read, grouped by mechanism, with author-reported numbers kept next to their conditions |
| **Engineering docs** | eight root `.md` files, see below | What to build, in what order, and what the literature does and does not support |

## Start here, by interest

| If you care about… | Read |
|---|---|
| Running a big model on a small machine (VRAM, disk streaming, CPU, offload) | [`ML-NEW-TECH.md`](ML-NEW-TECH.md) §13–18, then §14, §32 |
| A dense model bigger than the machine, without quantizing it | Part 14 §67–73 (streaming, overlap, activation-aware loading, depth, tensor networks) |
| KV cache: compression, quantization, eviction, cross-model reuse | §1, §19–20, §29, §38 |
| Mixture-of-Experts: routing, paging, offloaded decode | §5, §25, §31–32, §39, then Part 15 §74–80 — the full offload lineage from 2023 to Dec 2026 |
| MoE streaming: expert caches, SSD and unified-memory tiers, prefetching that was measured to fail | Part 15 §74–§76, §80 |
| DeepSeek V4 (not V4.1): architecture and the serving papers that target it | Part 15 §81 |
| Qwen-family models under streaming, offload and low VRAM | Part 15 §82 |
| Newer surveys, position papers and engine-level systems | Part 15 §83–§85 |
| Quantization and low-bit kernels | §6, §22, §35, §41, §53 |
| Speculative decoding / multi-token prediction | §23, §33, §43, §58 |
| Serving, scheduling, prefill–decode disaggregation | §7, §24, §34, §42 |
| Sparse and efficient attention | §21, §42 |
| On-policy distillation, RL post-training, distillation | §3, §26, §36, §45 |
| Agents, context and memory management | §11, §27, §37, §46 |
| Cost and energy modelling (measure before you optimize) | §44 |
| GPUs that are not NVIDIA (Vulkan, Metal, WebGPU, iGPU) | Part 4, §47 |
| Microcontrollers and the extreme edge (ESP32, Cortex-M, RP2040) | Part 12 §48–53, [`classified/C_portable_exec.md`](classified/C_portable_exec.md) |
| CPU and hybrid CPU–GPU inference, with and without a measured win | [`CPU_INFERENCE_TABLES.md`](CPU_INFERENCE_TABLES.md) |
| Building the engine itself | [`ENGINE_MASTER_SPEC.md`](ENGINE_MASTER_SPEC.md) → [`IMPLEMENTATION_RECOMMENDATION.md`](IMPLEMENTATION_RECOMMENDATION.md) |
| What a component of a named engine should cite | [`LLM_ENGINE_COMPONENTS.md`](LLM_ENGINE_COMPONENTS.md), [`PRISM_2026_PAPER_MAP.md`](PRISM_2026_PAPER_MAP.md) |
| The paper behind a claim one of the eight docs makes | Part 13 §54–66 — the citation base for those docs |
| Every paper in the batch, sorted by mechanism whether or not it is about LLMs | [`classified/`](classified/) |

## The digest — `ML-NEW-TECH.md`

One file, fifteen parts. Parts 1–8 are dated batches read as news; Parts 9–15 are method-level,
organized by mechanism rather than by date. Section numbers run 1–86 across the whole file.

| Part | Sections | Window | What it answers |
|---|---|---|---|
| 1 | §1–12 | cs.LG, Aug 3–7 2026 (992 papers) | The broad first pass: KV, reasoning, OPD/RL, RAG, MoE, quantization, serving, safety, data |
| 2 | §13–18 | same batch, re-read against one goal | Constrained-hardware inference: VRAM, disk streaming, CPU, distributed, many weak cards |
| 3 | A–G | same batch, *any* domain | The mechanism menu — ideas lifted from non-LLM papers and re-targeted |
| 4 | tables | Aug 2026 | Vulkan / Metal / WebGPU cross-platform execution |
| 5 | tables | Aug 2026 | CPU inference, hybrid offloading, disk-streamed MoE |
| 6 | tables | Aug 2026 | GGUF execution, speculative decoding, safety under quantization |
| 7 | tables | Aug 2026 | KV offloading, prefetching, SLO-aware scheduling |
| 8 | tables | Aug 8–10 2026 | Systems papers already merged upstream into SGLang / vLLM |
| 9 | §19–28 | Oct 6–14 2026 (122 kept of 3,591) | The breakout clusters: cross-model KV reuse, sparse attention, speculation |
| 10 | §29–37 | Oct 15–27 2026 | The same clusters at method detail |
| 11 | §38–47 | 2024–2026 sweep (3,042 at score ≥ 60) | The full record, so a 2026 claim can be checked against 2024 and 2025 |
| 12 | §48–53 | MCU and extreme edge | Why microcontrollers are a scope boundary, not a target |
| 13 | §54–66 | the eight docs' citation base (211 papers) | What each paper the docs cite actually claims, grouped by mechanism |
| 14 | §67–73 | targeted, resolved 2026-12-09 | Running a dense model that does not fit, without low-bit quantization — four levers, and where each has been measured to lose |
| 15 | §74–86 | targeted, resolved 2026-12-10 | Four themes mined by subject rather than by date: MoE streaming and expert offload (115 rows, 107 papers), DeepSeek V4 only, Qwen-family streaming, and the newer surveys, positions and systems |

Each part opens with its scope note (source, window, how many papers survived filtering, what
changed) and closes with takeaways. Part 11 and Part 12 each state their snapshot files by name;
Part 13 is not a batch at all — it exists to back the docs' citations, so its intro states the
resolution date and method instead of a snapshot window. Part 14 is the other exception: a
mechanism part assembled against a question (what is left when low-bit formats are excluded) rather
than against a fetch window. Part 15 is the third: four themes searched separately on arXiv and then
regrouped by mechanism, spanning 2023–Dec 2026 on purpose, with DeepSeek V4.1 excluded by scope and
every number taken from the abstract rather than the body. Its §86 states the count per theme and the
papers it cross-references instead of repeating.

## The mechanism taxonomy — `classified/`

Every paper in the Aug 2026 cs.LG batch assigned to one **primary mechanism**, by keyword match
against the Part 3 menu. This is how to browse the batch when you want a technique, not a topic.

| Code | Mechanism | Papers |
|---|---|---|
| A | Weight storage as a recipe — seeds, latents, multi-precision, factorization | 30 |
| B | Compute that skips work — early exit, dynamic width, sparsity, hashing, quantization | 172 |
| C | Portable execution across hardware — kernels, codegen, compilers, accelerators, edge | 135 |
| D | Growing / elastic / modular models — routing, MoE, PEFT, adapters, continual | 144 |
| E | Split / distributed mechanisms — federated, split learning, offload, scheduling, comms | 212 |
| F | Low-end parallelism — many weak cards, heterogeneous clusters | 27 |
| G | Memory and bandwidth — KV cache, compression, recurrent state, retrieval | 239 |
| — | No mechanism match (pure domain papers) | 33 |

959 of 992 classified; 148 are marked ✅ because they are already detailed in Parts 1–3. Every row
keeps its matched keywords, so you can see *why* a paper landed in its bucket — and disagree.

[`classified/5cat/`](classified/5cat/) is a **separate** pass over 280 recent papers from cs.NE,
cs.DC, cs.LO, cs.AR and cs.IR using the same taxonomy, with a `Source` column. It is not a subset of
`classified/`; the two directories describe different batches.

## The engineering docs

Eight documents describing one engine (a local, Windows-first, Vulkan, single-user, MoE engine with
expert disk paging as the v0.1 requirement). Each part of the plan has one owner — the table below says which
document owns what, so read the owner rather than a copy of it.

| Document | Role |
|---|---|
| [`ENGINE_MASTER_SPEC.md`](ENGINE_MASTER_SPEC.md) | **Canonical.** Full blueprint, §§1–20, decisions D1–D11. If two docs disagree on what the engine is, this one wins |
| [`IMPLEMENTATION_RECOMMENDATION.md`](IMPLEMENTATION_RECOMMENDATION.md) | What to build vs reuse, in what order, with gates |
| [`EXPERT_CACHE_V0_1.md`](EXPERT_CACHE_V0_1.md) | Normative interface and data layout for the expert cache |
| [`FRESH_LLM_ENGINE_ANALYSIS.md`](FRESH_LLM_ENGINE_ANALYSIS.md) | The corrected v0.1 plan and its principles |
| [`FRESH_LLM_ENGINE_GAPS.md`](FRESH_LLM_ENGINE_GAPS.md) | Prioritized gap register (P0/P1) for v0.1 |
| [`LLM_ENGINE_COMPONENTS.md`](LLM_ENGINE_COMPONENTS.md) | Paper-per-component reference map with a table of contents |
| [`LLM_ENGINE_MISSING_COMPONENTS_ANALYSIS.md`](LLM_ENGINE_MISSING_COMPONENTS_ANALYSIS.md) | Aug-2026 gap register; keeps only its §12–§13 deltas |
| [`MASTER_LLM_ENGINE_BUILD.md`](MASTER_LLM_ENGINE_BUILD.md) | Component build map (§C), sequencing with dependencies (§D) and the reading index |

### Which document owns what

Each part of the plan has one owner. The other documents defer to it.

| Part of the plan | Owner |
|---|---|
| Gap analysis §1–§8, taxonomy §2, hardware tiers §3, the 98% definition §4, Strata lessons §14, paper index §11/§13, era decisions D1–D11 (§19.4, §20.3) | `ENGINE_MASTER_SPEC.md` |
| Substrate choice §1, implement-vs-reuse ranking §2, code availability §3, phases and gates §4, 2024–2026 re-ranking §8, MCU gate F0 §9 | `IMPLEMENTATION_RECOMMENDATION.md` |
| Component build map §C, sequencing with dependencies §D, "best to implement" §E, reading index | `MASTER_LLM_ENGINE_BUILD.md` |
| Aug-2026 gap register and its two later deltas (§12–§13) | `LLM_ENGINE_MISSING_COMPONENTS_ANALYSIS.md` |
| Expert-cache interface and the `L`/`P` layout | `EXPERT_CACHE_V0_1.md` |

Conflicts resolve in that order. If the spec and the roadmap differ on **what the engine is**, the spec wins. If
they differ on **what to build next**, the roadmap wins. Inside the spec, §15/§16/§17/§14 win over the Aug-2026
§8/§9/§10/§5, and D1–D11 win over both.

Duplicates folded on 2026-12-09: `MASTER_LLM_ENGINE_BUILD.md` opened with a stale copy of
`ENGINE_MASTER_SPEC.md` §1–§1.3, and `LLM_ENGINE_MISSING_COMPONENTS_ANALYSIS.md` carried a near-verbatim
copy of `ENGINE_MASTER_SPEC.md` §§1–§11. Both copies predated the `L`/`P` split in
`ENGINE_MASTER_SPEC.md` §1.2, so they disagreed with it. Both are deleted; the missing-components file
keeps §12–§13, which are written against its own gap register.

[`PRISM_2026_PAPER_MAP.md`](PRISM_2026_PAPER_MAP.md) is a different engine (PRISM) and a different
question: for each of its components A–R, which 2026 paper is the best starting reference, with a
🟢 2026 / 🟠 2025 / ⚪ ≤2024 marker per pick.

## The corpus — `data/` and `tools/`

Six snapshots. Filenames carry the fetch window and the UTC run stamp, so two runs cannot overwrite
each other.

| File | Entries | Window |
|---|---|---|
| `arxiv_cslg_2026-08-09.json` | 992 | cs.LG, Aug 3–7 2026 |
| `arxiv_latest_20240101_20241231_20261113T121736Z.json` | 837 | 2024-01-01 → 2024-12-30 |
| `arxiv_latest_20250101_20251231_20261113T122134Z.json` | 1,116 | 2025-01-03 → 2025-12-30 |
| `arxiv_latest_20260101_20261231_20261113T122630Z.json` | 1,089 | 2026-01-01 → 2026-11-12 |
| `arxiv_latest_20261015.json` | 122 | Oct 6–14 2026 (filtered from 3,591) |
| `arxiv_latest_20261027.json` | 146 | Oct 15–27 2026 |

Entries overlap across windows, so the counts do not sum to a unique-paper total. Each annual
window is paged newest-first and capped at 5,000 entries per category, so the busiest categories
cover the tail of a year rather than every day of it.

[`tools/fetch_latest_arxiv.py`](tools/fetch_latest_arxiv.py) rebuilds a snapshot:

```bash
DATE_FROM=202610060000 DATE_TO=202610150000 python3 tools/fetch_latest_arxiv.py
```

It queries cs.CL / cs.LG / cs.DC / cs.AI / cs.AR / cs.SE, drops any ID already cited in a `.md` file
in this repo, scores the rest on LLM keywords, and writes a ranked snapshot. It aborts without
writing anything if a page cannot be fetched — a rate-limited run used to look like a short, valid
result.

## Conventions

- **Numbers are author-reported.** Every figure came from a preprint abstract, usually v1, on that
  paper's own hardware and workload. They are leads, not facts, and are not comparable across
  papers. Entries say *reported*, and keep the conditions that came with the number.
- **Citations must resolve.** A paper cited in a document should have an entry in
  `ML-NEW-TECH.md`, and its ID should appear in a `data/` snapshot.
  [`tools/check_citations.py`](tools/check_citations.py) checks both halves and prints the IDs that
  fail. Missing from a snapshot is usually by design, and the list splits three ways:
  - **Outside every window.** No snapshot starts before 2024. On 2026-12-09 that was 3 of the
    engine docs' 169 gaps: 2302.01318, 2309.06180, 2312.07104. Nothing can be done but read them
    from the digest.
  - **Dropped at fetch.** The fetch tool removes IDs already cited in a `.md` file, so a paper named
    in a document before the snapshot ran is absent by construction. That accounted for the other
    166: all were first cited between 2026-10-09 and 2026-10-27, before the annual snapshots ran on
    2026-11-13. The annual windows also page at 5,000 entries per category, so a few may have fallen
    outside the crawl rather than been dropped; either way the absence belongs to the fetch.
  - **Real.** Inside a window and first cited after the snapshot ran. That is the only case worth
    acting on: rebuild that window, or merge the ID back the way Part 11's window notes record.
- **Run the checks after a doc edit.** `python3 tools/check_citations.py` after you add or move a
  citation, to list IDs with no digest entry or no snapshot. `python3 tools/check_engine_docs.py`
  after you edit an engine doc, to catch routing that reads residency, a cache policy that names
  neither `L` nor `P`, and a `§` reference with no file. Both need only Python 3 and run from the
  repo root.
- **Negative and qualified results are kept.** A paper that finds no gain, or that contradicts an
  earlier entry, stays in with the correction attached.
- **Scope boundaries are stated, not blurred.** Part 12 is the worked example: only one paper in the
  corpus names the ESP32 at all, and it benchmarks generated firmware, so nothing there is an ESP32
  inference measurement. Numbers from adjacent device classes are labelled as adjacent.

## Known caveats

- `graphify-out/` is generated tooling output (a community/graph report), built from an older commit.
  It is not part of the reading path and is not maintained.
- The three blueprint-lineage documents described above still overlap; `ENGINE_MASTER_SPEC.md` is
  the one to read and the one to update.
- Part 11's 2024–2026 coverage is per-category capped, as noted in its scope note. Treat it as a
  deep sample of the era, not an exhaustive index.

## Adding a paper

1. Read the abstract and pull the reported numbers **with their conditions**.
2. Put it in the digest part that matches the mechanism, not the part that matches the date.
3. If it is cited from an engineering document, the digest entry is what makes the citation
   checkable — add it before the doc cites it.
