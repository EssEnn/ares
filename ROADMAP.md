# Ares roadmap

What comes next, in order. The details of each item are in the GitHub issues named here. This file says only what comes when. Every open issue has its place below.

## Models

Ares runs GGUF models of the newest architectures. Today it supports:
- the dense hybrids Qwen3.5 and Qwen3.8 (0.8B, 27B);
- the mixtures Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4exp`).

Coming: Qwen4-4B and Qwen4-27B (dense) and Qwen4-Flash (a mixture), all `qwen4exp` (step 2).

## Done: two pipelines, and Qwen4's parts for both

The code is rebuilt into a mixture pipeline and a dense pipeline, each for every model of its kind, on CUDA and Vulkan. A model adds only its layer graph and its tensors. Qwen4's parts are building blocks both pipelines use: QSA with its indexer, the n-gram table, the gated residual and MTP. The dense Qwen4 already runs and drafts with its MTP block. Both pipelines share one exchange between cards: direct writes where the cards have peer access, page-locked host memory where they do not. A request whose state a check finds wrong ends alone instead of taking the engine down. The design is in `docs/dev/architecture/pipelines.md`.

Several models at once (#120) are built. The cards get roles measured at load. The expert cache is one pool every loaded mixture draws from, and a second mixture can load beside the first under one RAM limit. Each byte of VRAM and RAM goes where it saves a step the most time (#211): to experts, to near pages of K and V, or to the prompt cache, and the pool is shared between models by the same rule. Vulkan keeps K and V in RAM as CUDA does.

## Done in steps 1 and 2 so far

- **The base of step 1:** K and V of a mixture in RAM, as Qwen Sparse Attention reads a fixed amount a step, so the VRAM goes to the expert tier; RAM in a fixed order (K and V of running sequences, then the expert tier, then the prompt cache), with the default context following the RAM; the stream mixer's read in one launch and a layer's small launches in pairs (from the Basalt study); the 35B with its updated MTP block.
- **The speed round:** VRAM copies of the far K and V blocks the indexer picks and the selection of long rows in chunks, 6 to 30 % faster decode from 5K to 508K on one card (#318, #300); a long prompt's n-gram rows read ahead, 14 % faster at 121K; the conversation used last keeps its K and V above the expert tier (#246); a cancel answered right (#267); and the flaky cache and hub tests (#235, #301). The 35B also loads on cards whose driver caps a buffer at 4 GiB (#322, verified on an RX 9070 XT).
- **Round 2, mixtures:** a mixture's decode layers as CUDA graphs, 0.4-0.6 ms a step (#219); prompts on one card 6-19 % faster at 4K-32K and steadier at 121K (a pass's inbox by the cores, passes of equal rows); the tier of experts giving past its allowance before a request ends with 507 (#258); the 35B's drift shown to be the kernels' rounding and near ties judged on every token (#183, #168); the same expert owners across loads (#167); the prompt cache writing far pages late instead of dropping them, choosing the kept conversation by what it holds, and two write-ahead bugs fixed (#331, #332, #237); MTP links over a window of the newest cells, built and measured, off by default as it gained nothing (#327).
- **Round 2, dense Qwen4:** K and V in RAM for the dense pipeline, so a dense Qwen4 takes its context from `--ram` (#347), and images on a dense Qwen4 (#321).
- **Round 2, the drive's writes (#352):** far pages written late, when RAM must give them up; segments allocated at once and without copy-on-write on btrfs; the bytes written counted in the log and `/metrics`, an optional daily budget, and the drive's wear in the self-check.
- **Round 2, tools and grammars (#353):** MTP drafts in a tool call's thinking, about 22 % faster (#142); a `maxLength` string without the cost of its mask (#141); drifted JSON calls read back (#33); a count of calls that could not be read (#313).
- **The server, beside it:** the n-gram table from a file of its own or by type, so one table serves every quant (#185), a per-request context bound and the context left in every reply (#286, #287), `--check-preset` and `--help-json` (#308, #309), `/metrics` answered during a long step (#311), statistics no longer counted as use for `idle-unload` (#306), a checkpoint without room ending its request with 507 (#305), `qwen35` reading `attention.recurrent_layers` (#307), and tool calls written as one JSON object between tags, as Hermes and Qwen2.5 write them (#33).

## 1. Speed and correctness of the mixtures (now)

Every fix here lands in the rebuilt pipelines and serves every mixture (and, where it is a Qwen4 part, the dense Qwen4 too). Still open from the study of Basalt's kernels: the delta rule in prompts on tensor cores (#251), DFlash2's taps (#247), weight tiles read ahead in a ring for prompts and the experts of a decode step, and the draft head's top tokens without writing its logits.

**What counts most: agent runs.** A conversation grows turn by turn, so speed work is ranked by two things. First, decode at long context (64K to 512K). Second, the short prefill of each new turn on top of the prompt cache, the time to first token. A fixed 50-turn agent session (`tools/agent-replay.py`) is the yardstick beside the depth runs. Cold prefills of very long prompts are rare and come last.

Running now (round 3): #343, #345 and #346 below, #333's f16 keys with their divergence measured, and the rest of step 2's rebuild. Next, after round 3 and before step 3, an **agent round**: #245 idle conversations giving their near pages to the running request, #161 an agent turn resumed at its prompt's end (moved up from step 4), #354 the MTP block's step and the rest as graphs, #341 step N+1 queued while step N runs (moved up from step 5), decode at depth on bigger quants and MTP acceptance at depth (#333's comments), and #357 the first request after a load.

Qwen4-35B-A3B shares its architecture with Flash-Next, and both run through one code path. They are meant for ordinary machines: one card first, then two, and a machine with 16 GB of RAM and about 4 GB of VRAM.

- **Drafting on mixtures, MTP that never costs:**
  - #21 the drafted rows' experts read ahead (the trees themselves come in step 4);
  - #205 every drafter at once where VRAM allows (on a dense Qwen4 with K and V in RAM: MTP, DFlash and n-gram together), and each drafter's quantization chosen against its size (Q4_K_M, Q3, Q2);
  - #356 the MTP block after a prompt pass agreeing less in the Shared placement;
  - #247 a drafter that costs more than it gains is not used (a window priced by its rows' misses).
- **Memory and the prompt cache with K and V in RAM:**
  - #194 prompts on a card that cannot lend VRAM;
  - #245 the near pages of K and V for the running request, not idle conversations;
  - #248 a RAM tier that holds every expert the RAM allows, so prompts stop reading the drive.
- **Correctness first:** #357 the first request after a load meeting an unread pass; #260 a checkpoint's parent deeper than itself; #343 the process holding more than `--ram`; #345 a first start silent for minutes after "loaded" (warm-up and price measurement); #346 page-locked memory on Vulkan bounded by the host-visible heap.
- **The decode step's host overhead:** #354 graphs beyond the decode layers (the MTP block's step, prompt passes, the tensor split, a whole step with misses read by the device from page-locked RAM, after Strata).
- **Long context (128K to 512K and beyond), where decode and prompts fall off faster than Strata's:** #333 the indexer's scores over every key (pooled keys in f16 if the divergence measured against f32 is within the known format noise, else a coarse index first) and the far blocks the copies miss (decode still falls 24 % from 5K to 508K), the prompt indexer's scores on tensor cores, and #344 RoPE scaling (YaRN) past the model's trained 256K. Last, as it concerns cold prefills only: #342 prompt reading that falls 4× in its last quarter near 1M tokens.
- **Speed, prompts and decode alike:** #304 the next layer enqueued while the current layer computes (streaming its experts alone gained nothing), #251 the delta rule in prompts in chunks on tensor cores, #196 two cards slower than one on long prompts.
- **Every unit busy (#209), after the decode step's host overhead is cut:** the discrete GPU does the heavy work, an integrated GPU the misses, and the CPU what only it can do: pipelining the next step's host work, SSD I/O, predicting and reading ahead experts, grammar masks, the prompt cache in the background. Each role is chosen by a measurement at load.
- **Choice and prompts:**
  - #282 an expert usage profile shipped with the models by name, so the first start is warm;
  - #172 several prompts in one pass, and a prompt of a better priority taking over a paused pass.

## 2. Ready for the coming Qwen4 models, and the rest of the rebuild (after step 1)

Qwen4-4B and Qwen4-27B are dense, Qwen4-Flash is a mixture like the 35B. Flash needs little beyond its name. The dense ones still need #355: far copies for decode and a far stage for prompts on the dense pipeline.

Then the drive's writes cut to the least (#210, its second half), since the prompt cache already writes to the SSD today and writes wear it:
- **Fewer bytes:** checkpoints in int8 (or a lossless form) where a measurement allows, and one at a prompt's end (#161).

Then the rest of the rebuild (running in round 3):
- **A drafter on a card of its own** (a second card or an integrated GPU, CUDA and Vulkan in one process), and DFlash for several sequences at once.
- **Every split for every model:** tensor and layer split for mixtures and dense models, with and without peer access, over any number of cards, and the split chosen by a measurement at load.
- **The load's last cleanup:** one load path for both pipelines.

Beside it, the server's tools and grammars: #359 the tokens a grammar forces used as drafts, #358 the mask made during the device's step.

## 3. SSD streaming (after step 2)

A slow drive should not be the user's problem: Strata's speed with much less RAM. This is measured in bytes read a token.

**The targets:** on a machine with 32 GB of RAM and 12 GB of VRAM, streamed from the SSD with a solid context window: Qwen4-35B-A3B at Q8 (UD-Q8_K_XL, about 40 GB of experts), and Qwen3.8-Flash-Next at Q4 (UD-Q4_K_XL, about 111 GB). Then both at once in one process on two cards, sharing one RAM budget and the SSD (with #120's first step). And a dense model beside a mixture (#360): the 27B whole on one card, the 35B's expert slots on what both cards leave, in either load order.
- #248 and #194 each expert read once per prompt, and a RAM tier that holds every expert the RAM allows.
- #211 one placement by marginal value: how much of VRAM, RAM and the SSD each layer gives the expert cache and K and V, measured at load and while running (takes in the near pages, the prompt cache's rank, and #210's tiers).
- #210 K and V streamed from the SSD beyond RAM (the indexer's picks measured for locality first), in the store that step 2 shares with the prompt cache.
- #209 the misses computed on an integrated GPU beside the CPU, by a measurement at load (after #207 and the Vulkan expert shaders).
- #93 read-ahead within the drive's budget.
- #338 the 35B's n-gram rows held in RAM as an elastic user of `--ram`, so neither the first prompt pass nor decode waits for the drive.
- #94 stand-in experts.

## 4-5. In parallel, once step 3 has landed

DFlash and the prompt cache on mixtures, and the kernels, run side by side: they touch different parts of the engine.

## 4. DFlash and the prompt cache on mixtures

- **Draft trees, in this order:**
  1. #14 few-row kernels: a step of 8 to 16 rows should cost little more than one. Trees and chains gain only when that holds, on dense and mixture models alike.
  2. #21 draft trees as a shared block: one verification for every drafter (DFlash, MTP, n-gram) and both pipelines, the tree filled from the DFlash lattice with MTP links mixed in, and on mixtures the tree's experts read ahead.
  3. DFlash on mixtures: #247 a drafter that pays, with the taps of a model with hyper-connections, #22 on a split by layers and its rows made on the device.
- **The prompt cache:**
  - #161 resume a prompt at its end: an agent turn asked again (in the agent round, before step 3);
  - #29 a stop that does not wait for the drive;
  - #43 reuse K and V after an edit.

## 5. Kernels and dense models

- **Measured choices:** #150, #57.
- **The CPU's share:** #340 AVX-512 forms of the CPU expert kernels and written downs for Q5_K and Q6_K.
- **Steps in flight:** #341 step N+1 queued while step N runs (in the agent round, before step 3); #339 two sequence groups' decode rounds in flight on a layer split.
- **Experts with gate and up in two types:** #27.
- **GPU classes:** #249 the per-matrix scale of NVFP4 files, #26 CUDA on Turing (builds and is checked by forcing its paths on newer cards; a run and tuning on a real Turing card are still to come).

## 6. Vulkan: speed and what is left

The mixture models came to Vulkan with the rebuild: the kernels are behind the GPU interface and a step hands missing experts to the decode kernels (#214). Qwen4-35B-A3B now loads on Vulkan through the server, on one card or several split by layers, with its MTP block, and keeps K and V beyond VRAM in RAM as on CUDA. What is left is speed and the rarer paths (#42):
- **First, a study of llama.cpp's Vulkan backend:** the driver workarounds, the per-vendor and per-architecture paths (AMD RDNA and GCN, Intel Arc and integrated, NVIDIA on Vulkan, Apple via MoltenVK), the memory heaps, GTT and host imports, the submission and synchronisation patterns, the subgroup and cooperative-matrix choices, and the bugs their users filed per driver. Each one is checked against Ares, so that problems they already met on AMD and Intel (such as #345 and #346) are found here first. The findings become issues of this step.
- **The host gate on unified memory**, so integrated GPUs need not split a step at the experts.
- **Prompts of mixtures:** many-row expert kernels on Vulkan (today a prompt runs the decode kernels in pieces of 8 rows), and an int8 tile path for devices without cooperative matrices (#42).
- **Integrated GPUs:** #256 Intel's subgroup width (the decode kernels spill), prompt steps bounded by their measured price on a driver with a timeout (#42), #207 one memory pool and a sampler without FP64.
- **The fused read of the stream mixers** on Vulkan, which is correct but still slower than the separate chain (#42).
- **The rest:** several cards, the image tower, DFlash and `--vram` on Vulkan; tuning on AMD and Intel, the warm-up's prices on a cold driver cache (#42); #155.

## 7. Server and features

- **Models and loading:** #328 K and V shared between models of the same shape (a base model and its fine-tune, or two quants), opt-in with #43's dial.
- **Decision mode:** #82 forks as rows of one step, images in a decision, and answers that do not depend on the batch.
- **Running Ares under a supervisor or a dashboard, what is left:** #310 a request's own expert figures in its log lines, #312 the load's later phases and live VRAM, #86 progress inside a step.
- **Setup:** #53 preset templates.

## Tests

Hardware checks run between the steps above, not as a step of their own. Test fixes: #155, #224, #259.

## When Qwen4 is complete

When Qwen4-Flash and Qwen4-27B are released and run, **Qwen3.8-Flash-Next and Qwen3.8-27B leave the supported models**. Ares keeps nothing for compatibility. Dropping the 27B may retire the `qwen35` architecture altogether. The tests then need a small model of the Qwen4 architecture in place of Qwen3.5-0.8B.

## Later

- #314 tagged releases with a Linux CUDA build, once the engine is ready for a release.

- #45 LoRA and adapters per task.
- #46 audio, video and Gemma 4.
- #320 DeepSeek-V4.1-Flash: a very large mixture on small hardware, whose new parts (compressed K and V shared across layers, a sliding window beside sparse selection, hyper-connections, n-gram tables, a second drafter, FP4 experts) are built as pipeline parts for the models that will share them.
