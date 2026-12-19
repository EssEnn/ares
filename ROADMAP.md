# Ares roadmap

What comes next, in order. The details of each item are in the GitHub issues named here. This file says only what comes when. Every open issue has its place below.

## Models

Ares runs GGUF models of the newest architectures. Today it supports:
- the dense hybrids Qwen3.5 and Qwen3.8 (0.8B, 27B);
- the mixtures Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4exp`).

Coming: Qwen4-4B and Qwen4-27B (dense) and Qwen4-Flash (a mixture), all `qwen4exp` (step 2).

## 1. Agent round (next)

**What counts most: agent runs.** A conversation grows turn by turn, so speed work is ranked by two things. First, decode at long context (64K to 512K). Second, the short prefill of each new turn on top of the prompt cache, the time to first token. A fixed 50-turn agent session (`tools/agent-replay.py`) is the yardstick beside the depth runs. Cold prefills of very long prompts are rare and come last.

First the bugs that stop or skew an agent session:
- #361 a step waiting forever on expert slots the RAM tier is giving back (agent sessions on the 35B get stuck);
- #357 the first request after a load, and #260 a checkpoint's parent deeper than itself;
- #362 the 35B's greedy reply differing from load to load, and #363 the plan for far-block copies flipping from start to start.

Then speed:
- #245 idle conversations giving their near pages to the running request;
- #161 an agent turn resumed at its prompt's end;
- #354 the MTP block's step and the rest as graphs;
- #341 step N+1 queued while step N runs;
- #333 decode at depth: the indexer's pooled keys in f16 (built, `--keys f16`, 10 to 13 % faster at 512K; the default is the owner's call), bigger quants losing decode with depth, and MTP acceptance at depth;
- #304 the next layer enqueued while the current layer computes, and #251 the delta rule in prompts in chunks on tensor cores: a turn's prefill (Strata reads a 16K prompt about twice as fast);
- #366 on two cards, the split by layers chosen where it is faster (a next turn on the cache 2.1 times as fast);
- #356 the MTP block after a prompt pass agreeing less in the Shared placement.

Waiting for a check on other hardware: #345 and #346 on an AMD card (built), #343 on a 62 GiB machine (built).

## 2. Ready for the coming Qwen4 models (beside the agent round)

Qwen4-4B and Qwen4-27B are dense, Qwen4-Flash is a mixture like the 35B. Flash needs little beyond its name. The dense ones still need #355: far copies for decode and a far stage for prompts on the dense pipeline, and #365 a tensor split that beats the split by layers.

The drive's writes cut to the least (#210, its second half): checkpoints in int8 (or a lossless form) where a measurement allows, and one at a prompt's end.

Beside it, the server's tools and grammars: #359 the tokens a grammar forces used as drafts, #358 the mask made during the device's step.

## 3. SSD streaming (after the agent round)

A slow drive should not be the user's problem: Strata's speed with much less RAM. This is measured in bytes read a token.

**The targets:** on a machine with 32 GB of RAM and 12 GB of VRAM, streamed from the SSD with a solid context window: Qwen4-35B-A3B at Q8 (UD-Q8_K_XL, about 40 GB of experts), and Qwen3.8-Flash-Next at Q4 (UD-Q4_K_XL, about 111 GB). Then both at once in one process on two cards, sharing one RAM budget and the SSD (with #120's first step). And a dense model beside a mixture (#360): the 27B whole on one card, the 35B's expert slots on what both cards leave, in either load order.
- #248 and #194 each expert read once per prompt, and a RAM tier that holds every expert the RAM allows.
- #211 one placement by marginal value: how much of VRAM, RAM and the SSD each layer gives the expert cache and K and V, measured at load and while running (takes in the near pages, the prompt cache's rank, and #210's tiers).
- #210 K and V streamed from the SSD beyond RAM (the indexer's picks measured for locality first), in the store that step 2 shares with the prompt cache.
- #209 the misses computed on an integrated GPU beside the CPU, by a measurement at load (after #207 and the Vulkan expert shaders).
- #93 read-ahead within the drive's budget.
- #338 the 35B's n-gram rows held in RAM as an elastic user of `--ram`, so neither the first prompt pass nor decode waits for the drive.
- #94 stand-in experts.
- #282 an expert usage profile shipped with the models by name, so the first start is warm.

## 4-5. In parallel, once step 3 has landed

DFlash and the prompt cache on mixtures, and the kernels, run side by side: they touch different parts of the engine.

## 4. DFlash and the prompt cache on mixtures

- **Draft trees, in this order:**
  1. #14 few-row kernels: a step of 8 to 16 rows should cost little more than one. Trees and chains gain only when that holds, on dense and mixture models alike.
  2. #21 draft trees as a shared block: one verification for every drafter (DFlash, MTP, n-gram) and both pipelines, the tree filled from the DFlash lattice with MTP links mixed in, and on mixtures the tree's experts read ahead. In review: #437 (TensorFold-style row-per-node trees in one segment per window: row 0 newest token, best-first nodes with a parent table and DFS traversal step word; attention ancestor ranges, recurrent delta branch state in a device scratch slot (at most 8 live), conv/ngram/indexer ancestor reads, accepted-path commit via explicit source-row path tables for KV, recurrent/conv/ngram/indexer, MTP follow and DFlash ring taps; tree and chain offers of the same pass compete in one path-chance currency, with n-gram dual offers; DFlash lattice tree fill on CPU/device, MTP tree from link candidates and n-gram tree from suffix-automaton transitions; static `TokenTable` read ahead (`--token-table`) beside the online route memory; alternating Qwen3.8-27B runs show DFlash trees cutting German 27 -> 21 steps while chains stay ahead on copy-heavy prompts, MTP parity 121 vs 120 steps over seven prompts, and isolated n-gram parity 133 vs 133 steps; #21 closes with this PR; further tuning remains follow-up).
  3. DFlash on mixtures: #247 a drafter that pays, with the taps of a model with hyper-connections, #22 on a split by layers and its rows made on the device.
  4. #205 every drafter at once where VRAM allows (MTP, DFlash and n-gram together), and each drafter's quantization chosen against its size.
- **The prompt cache:**
    - #29 a stop that does not wait for the drive;
  - #43 reuse K and V after an edit.

## 5. Kernels and dense models

- **Measured choices:** #150, #57.
- **From the study of Basalt's kernels:** weight tiles read ahead in a ring for prompts and the experts of a decode step, the draft head's top tokens without writing its logits, and the prompt indexer's scores on tensor cores.
- **Two cards:** #196 two cards read long prompts of the 35B slower than one.
- **The CPU's share:** #340 AVX-512 forms of the CPU expert kernels and written downs for Q5_K and Q6_K.
- **Steps in flight:** #339 two sequence groups' decode rounds in flight on a layer split.
- **Experts with gate and up in two types:** #27.
- **GPU classes:** #249 the per-matrix scale of NVFP4 files, #26 CUDA on Turing (builds and is checked by forcing its paths on newer cards; a run and tuning on a real Turing card are still to come).

## 6. Vulkan: speed and what is left

The mixture models came to Vulkan with the rebuild: the kernels are behind the GPU interface and a step hands missing experts to the decode kernels (#214). Qwen4-35B-A3B now loads on Vulkan through the server, on one card or several split by layers, with its MTP block, and keeps K and V beyond VRAM in RAM as on CUDA. What is left is speed and the rarer paths (#42):
- **First, a study of llama.cpp's Vulkan backend:** the driver workarounds, the per-vendor and per-architecture paths (AMD RDNA and GCN, Intel Arc and integrated, NVIDIA on Vulkan, Apple via MoltenVK), the memory heaps, GTT and host imports, the submission and synchronisation patterns, the subgroup and cooperative-matrix choices, and the bugs their users filed per driver. Each one is checked against Ares, so that problems they already met on AMD and Intel (such as #345 and #346) are found here first. The findings become issues of this step.
- **The host gate on unified memory**, so integrated GPUs need not split a step at the experts.
- **Prompts of mixtures:** many-row expert kernels on Vulkan (today a prompt runs the decode kernels in pieces of 8 rows), and an int8 tile path for devices without cooperative matrices (#42).
- **Integrated GPUs:** #256 Intel's subgroup width (the decode kernels spill), prompt steps bounded by their measured price on a driver with a timeout (#42), #207 one memory pool and a sampler without FP64.
- **The fused read of the stream mixers** on Vulkan, which is correct but still slower than the separate chain (#42).
- **First starts:** #367 the kernels' pipelines made in parallel.
- **The rest:** several cards, the image tower, DFlash and `--vram` on Vulkan; tuning on AMD and Intel, the warm-up's prices on a cold driver cache (#42); #155.

## 7. Server and features

- **Models and loading:** #328 K and V shared between models of the same shape (a base model and its fine-tune, or two quants), opt-in with #43's dial.
- **Prompts:** #172 several prompts in one pass, and a prompt of a better priority taking over a paused pass.
- **Decision mode:** #82 forks as rows of one step, images in a decision, and answers that do not depend on the batch.
- **Running Ares under a supervisor or a dashboard, what is left:** #310 a request's own expert figures in its log lines, #312 the load's later phases and live VRAM, #86 progress inside a step.
- **Setup:** #53 preset templates.

## Tests

Hardware checks run between the steps above, not as a step of their own. Test fixes: #155, #224, #259, #364.

## When Qwen4 is complete

When Qwen4-Flash and Qwen4-27B are released and run, **Qwen3.8-Flash-Next and Qwen3.8-27B leave the supported models**. Ares keeps nothing for compatibility. Dropping the 27B may retire the `qwen35` architecture altogether. The tests then need a small model of the Qwen4 architecture in place of Qwen3.5-0.8B.

## Later

- #344 RoPE scaling (YaRN) past the model's trained 256K.
- #342 prompt reading that falls 4× in its last quarter near 1M tokens (cold prefills only).
- #314 tagged releases with a Linux CUDA build, once the engine is ready for a release.

- #45 LoRA and adapters per task.
- #46 audio, video and Gemma 4.
- #320 DeepSeek-V4.1-Flash: a very large mixture on small hardware, whose new parts (compressed K and V shared across layers, a sliding window beside sparse selection, hyper-connections, n-gram tables, a second drafter, FP4 experts) are built as pipeline parts for the models that will share them.
