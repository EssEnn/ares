# Ares roadmap

What comes next, in order. The details of each item are in the GitHub issues named here. This file says only what comes when. Every open issue has its place below.

## Models

Ares runs GGUF models of the newest architectures. Today it supports:
- the dense hybrids Qwen3.5 and Qwen3.8 (27B);
- the mixtures Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4exp`).

In review: Muse Glimmer 1.5 30B (`muse-glimmer`, dense with sliding-window attention, text first: #431, then images and video: #428). Coming: Qwen4-4B and Qwen4-27B (dense) and Qwen4-Flash (a mixture), all `qwen4exp`: the dense ones load and run today, their speed is in step 3, and #411 Mistral 5 Nano (NemoChonk-Nano-95B-A7B).

## 1. The DFlash round (now)

Muse Glimmer ships a DFlash-2 drafter that decodes 1.6 to 1.8 times as fast. This round makes DFlash fast and available everywhere:
- **Muse Glimmer 1.5 30B:** the text model (#431, in review), then its vision tower and video (#428).
- **DFlash on Vulkan** (#448): the drafter's kernels as shaders, for the dense pipeline and the mixtures.
- **Vision everywhere:** #450 the image tower on Vulkan for the 27B and the 35B (refused there today), and Muse Glimmer's tower on both backends (#428).
- **Vulkan fixes from the study of llama.cpp's backend:** #440 cooperative matrices only where the driver computes them right, #441 the driver's fault report when a device is lost; #439 a transfer queue after #438.
- **The 35B on AMD:** #438 no imported host pages for the RAM tier and far pool (a one-row step takes 24 s on an RX 9070 XT today; the 27B, which imports nothing, takes 33 ms).
- **Faster DFlash:** #14 few-row kernels, so a verification step of 8 to 16 rows costs little more than one, and the drafter's own kernels made cheaper, from a profile of a step with DFlash.
- **Draft trees** (#21, in review: #437): one verification for every drafter, as a measured option.
- **DFlash on mixtures:** #247 a drafter that pays with experts in RAM, #22 on a split by layers with its rows made on the device, #57 its fixed paths measured, #205 every drafter at once where VRAM allows.

## 2. Open pull requests: review, fixes and tests before merge (now)

Running beside the DFlash round. Each gets a review, a fix round, GPU tests on real models and, for speed, an A B A B that shows it is worth its code:
- #436 f16 pooled keys by default (the owner's decision);
- #434 synthetic models (#429);
- #427 a layer split's pass handed over group by group (#412);
- #410 a large `--ubatch-size` lending its scratch (#409);
- #430 a returned loan filling the drafter's slots first (#423), to be evaluated;
- #443 LoRA adapters (#45);
- #442 the study of llama.cpp's Vulkan backend;
- #447 the build's architectures in `--help-json` (#446).

## 3. Agent runs: decode at depth and warm prefills

Next, after steps 1 and 2. A first attempt began on 2026-12-16 and stopped before it had results. It starts again from these issues.

**What counts most for speed: agent runs.** A conversation grows turn by turn, so speed work is ranked by decode at long context (64K to 512K), then the short prefill of each new turn on top of the prompt cache. A fixed 50-turn agent session (`tools/agent-replay.py`) is the yardstick beside the depth runs. Cold prefills of very long prompts come last.
- #363 the load's plan not stable from start to start;
- #245 VRAM pages and copies of far blocks shared out among parallel requests: running sequences before idle conversations, each with a share by measured need and a minimum for its newest cells, prompt passes apart (#425);
- #161 an agent turn resumed at its prompt's end;
- #29 unload and stop that do not wait for the drive;
- #354 the MTP block's step and the rest as graphs, and #341 step N+1 queued while step N runs;
- #424 a long prompt's heat evicting the experts the decode after it uses, #425 far-block copies cold for a prompt's newest cells, #415 lent slots refilled all at once;
- #304 the next layer enqueued while the current layer computes;
- #196 mixture prompts on two cards faster than on one: each expert read once per pass rather than once per group, one-chunk agent turns overlapped too, the split weighed by each card's link (after #427);
- #366 on two cards, the split chosen by what a session runs, and #414 the tensor split's exchange over the slower card's link;
- the dense Qwen4 models (they load and run today): #355 far copies for decode and a far stage for prompts once K and V lie in RAM, #365 a tensor split that beats the split by layers;
- #356 the MTP block after a prompt pass agreeing less in the Shared placement.

## 4. SSD streaming

A slow drive should not be the user's problem: Strata's speed with much less RAM. This is measured in bytes read a token.

**The targets:** on a machine with 32 GB of RAM and 12 GB of VRAM, streamed from the SSD with a solid context window: Qwen4-35B-A3B at Q8 (UD-Q8_K_XL, about 40 GB of experts), and Qwen3.8-Flash-Next at Q4 (UD-Q4_K_XL, about 111 GB). Then both at once in one process on two cards, sharing one RAM budget and the SSD. And a dense model beside a mixture (#360): the 27B whole on one card, the 35B's expert slots on what both cards leave, in either load order.
- #248 and #194 each expert read once per prompt, and a RAM tier that holds every expert the RAM allows.
- #211 one placement by marginal value: how much of VRAM, RAM and the SSD each layer gives the expert cache and K and V, measured at load and while running (takes in the near pages, the prompt cache's rank, and #210's tiers).
- #210 K and V streamed from the SSD beyond RAM (the indexer's picks measured for locality first), in the store shared with the prompt cache; and the drive's writes cut to the least, checkpoints in int8 (or a lossless form) where a measurement allows.
- #209 the misses computed on an integrated GPU beside the CPU, by a measurement at load (after #207 and the Vulkan expert shaders).
- #93 read-ahead within the drive's budget.
- #338 the 35B's n-gram rows held in RAM as an elastic user of `--ram`, so neither the first prompt pass nor decode waits for the drive.
- #94 stand-in experts.
- #282 an expert usage profile shipped with the models by name, so the first start is warm.

## 5. Profiling: the whole pipeline and every kernel

After SSD streaming. A dense model's speed comes down to its kernels; a mixture's also to the pipeline around them. #451 profiles every pipeline step of the mixtures, on one card and on two (decode at depth, warm agent turns, long prompts), and every kernel of both pipelines. Each stage gets its bound (the link, VRAM bandwidth, compute, the CPU, the drive, or a wait) and how much of it it reaches, so the findings are the bottlenecks that can be fixed, not the hardware's limits. What it finds is filed and built here, beside the kernel work already known:

- **Measured choices:** #57 (the DFlash drafter's paths in step 1).
- **From the study of Basalt's kernels:** weight tiles read ahead in a ring for prompts and the experts of a decode step, the draft head's top tokens without writing its logits, and the prompt indexer's scores on tensor cores.
- **The CPU's share:** #340 AVX-512 forms of the CPU expert kernels and written downs for Q5_K and Q6_K.
- **Steps in flight:** #339 two sequence groups' decode rounds in flight on a layer split.
- **Experts with gate and up in two types:** #27.
- **Prompts on more GPU classes:** #435 the chunked delta rule and measured prompt occupancy on Turing and Blackwell, #444 NVFP4 and MXFP4 prompts on FP4 and FP8 tensor cores.
- **GPU classes:** #249 the per-matrix scale of NVFP4 files, #26 CUDA on Turing (builds and is checked by forcing its paths on newer cards; a run and tuning on a real Turing card are still to come).

## 6. Vulkan: speed and what is left

The mixture models came to Vulkan with the rebuild: the kernels are behind the GPU interface and a step hands missing experts to the decode kernels (#214). Qwen4-35B-A3B now loads on Vulkan through the server, on one card or several split by layers, with its MTP block, and keeps K and V beyond VRAM in RAM as on CUDA. What is left is speed and the rarer paths (#42):
- **From the study of llama.cpp's Vulkan backend** (in review: #442; #438-#441 are in step 1): the subgroup width chosen per kernel (#256) and the decode path per device and type (#57), both measured on the AMD and Intel testers' cards.
- **The host gate on unified memory**, so integrated GPUs need not split a step at the experts.
- **Prompts of mixtures:** many-row expert kernels on Vulkan (today a prompt runs the decode kernels in pieces of 8 rows), and an int8 tile path for devices without cooperative matrices (#42).
- **Integrated GPUs:** #256 Intel's subgroup width (the decode kernels spill), prompt steps bounded by their measured price on a driver with a timeout (#42), #207 one memory pool and a sampler without FP64.
- **The fused read of the stream mixers** on Vulkan, which is correct but still slower than the separate chain (#42).
- **First starts:** #367 the kernels' pipelines made in parallel.
- **Waiting for a check on an AMD card:** #345 the first start's lines and bound (built).
- **The rest:** several cards and `--vram` on Vulkan; tuning on AMD and Intel, the warm-up's prices on a cold driver cache (#42).

## 7. Server and features

- **Bounds and robustness:** #378 a panic in the PDF reader aborting a release build, #387 a batch across two models that cannot share VRAM, #398 context-management edits, #399 truncation cloning the prompt per search step, #400 echoed request fields, #401 n completions cloning the prompt, #402 encoding and grammar compiling on the async workers, #407 extreme image aspect ratios.
- **Models and loading:** #360 a dense model beside a mixture in one server (the dense one whole on its card, the mixture's slots on what both cards leave); #328 K and V shared between models of the same shape (a base model and its fine-tune, or two quants), opt-in with #43's dial.
- **Prompts:** #172 several prompts in one pass, and a prompt of a better priority taking over a paused pass.
- **Tools and grammars:** #359 the tokens a grammar forces used as drafts, #358 the mask made during the device's step.
- **Decision mode:** #82 forks as rows of one step, images in a decision, and answers that do not depend on the batch.
- **Running Ares under a supervisor or a dashboard, what is left:** #310 a request's own expert figures in its log lines, #312 the load's later phases and live VRAM.

## Tests

Hardware checks run between the steps above, not as a step of their own. #429 synthetic models for every architecture, so tests no longer need Qwen3.5-0.8B (in review: #434).

## When Qwen4 is complete

When Qwen4-Flash and Qwen4-27B are released and run, **Qwen3.8-Flash-Next and Qwen3.8-27B leave the supported models**. Ares keeps nothing for compatibility. Dropping the 27B may retire the `qwen35` architecture altogether. The tests then need a small model of the Qwen4 architecture in place of Qwen3.5-0.8B.

## Later

- #445 an experiment: an output-only vocabulary allow-list.
- #43 an experiment: reusing K and V after an earlier part of a conversation changed.
- #344 RoPE scaling (YaRN) past the model's trained 256K.
- #342 prompt reading that falls 4× in its last quarter near 1M tokens (cold prefills only).
- #314 tagged releases with a Linux CUDA build, once the engine is ready for a release.

- #45 LoRA and adapters per task (llama.cpp's GGUF adapters in review: #443).
- #320 DeepSeek-V4.1-Flash: a very large mixture on small hardware, whose new parts (compressed K and V shared across layers, a sliding window beside sparse selection, hyper-connections, n-gram tables, a second drafter, FP4 experts) are built as pipeline parts for the models that will share them.
