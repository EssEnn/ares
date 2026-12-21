# Ares roadmap

What comes next, in order. The details of each item are in the GitHub issues named here. This file says only what comes when. Every open issue has its place below.

## Models

Ares runs GGUF models of the newest architectures. Today it supports:
- the dense hybrids Qwen3.5 and Qwen3.8 (27B);
- the mixtures Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4exp`);
- Muse Glimmer 1.5 30B (`muse-glimmer`, dense with sliding-window attention), text since #431.

Coming:
- Qwen4-4B, Qwen4-27B (dense) and Qwen4-Flash (a mixture), all `qwen4exp`. The dense ones load and run today.
- After the first release: #411 Mistral 5 Nano (NemoChonk-Nano-95B-A7B), and #320 DeepSeek-V4.1-Flash: a very large mixture on small hardware. Its new parts are built as pipeline parts for the models that will share them: compressed K and V shared across layers, a sliding window beside sparse selection, hyper-connections, n-gram tables, a second drafter, FP4 experts.

## 1. Now: DFlash and vision everywhere

In work:
- **Draft trees** in every model: #458 Muse Glimmer's sliding-window layers. Trees are in both pipelines since #437.
- **DFlash on Vulkan** (#448): the drafter's kernels as shaders, for the dense pipeline and the mixtures.
- **Faster DFlash** (#14): the drafter's own kernels made cheaper, then few-row verification kernels, so a step of 8 to 16 rows costs little more than one.
- **Vision:** Muse Glimmer's tower on both backends (#450), and video (#428). The qwen3vl tower is on Vulkan since #459.
- **Vulkan:** #439 a transfer queue, so uploads overlap compute.

## 2. Before the first release

The first release brings more testers. Before it come every bug fix, the missing features, and the speed work with large gains. The small speed items and polish wait until after it (step 3).

### Bugs
- **Same request, same tokens:**
  - #457 a greedy request plain against streamed since #437;
  - #363 the load's plan and the prompt's expert sums not repeatable from run to run;
  - #82 exact precision not independent of the batch (#82 also holds the decision mode's forks as rows of one step and images in a decision).
- **Prompt cache:**
  - #455 the next turn of a drafted reply replaying rows;
  - #29 unload and stop that wait for the drive.
- **Drafting:** #356 the MTP block after a prompt pass agreeing less in the Shared placement.
- **Server bounds and robustness:**
  - #378 a panic in the PDF reader aborting a release build;
  - #387 a batch across two models that cannot share VRAM;
  - #398 context-management edits;
  - #399 truncation cloning the prompt per search step;
  - #400 echoed request fields;
  - #401 n completions cloning the prompt;
  - #402 encoding and grammar compiling on the async workers.
- **Inputs:**
  - #407 images of extreme aspect ratios;
  - #249 the per-matrix scale of NVFP4 files.
- **Tests:** #364 the cache tests that wait for the SSD writer under load.

### SSD streaming
A slow drive should not be the user's problem: Strata's speed with much less RAM, measured in bytes read a token.

**The targets** are on a machine with 32 GB of RAM and 12 GB of VRAM, streamed from the SSD with a solid context window:
- Qwen4-35B-A3B at Q8 (UD-Q8_K_XL, about 40 GB of experts);
- Qwen3.8-Flash-Next at Q4 (UD-Q4_K_XL, about 111 GB);
- then both at once in one process on two cards, sharing one RAM budget and the SSD.

The work:
- #248 and #194 each expert read once per prompt, also from the drive, a whole layer ahead of the router in large passes, and a RAM tier that holds every expert the RAM allows.
- #210 K and V streamed from the SSD beyond RAM, in the store shared with the prompt cache, and the drive's writes cut to the least.
- #93 read-ahead within the drive's budget.
- #338 the 35B's n-gram rows held in RAM as an elastic user of `--ram`.
- #282 an expert usage profile shipped with the models by name, so the first start is warm.

### Features
- **Models and loading:**
  - #360 a dense model beside a mixture in one server: the dense one whole on its card, the mixture's expert slots on what both cards leave.
  - #27 routed experts with gate and up in two weight types.
  - #344 RoPE scaling (YaRN) past the model's trained 256K.
- **Drafting:** #22 DFlash on a split by layers in both pipelines.
- **Hardware:**
  - #207 integrated GPUs with unified memory: one memory pool and a sampler without FP64.
  - #209 the misses computed on an integrated GPU beside the CPU.
  - #26 Turing as a tested class (it runs on CUDA; a tester's RTX 2080 Ti reaches about 45 % of Strata).
  - Waiting for a check on an AMD card: #345 the first start's lines and bound, #438 driver memory instead of imported host pages (both built; steps posted).

### Speed with large gains
- **Agent runs:**
  - #161 an agent turn asked again resumed at its prompt's end (8 times slower than Strata today);
  - #245 VRAM pages and far-block copies shared out among parallel requests, so an idle conversation does not slow every later one;
  - #456 the copy-heavy prompts' two speed modes.
- **Decode after a long prompt:**
  - #423 and #424 the drafter's slots and the decode's experts restored after a pass (decode at about half its speed in the 300 tokens after a 32K prompt).
- **Mixture prompts:**
  - #304 the next layer's experts streamed while the current one computes, ahead of the router (about half of Strata's rate today);
  - #342 prompts near 1M tokens falling 4x in their last quarter.
- **Two cards:**
  - #366 the split chosen by what a session runs;
  - #339 two sequence groups' decode rounds in flight on a layer split;
  - #365 a dense Qwen4 tensor split that beats the split by layers.
- **DFlash on mixtures:** #247 a drafter that pays with experts in RAM (today it makes decode slower there).
- **LoRA:** #45 prompt speed with an active adapter (25-50 % slower today).
- **Dense Qwen4:** #355 far copies for decode and a far stage for prompts once K and V lie in RAM.
- **Vulkan** (#42), with the AMD and Intel testers:
  - many-row expert kernels for mixture prompts (today a prompt runs the decode kernels in pieces of 8 rows);
  - attention for wide windows (2 to 6.5 times CUDA's time);
  - decode near the bandwidth on AMD;
  - #256 Intel's subgroup width (the decode kernels spill);
  - an int8 tile path for devices without cooperative matrices;
  - several cards and `--vram` on Vulkan.
- **Blackwell:** #444 NVFP4 and MXFP4 prompts on FP4 and FP8 tensor cores.

### The release
#314: tagged releases with a version in `ares --version` and release notes; source only at first.

## 3. After the first release

The smaller speed items and polish, and a profile of the whole pipeline.

- **Profiling** (#451): every pipeline step of the mixtures, on one card and on two, and every kernel of both pipelines. Each stage gets its bound and how much of it it reaches, so the findings are the bottlenecks that can be fixed. What it finds is filed and built here.
- **Mixture pipeline:**
  - #196 two cards reading long prompts faster than one;
  - #414 the tensor split's exchange over the slower card's link;
  - #415 lent slots refilled all at once;
  - #425 far-block copies cold for a prompt's newest cells;
  - #172 several prompts in one pass;
  - #211 one placement by marginal value across VRAM, RAM and the SSD.
- **Steps:**
  - #354 the MTP block's step and the rest as graphs;
  - #341 step N+1 queued while step N runs.
- **Drafting:**
  - #57 paths still fixed instead of measured;
  - #205 every drafter at once where VRAM allows;
  - #359 the tokens a grammar forces used as drafts;
  - #358 the grammar's mask made during the device's step.
- **CPU and GPU classes:**
  - #340 AVX-512 forms of the CPU expert kernels;
  - #435 the chunked delta rule and measured prompt occupancy on Turing and Blackwell.
- **Vulkan:**
  - #367 the kernels' pipelines made in parallel at a first start;
  - the fused read of the stream mixers.
- **Server:**
  - #310 a request's own expert figures in its log lines;
  - #312 the load's later phases and live VRAM;
  - #328 K and V shared between models of the same shape.

## Tests

Hardware checks run between the steps above, not as a step of their own. Before the release, one broad review hunts for bugs across the engine.

## When Qwen4 is complete

When Qwen4-Flash and Qwen4-27B are released and run, **Qwen3.8-Flash-Next and Qwen3.8-27B leave the supported models**. Ares keeps nothing for compatibility. Dropping the 27B may retire the `qwen35` architecture altogether.

## Later

- #445 an experiment: an output-only vocabulary allow-list.
- #43 an experiment: reusing K and V after an earlier part of a conversation changed.
- #94 an experiment: stand-in experts as an opt-in rule.
