# Ares roadmap

What comes next, in order. The details of each item are in the GitHub issues named here. This file says only what comes when. Every open issue has its place below.

## Models

Ares runs GGUF models of the newest architectures. Today it supports:
- the dense hybrids Qwen3.5 and Qwen3.8 (0.8B, 27B);
- the mixtures Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4exp`).

Coming: Qwen4-4B and Qwen4-27B (dense) and Qwen4-Flash (a mixture), all `qwen4exp` (step 2).

## Done: two pipelines, and Qwen4's parts for both

The code is rebuilt into a mixture pipeline and a dense pipeline, each for every model of its kind, on CUDA and Vulkan. A model adds only its layer graph and its tensors. Qwen4's parts are building blocks both pipelines use: QSA with its indexer, the n-gram table, the gated residual and MTP. The dense Qwen4 already runs and drafts with its MTP block. Both pipelines share one exchange between cards: direct writes where the cards have peer access, page-locked host memory where they do not. A request whose state a check finds wrong ends alone instead of taking the engine down. The design is in `docs/dev/architecture/pipelines.md`.

The ground for several models at once (#120) is laid. The cards get roles measured at load. The expert cache is one pool every loaded mixture draws from, and a second mixture can load beside the first under one RAM limit. Each byte of VRAM and RAM goes where it saves a step the most time (#211): to experts, to near pages of K and V, or to the prompt cache, and the pool is shared between models by the same rule. Vulkan keeps K and V in RAM as CUDA does.

## 1. Speed and correctness of the mixtures (now)

Every fix here lands in the rebuilt pipelines and serves every mixture (and, where it is a Qwen4 part, the dense Qwen4 too). It takes in what is general in the study of Basalt's kernels: the stream mixers' read and write in one launch (#193), the chain of a layer's small launches (#265), the delta rule in prompts on tensor cores (#251), DFlash2's taps (#230), weight tiles read ahead in a ring for prompts and the experts of a decode step, and the draft head's top tokens without writing its logits. The 35B is measured again with the updated MTP block.

Qwen4-35B-A3B shares its architecture with Flash-Next, and both run through one code path. They are meant for ordinary machines: one card first, then two, and a machine with 16 GB of RAM and about 4 GB of VRAM.

- **K and V in RAM.** Qwen Sparse Attention reads a fixed amount a step, so K and V live in RAM and the VRAM goes to the expert tier.
- **RAM in a fixed order.** K and V of running sequences come first, then the expert tier, then the prompt cache. The default context follows the RAM. A `--context` the RAM cannot hold, or one that leaves too little for the expert tier or the prompt cache, loads with a warning.
- **Drafting on mixtures, MTP that never costs:**
  - #21 the drafted rows' experts read ahead (the trees themselves come in step 3);
  - #205 every drafter at once where VRAM allows (on a dense Qwen4 with K and V in RAM: MTP, DFlash and n-gram together), and each drafter's quantization chosen against its size (Q4_K_M, Q3, Q2);
  - #192 the MTP block's experts in the tiers, and what the block still costs;
  - #258 a long prompt beside the MTP block ends with 507 on one card;
  - #247 a drafter that costs more than it gains is not used (a window priced by its rows' misses).
  - #231 the drafter's first-load measurement that fails on 16 GB cards.
- **The miss path and correctness:**
  - #183 the 35B's drift from the reference;
  - #168 near ties in wide steps;
  - #167 the same expert owners across loads;
  - #166 float experts beyond f16 in a wide step.
- **Memory and the prompt cache with K and V in RAM:**
  - #195 short turns after a long history;
  - #198 a second turn that replays the history;
  - #194 prompts on a card that cannot lend VRAM;
  - #245 the near pages of K and V for the running request, not idle conversations;
  - #246 a long conversation's next turn that loses its tail, and says nothing;
  - #248 a RAM tier that holds every expert the RAM allows, so prompts stop reading the drive.
- **Vulkan on AMD:** #322 an expert slot pool larger than a device's largest buffer (4 GiB on AMD's driver) stops the 35B from loading; pools are cut by layers.
- **Correctness first:** #267 a cancel answered too late yet the read was cancelled; #237 the far pages of a history need room at the prompt cache's floor; #260 a checkpoint's parent deeper than itself.
- **The decode step's host overhead:** #219 graphs made at load, with misses read by the device from page-locked RAM (after Strata).
- **Speed, prompts and decode alike:** #318 a VRAM cache of the far K and V blocks the indexer picks (the largest part of the decode gap at long context), #304 a prompt streams the next layer's experts while the current layer computes (the largest part of the prompt gap to other engines), #300 the indexer's selection of long rows in fewer passes, #193 the stream mixers' bandwidth, #265 the dense part's small launches, #251 the delta rule in prompts in chunks on tensor cores, #196 two cards slower than one on long prompts.
- **Every unit busy (#209), after the decode step's host overhead is cut:** the discrete GPU does the heavy work, an integrated GPU the misses (#208), and the CPU what only it can do: pipelining the next step's host work, SSD I/O, predicting and reading ahead experts, grammar masks, the prompt cache in the background. Each role is chosen by a measurement at load.
- **Choice and prompts:**
  - #282 an expert usage profile shipped with the models by name, so the first start is warm;
  - #28 expert pruning's table of similar experts;
  - #172 several prompts in one pass;
  - #173 a prompt of higher priority beside a paused pass;
  - #185 the n-gram table from a file of its own, so one table serves every quant of a model.

**Beside it, the server** (other files, so it runs at the same time). Merged: a per-request context bound and the context left in every reply (#286, #287), `--check-preset` and `--help-json` (#308, #309), `/metrics` answered during a long step (#311), statistics no longer counted as use for `idle-unload` (#306), a checkpoint without room ending its request with 507 (#305), `qwen35` reading `attention.recurrent_layers` (#307).
- **Tools and grammars:** tool calls written as one JSON object between tags, as Hermes and Qwen2.5 write them (#33).

## 2. Ready for the coming Qwen4 models, and the rest of the rebuild (after step 1)

Qwen4-4B and Qwen4-27B are dense, Qwen4-Flash is a mixture like the 35B. Flash needs little beyond its name; the dense ones need two parts first:
- **K and V in RAM for the dense pipeline,** so a dense Qwen4 takes its context from `--ram` and more of a card is left for its weights.
- **Images on a dense Qwen4:** #321.
- **For Qwen4-27B:** #254 an indexer of 16 heads of 256, if the released model keeps transformers' default.

Then the drive's writes cut to the least (#210, its second half), since the prompt cache already writes to the SSD today and writes wear it:
- **One store, one write:** a page of K and V that leaves RAM for the drive is the prompt cache's page, and a prefix already stored is not written again.
- **Write late, and only what is worth keeping:** when RAM must give a page up, never for a short-lived sequence.
- **Fewer bytes:** a smaller format on the drive where the measurement allows, checkpoints in int8 (#19) and one at a prompt's end (#161).
- **No amplification by the file system,** and the bytes written counted in the log and `/metrics`, with an optional daily budget.

Then the rest of the rebuild:
- **A drafter on a card of its own** (a second card or an integrated GPU, CUDA and Vulkan in one process), and DFlash for several sequences at once.
- **Every split for every model:** tensor and layer split for mixtures and dense models, with and without peer access, over any number of cards, and the split chosen by a measurement at load.
- **The load's last cleanup:** one load path for both pipelines.

Beside it, the server's tools and grammars (other files, so they run at the same time): #33's rest (the tokens a grammar forces used as drafts, the mask made during the device's step, drifted calls of the JSON form recovered), #141 a string argument with a `maxLength` without the cost of its mask, #142.

## 3-5. In parallel, once steps 1 and 2 have landed

The dense Qwen4 (step 2), DFlash and the prompt cache on mixtures, and SSD streaming run side by side: they touch different parts of the mixture pipeline.

## 3. DFlash and the prompt cache on mixtures

- **Draft trees, in this order:**
  1. #14 few-row kernels: a step of 8 to 16 rows should cost little more than one. Trees and chains gain only when that holds, on dense and mixture models alike.
  2. #21 draft trees as a shared block: one verification for every drafter (DFlash, MTP, n-gram) and both pipelines, the tree filled from the DFlash lattice with MTP links mixed in, and on mixtures the tree's experts read ahead.
  3. DFlash on mixtures: #230 the taps of a model with hyper-connections, #22 on a split by layers, #74 its rows on the device.
- **The prompt cache:**
  - #161 resume a prompt at its end: an agent turn asked again;
  - #29 a stop that does not wait for the drive;
  - #43 reuse K and V after an edit.

## 4. SSD streaming

A slow drive should not be the user's problem: Strata's speed with much less RAM. This is measured in bytes read a token.

**The target:** Qwen4-35B-A3B at Q8 (UD-Q8_K_XL, about 40 GB of experts) on a machine with 32 GB of RAM and 12 GB of VRAM, streamed from the SSD, with a solid context window.
- #248 and #194 each expert read once per prompt, and a RAM tier that holds every expert the RAM allows.
- #211 one placement by marginal value: how much of VRAM, RAM and the SSD each layer gives the expert cache and K and V, measured at load and while running (takes in the near pages, the prompt cache's rank, and #210's tiers).
- #210 K and V streamed from the SSD beyond RAM (the indexer's picks measured for locality first), in the store that step 2 shares with the prompt cache.
- #208 the misses computed on an integrated GPU beside the CPU, by a measurement at load (after #207 and the Vulkan expert shaders).
- #93 read-ahead within the drive's budget.
- #94 stand-in experts.

## 5. Kernels and dense models

- **Measured choices:** #150, #57.
- **Experts with gate and up in two types:** #27.
- **GPU classes:** #249 the per-matrix scale of NVFP4 files, #26 CUDA on Turing (builds and is checked by forcing its paths on newer cards; a run and tuning on a real Turing card are still to come).

## 6. Vulkan: speed and what is left

The mixture models came to Vulkan with the rebuild: the kernels are behind the GPU interface and a step hands missing experts to the decode kernels (#214). Qwen4-35B-A3B now loads on Vulkan through the server, on one card or several split by layers, with its MTP block, and keeps K and V beyond VRAM in RAM as on CUDA. What is left is speed and the rarer paths (#42):
- **The host gate on unified memory**, so integrated GPUs need not split a step at the experts.
- **Prompts of mixtures:** many-row expert kernels on Vulkan (today a prompt runs the decode kernels in pieces of 8 rows), and an int8 tile path for devices without cooperative matrices (#216's rest).
- **Integrated GPUs:** #256 Intel's subgroup width (the decode kernels spill), #255 prompt steps bounded by their measured price on a driver with a timeout, #207 one memory pool and a sampler without FP64.
- **The fused read of the stream mixers** on Vulkan, which is correct but still slower than the separate chain (#42).
- **The rest:** several cards, the image tower, DFlash and `--vram` on Vulkan; tuning on AMD and Intel; #143, #155.

## 7. Server and features

- **Models and loading:** #120 several models at once, with no reload between them (its frame is built); for mixtures, the dense parts on the fastest card and one expert cache across all loaded models, whose share follows which model is in use (#210's K and V on the SSD is what makes it possible on a small machine).
- **Decision mode:** #82, #83 images in a decision.
- **Running Ares under a supervisor or a dashboard, what is left:** #310 a request's own expert figures in its log lines, #312 the load's later phases and live VRAM, #313 a count of tool calls that could not be read, #86 progress inside a step.
- **Setup:** #53 preset templates.

## Tests

Hardware checks run between the steps above, not as a step of their own. Test fixes: #301, #155, #168, #224, #225, #235, #259.

## When Qwen4 is complete

When Qwen4-Flash and Qwen4-27B are released and run, **Qwen3.8-Flash-Next and Qwen3.8-27B leave the supported models**. Ares keeps nothing for compatibility. Dropping the 27B may retire the `qwen35` architecture altogether. The tests then need a small model of the Qwen4 architecture in place of Qwen3.5-0.8B.

## Later

- #314 tagged releases with a Linux CUDA build, once the engine is ready for a release.

- #45 LoRA and adapters per task.
- #46 audio, video and Gemma 4.
- #85 batch-invariant answers.
- #320 DeepSeek-V4.1-Flash: a very large mixture on small hardware, whose new parts (compressed K and V shared across layers, a sliding window beside sparse selection, hyper-connections, n-gram tables, a second drafter, FP4 experts) are built as pipeline parts for the models that will share them.
