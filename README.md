<p align="center">
  <img src="docs/images/ares-banner.svg" alt="Ares: the red planet with its moons Phobos and Deimos" width="100%">
</p>

<p align="center">
  Linux · NVIDIA (CUDA 13) · AMD and Intel (Vulkan) · Apache 2.0
</p>

Ares is a local inference server for GGUF models on one to a few consumer GPUs. It is compatible
with the OpenAI and Anthropic APIs, so agents such as Claude Code work with it. It is made for a
small team that shares one machine: the cards and the RAM it already has, not a GPU server.

- **Several users at once.** Agents and users run side by side, each with its own context
  (`--parallel`, 4 by default). A long prompt is read in pieces beside running answers, which
  keep a floor of speed (`--generation-floor`), and every conversation's next turn starts from
  the prompt cache.
- **Several models on one machine.** Two mixtures of experts, for example Qwen4-35B-A3B for quick
  requests and Flash-Next for hard ones, load side by side on the same cards and answer without
  a reload between their requests. They share one expert cache and one RAM limit, which leans
  towards the model in use. A run with two real mixtures is still to be measured
  ([#120](https://github.com/prometheion/ares/issues/120)).
- **A model far larger than the VRAM, in little RAM.** A mixture keeps its experts in VRAM, RAM
  and on the SSD under one limit you set. Flash-Next (87 GiB) decodes 8 to 9 tokens a second on
  one RTX 4080 with 16 GB of free RAM.
- **The prompt cache on the SSD, under a daily write limit.** With `--cache <DIR>` the computed
  state of every conversation (K and V, checkpoints of each turn) goes to the SSD when it leaves
  RAM, so a conversation resumes after an unload and a restart instead of reading its prompt
  again. An SSD costs a fraction of RAM per gigabyte. `--cache-write-budget` caps what is
  written in a day, so you choose the drive's wear: a 1 TB drive rated for 600 TB written lasts
  over 16 years at 100 GB a day. K and V of running conversations beyond RAM follow
  ([#210](https://github.com/prometheion/ares/issues/210)).

Ares is not the fastest engine for one request at a time: Basalt and Strata are faster today on
several setups. Ares aims at the cost per user: more users and more models on the machine you
have.

### Against other local engines

| | Ares | Strata | Basalt | llama.cpp |
| --- | --- | --- | --- | --- |
| Several requests at once | on by default (4), with a floor of speed beside long prompts | opt-in, one by default | opt-in, one by default | on by default (slots) |
| Several models in one server | mixtures share one expert cache and one RAM limit | one model per server | several only on separate cards | a router with a process per model, nothing shared |
| Prompt cache on the SSD | on with `--cache`, all models in one directory, a daily write limit | an SSD tier for parked conversations, kept over restarts opt-in | ? | slots saved and restored by hand (`--slot-save-path`) |
| A mixture larger than VRAM and RAM | experts in VRAM, RAM and on the SSD, under one limit | full speed wants RAM for all experts plus about 10 GB; from the SSD "much slower" | experts in VRAM, on a peer card, in RAM and on the SSD | experts on the CPU, through the page cache |
| GPUs | NVIDIA RTX 20 to 50 (CUDA), AMD and Intel (Vulkan) | NVIDIA, AMD, Intel Arc, Apple | NVIDIA Blackwell | nearly all |
| Systems | Linux | Windows, Linux, Mac | Linux, Windows | nearly all |

Measured, each with its build, machine and budget in [Ares compared](docs/user/compared.md):
- **Ahead:** against Strata with Flash-Next in 40 GiB of RAM on one RTX 4060 Ti, decode 1.5 to
  3.4 times and prompts 1.6 to 2.3 times, with about 8 GiB more RAM left free. Against
  llama.cpp with the 35B on a 12 GB card in 11 GiB of RAM, prompts 12 times and decode 1.8 to
  4.4 times.
- **Behind:** Strata reads the 35B's prompts 1.5 to 2 times as fast on an RTX 4080
  ([#304](https://github.com/prometheion/ares/issues/304)) and answers an agent turn asked again
  sooner ([#161](https://github.com/prometheion/ares/issues/161)). Basalt decodes the 35B 1.6 to
  2.1 times as fast on an RTX 5060 Ti and reads its prompts 3 to 11 times as fast
  ([#248](https://github.com/prometheion/ares/issues/248)).

vLLM and SGLang are a different kind of engine: they are built for GPU servers and hold the model
in VRAM by default, with offload to RAM as an option and no SSD tier for experts.

> **Ares is experimental.** There is no release yet, and options, the API and the files it keeps
> change without notice.

## Get started

### With Easy-Ares

Ares is the engine. [Easy-Ares](https://github.com/EssEnn/Easy-Ares), a project of its own, is the
easy way to run it: you pick a model and its settings in a web dashboard or a desktop app, and it
starts Ares, checks that it came up and serves the models on one address.

### The server alone

**You need**

| | |
|---|---|
| Linux | with your GPU's driver: NVIDIA's, or a Vulkan 1.2 driver such as Mesa's for AMD and Intel |
| [Rust](https://rustup.rs) | `rustup`; the repository picks the version |
| CUDA toolkit 13 | for NVIDIA RTX 30, 40 and 50 cards; RTX 20 and GTX 16 with `ARES_CUDA_ARCHS=75,86,89,120`; leave it out for any other GPU |
| `glslc` 2024 or newer | for the Vulkan shaders, from the Vulkan SDK or LunarG's `shaderc` |

**Linux only, by design.** Ares keeps most of the RAM it is given pinned for the GPU (the experts'
RAM tier, K and V beyond VRAM, staging). Windows limits pinned memory to about half of the RAM,
and NVIDIA documents pinned memory as limited under WSL 2
([CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#known-limitations-for-linux-cuda-applications)).
So Ares supports neither: run it on Linux itself.

**Build, set up and run**

```sh
git clone https://github.com/prometheion/ares.git && cd ares \
  && cargo build --release \
  && target/release/ares setup \
  && target/release/ares --models-preset ares.ini
```

`ares setup` looks at the machine, asks for a model and a quant, fetches them and writes
`ares.ini`. The server then answers on `127.0.0.1:8000`, over the OpenAI and Anthropic APIs.

<details>
<summary>No NVIDIA card, or an old <code>glslc</code></summary>

- **AMD, Intel or another GPU:** do not install a CUDA toolkit, not even a distribution's
  `nvidia-cuda-toolkit`. Without `nvcc` the build makes no CUDA kernels, and Ares runs every
  GPU through Vulkan.
- **Ubuntu 24.04** ships a `glslc` that is too old for the shaders. Take LunarG's:

  ```sh
  sudo curl -sS -o /etc/apt/trusted.gpg.d/lunarg.asc https://packages.lunarg.com/lunarg-signing-key-pub.asc
  sudo curl -sS -o /etc/apt/sources.list.d/lunarg-vulkan-noble.list https://packages.lunarg.com/vulkan/lunarg-vulkan-noble.list
  sudo apt update && sudo apt remove glslc && sudo apt install shaderc
  ```

</details>

The [quickstart](docs/user/quickstart.md) has the rest: the build's settings, a first request,
models by name and Claude Code.

## Documentation

- [How Ares works](docs/user/how-it-works.md), in plain words.
- [Models](docs/user/models.md), [hardware](docs/user/hardware.md),
  [options](docs/user/options.md), [the API](docs/user/api.md) and
  [every feature](docs/user/features.md).
- [Measurements](docs/user/results.md), each with its build and machine.
- [Changing Ares](docs/dev/README.md): the architecture, and the rules in [AGENTS.md](AGENTS.md).
- [What comes next](https://github.com/prometheion/ares/blob/docs/roadmap/ROADMAP.md).

## Licence

Apache License 2.0 ([LICENSE](LICENSE)). Ares builds on the engines before it; code it ports keeps
its own licence ([THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES)), and [the thanks](docs/thanks.md)
name what each gave.
