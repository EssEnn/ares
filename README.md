<p align="center">
  <img src="docs/images/ares-banner.svg" alt="Ares: the red planet with its moons Phobos and Deimos" width="100%">
</p>

<p align="center">
  Linux · NVIDIA (CUDA 13) · AMD and Intel (Vulkan) · Apache 2.0
</p>

Ares is a local inference server for GGUF models on one to a few consumer GPUs. It is compatible
with the OpenAI and Anthropic APIs, so agents such as Claude Code work with it. It is made for a
small team that shares one machine: the cards and the RAM it already has, not a GPU server.

- **Several users at once:** each with its own context, answers that keep their pace beside a
  long prompt, and every next turn from the prompt cache.
- **Several models on one machine:** mixtures of experts side by side on the same cards, sharing
  one expert cache and one RAM limit.
- **Models far larger than the VRAM:** experts in VRAM, RAM and on the SSD, under one limit you
  set.
- **The prompt cache on the SSD:** conversations resume after an unload or a restart, with a
  daily write limit that sets the drive's wear.

Ares aims at the cost per user: more users and more models on the machine you have.

### Against other local engines

| | Ares | Strata | Basalt | llama.cpp |
| --- | --- | --- | --- | --- |
| Several requests at once | on by default (4), with a floor of speed beside long prompts | opt-in, one by default | opt-in, one by default | on by default (slots) |
| Several models in one server | mixtures share one expert cache and one RAM limit | one model per server | several only on separate cards | a router with a process per model, nothing shared |
| Prompt cache on the SSD | with `--cache`, all models in one directory, a daily write limit | an SSD tier for parked conversations, kept over restarts opt-in | ? | slots saved and restored by hand (`--slot-save-path`) |
| A mixture larger than VRAM and RAM | experts in VRAM, RAM and on the SSD, under one limit | full speed wants RAM for all experts plus about 10 GB; from the SSD "much slower" | experts in VRAM, on a peer card, in RAM and on the SSD | experts on the CPU, through the page cache |
| GPUs | NVIDIA RTX 20 to 50 (CUDA), AMD and Intel (Vulkan) | NVIDIA, AMD, Intel Arc, Apple | NVIDIA Blackwell | nearly all |
| Systems | Linux | Windows, Linux, Mac | Linux, Windows | nearly all |

**Measured** (tokens a second unless named; build, machine and budget of each row in
[Ares compared](docs/user/compared.md)):

| Model and setup | | Ares | Other engine |
| --- | --- | ---: | ---: |
| Flash-Next UD-Q4_K_XL, 40 GiB of RAM, one RTX 4060 Ti, against Strata 0.2.22 | decode, first ask | 13.0-17.3 | 4.6-8.5 |
| | prompt of 32K | 836 | 516-527 |
| | RAM left free | 20.1 GiB | 12.0-12.4 GiB |
| Qwen4-35B-A3B, one RTX 4070 12 GB, 11 GiB of RAM, against llama.cpp `--n-cpu-moe` | prompt | 1,364 | 108.7 |
| | decode | 32-47 | 8.9-22.8 |
| Qwen4-35B-A3B Q4_K_XL, one RTX 4080, against Strata 0.2.31 ([#304](https://github.com/prometheion/ares/issues/304)) | prompt of 16K | 3,203 | 5,381 |
| Qwen4-35B-A3B, one RTX 5060 Ti, against Basalt v0.7.1 ([#248](https://github.com/prometheion/ares/issues/248)) | prompt of 32K | 1,733 | 6,837 |
| | decode with drafts | 89-91 | 177-193 |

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
