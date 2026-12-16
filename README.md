<p align="center">
  <a href="https://tokspur.com/#gh-light-mode-only"><img src="https://tokspur.com/assets/brand/tokspur-wordmark-960.png" width="320" alt="tokspur"></a>
  <a href="https://tokspur.com/#gh-dark-mode-only"><img src="https://tokspur.com/assets/brand/tokspur-wordmark-reversed-960.png" width="320" alt="tokspur"></a>
</p>

# Fast, private Qwen inference for your Mac

Point Claude Code, Codex CLI, Claude Desktop, OpenCode or Cursor straight at your Mac. Turn confidential agreements into annotated Word `.docx` contracts with anchored margin comments, tracked-change redlines and exact clause and policy citations. Run multi-agent coding and million-token context windows locally on Apple silicon, with zero data leaving your machine and zero cost per token.

On 14th December 2026, tokspur took first place among all 18 [Qwen4-35B-A3B entries on Anubis](https://devpadapp.com/leaderboard.html#q=qwen4-35b-a3b), generating **194.26 tokens/s** on the submitted run and **195.42 tokens/s** on average across five 3,837-token completions on a 128 GB M5 Max.

[Get started](https://tokspur.com/get-started/) | [Connect a client](#connect-a-client) | [Review a contract](#review-a-contract) | [Benchmarks](#how-fast-is-it) | [Enterprise and custom engineering](https://tokspur.com/consulting/)

## Choose a model

tokspur runs natively across M1 to M5 Macs with 32 GB or more of unified memory on macOS 26 or later. M1 to M4 Macs run dedicated Metal 3.2 kernels, and M5 Macs run Metal 4 NAX kernels on macOS 27 or later.

| Unified memory | Recommended default | Download | Model licence |
| --- | --- | --- | --- |
| 32 GB to under 128 GB | [Qwen4-35B-A3B](#run-qwen4) | 32.90 GB plus 790 MB for DFlash2 | Apache 2.0 |
| 128 GB or more | [Qwen3.8 Flash-Next](#run-flash-next) | 118.2 GB including the built-in drafter | Qwen Community License 1.0 |

Run `tokspur doctor` to inspect your Mac's selected model, memory budget and licence metadata. [Hardware and memory guide](https://tokspur.com/docs/requirements/)

## Install in seconds

```sh
curl -fsSL https://tokspur.com/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
tokspur --version
tokspur doctor
```

Every release archive is signed and notarised by San Digital, and `tokspur doctor` verifies the binary and Metal library digests automatically. To opt out of anonymous version checks during updates, set `export TOKSPUR_ANALYTICS=0` or run `tokspur update --count-off`. [Privacy](https://tokspur.com/privacy/)

## Run Qwen4

```sh
tokspur --model qwen4 pull --dflash2
tokspur --model qwen4 serve --speed-preset
```

tokspur maps the three Q4_K weight shards directly into unified memory while DFlash2 proposes up to 7 tokens per step for single-pass GPU verification. The speed preset streams the first output token immediately, enables shared prompt caching, reuses short temperature-zero prompts across retries and follow-up edits, and guards against repetitive loops.

For full 248,320-token draft coverage across every script, start with `tokspur --model qwen4 serve --drafter dflash2 --shared-prefix-cache`.

<details>
<summary>Japanese drafter and multilingual workloads</summary>

For Japanese legal, financial and technical documents, pull the dedicated Japanese DFlash2 checkpoint alongside the default drafter.

```sh
tokspur --model qwen4 pull --dflash2-variant japanese
tokspur --model qwen4 serve --speed-preset --dflash2-variant japanese --dflash2-vocab-gather cjk80k
```

tokspur remembers the active drafter variant automatically. Pass `--dflash2-variant default` to switch back, or add `--dflash2-vocab-gather cjk80k` to the default drafter for Chinese, Japanese and Korean workloads.

</details>

<details>
<summary>Million-token contexts, multi-agent serving and SSD checkpoints</summary>

Qwen4 scales from 65,536 tokens on 32 GB and 36 GB Macs up to 131,072 tokens on 48 GB Macs, 262,144 tokens on 64 GB Macs, 524,288 tokens on 96 GB Macs and 1,048,576 tokens on 128 GB Macs with DFlash2.

When several coding or review agents work against the same codebase or document, pass `--agents 4` or `--agents 8` with DFlash2 and `--shared-prefix-cache` to share one resident GPU KV prefix across all agents. Add `--agent-batch on` or `--agent-batch lookup` to batch up to eight concurrent greedy agent turns that share a 4,096-token prefix.

To keep long conversation prefixes warm across server restarts, allocate a private SSD checkpoint budget. On a 128 GB M5 Max, a saved 72,035-token prefix restores from SSD in **1.81 seconds**.

```sh
tokspur --model qwen4 serve --speed-preset --checkpoint-cap-gib 6
```

Keep checkpoint directories in private local storage, as saved snapshots store prompt state for fast restoration.

</details>

[Qwen4 weights](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | [DFlash2 for tokspur and llama.cpp](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2)

## Run Flash-Next

On a 128 GB Mac, two commands pull the full 177B MoE model (all 512 routed experts) and launch the server. There's no extra `adopt`, `configure` or `pack build` step.

```sh
tokspur pull
tokspur serve --speed-preset
```

<details>
<summary>DFlash2, multi-agent serving and 1M context on Flash-Next</summary>

Add the 1.21 GB DFlash2 drafter for fastest HTTP coding throughput, multi-agent prefix sharing and extended context windows up to 1,048,576 tokens.

```sh
tokspur --model flash-next pull --dflash2
tokspur --model flash-next serve --speed-preset --drafter dflash2 --shared-prefix-cache
```

Flash-Next with DFlash2 supports 262,144 tokens natively under its 96 GiB budget, 524,288 tokens with `--native-memory-gib 104`, and 1,048,576 tokens on 128 GB Metal 4 Macs with compact lossless BF16 KV storage (`--context-length 1048576 --native-memory-gib 116`), including `--agents 8 --agent-batch lookup`.

</details>

[Flash-Next weights](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF) | [Flash-Next drafter](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-DFlash2)

## Connect a client

tokspur speaks OpenAI Chat Completions, OpenAI Responses, Anthropic Messages and local `stdio` Model Context Protocol (`tokspur mcp`) natively in a Rust binary, with no translation proxy in between. Run `tokspur key` to print your local API key and set the model name to `tokspur`.

| Client | Base URL or command | Native protocol |
| --- | --- | --- |
| Cursor, Cline, OpenCode, Aider and OpenAI clients | `http://127.0.0.1:18081/v1` | `/v1/chat/completions` |
| Codex CLI | `http://127.0.0.1:18081/v1` | `/v1/responses` |
| Claude Code | `http://127.0.0.1:18081` | `/v1/messages` |
| Claude Desktop, Claude Code and MCP hosts | `tokspur mcp` | Local `stdio` MCP tools |

[Client setup guides](https://tokspur.com/docs/integrations/) | [API reference](https://tokspur.com/docs/api/)

## Review a contract

Turn confidential DOCX, PDF, Markdown or text agreements into annotated Word `.docx` redlines and source-cited risk reports without sending client documents to a third-party cloud.

```sh
tokspur review --document agreement.docx --session "$PWD/review-out" \
  --evidence-ledger --verify-claims --thinking-schedule adaptive \
  --export-docx "$PWD/agreement-reviewed.docx" --docx-track-changes
```

tokspur extracts numbered clauses with SHA-256 file provenance, attaches defined terms and cross-referenced clauses automatically, verifies each finding against verbatim contract spans (`C01.S1`), runs a local claim-verification pass, and writes ranked top-priority redlines directly into `notes.md`, `notes.json` and your annotated Word `.docx` file with anchored margin comments and tracked changes.

Compare agreements directly against your organisation's playbooks, cut intermediate reasoning tokens by **34%** with `--thinking-schedule adaptive`, and resume cleanly when the next draft arrives. Only clauses affected by revised text or updated policies are re-evaluated.

```sh
tokspur review --document agreement.docx --corpus ./references --rubric policy.json \
  --session "$PWD/policy-review" --evidence-ledger --verify-claims --thinking-schedule adaptive \
  --export-docx "$PWD/policy-reviewed.docx" --docx-track-changes
tokspur review --resume "$PWD/policy-review" --document revised.docx --corpus ./references \
  --export-docx "$PWD/revised-reviewed.docx" --docx-track-changes
```

[Contract review guide](https://tokspur.com/docs/review/) | [Custom playbooks and private deployments](https://tokspur.com/consulting/)

## How fast is it?

All figures below were measured on a 128 GB Apple M5 Max (40-core GPU) with tokspur.

| Workload | Measured performance | What ran |
| --- | ---: | --- |
| Qwen4 on Anubis 3.9 (#2066, 14th December 2026) | **195.42 tokens/s** mean (**194.26** run 5) | Fastest of all 18 public `Qwen4-35B-A3B` entries across five 3,837-token completions with Q4_K weights and DFlash2. |
| Qwen4 cached 256-token HTTP reply | **0.71 seconds** (**383.5 tokens/s**) | 2,059 cached prompt tokens with 98K DFlash2. First payload arrived in **37.8 ms** (fresh prompt in **2.10 s**, or **1.02 s** with Pack v3). |
| Qwen4 repeated code edit over HTTP | **38.5 ms** complete (**26.8 ms** first text) | Verified Python code edit with prompt retry reuse at temperature zero (`26/26` checks passed). |
| Qwen4 native generation (6 scored prompts) | **405 tokens/s** (**9.1×** direct) | Exact greedy parity (`484/484` tokens across all 11 reference traces) against 43.4 tokens/s non-speculative decode. |
| Flash-Next 177B cached HTTP and graded Rust | **254.7 tokens/s** cached (**234.4** full HTTP) | Four complete Rust HTTP tasks compiled and passed sandbox execution (`232.4–234.4 tokens/s` end-to-end). |
| Flash-Next 177B at 1,048,576 tokens (8 agents) | **59.6 tokens/s** (`16/16` correct) | Eight concurrent clients sharing a 1,046,528-token prefix with Pack v3, 4× YaRN, compact BF16 KV and prompt lookup. |

On a physical 64 GB M1 Max running Metal 3.2, Qwen4 matched all `3,872/3,872` reference tokens across eight configurations and completed cached 256-token HTTP replies in 6.53 seconds.

[Full benchmarks and methodology](https://tokspur.com/results/) | [Benchmark your own Mac](COMMUNITY.md)

## Manage tokspur

Check live servers with `tokspur status`, stop them cleanly with `tokspur stop`, and upgrade to the latest signed release with `tokspur update`. [Releases](https://tokspur.com/releases/)

## Need a custom deployment?

San Digital builds custom DFlash2 drafters for domain vocabularies, integrates private contract-review rubrics, and delivers pre-configured Apple silicon inference appliances for legal, defence, financial and engineering teams. [Talk to San Digital](https://tokspur.com/consulting/)

## Build from source

Install Xcode with the Metal toolchain, Git, Python 3.12 and Rust 1.99.1.

```sh
git clone https://github.com/san-digital/tokspur.git
cd tokspur
python3.12 scripts/bootstrap.py --python python3.12
. .venv/bin/activate
tokspur doctor
```

## Licences

The runtime is licensed under [Apache 2.0](LICENSE). Model weights carry their own [model licences](MODEL_LICENCES.md) (Apache 2.0 for Qwen4-35B-A3B and Qwen Community License 1.0 for Qwen3.8 Flash-Next). See [NOTICE](NOTICE) for third-party attributions and [Security](https://github.com/san-digital/tokspur/security) for vulnerability reporting.
