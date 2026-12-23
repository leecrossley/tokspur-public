<p align="center">
  <a href="https://tokspur.com/#gh-light-mode-only"><img src="https://tokspur.com/assets/brand/tokspur-wordmark-960.png" width="320" alt="tokspur"></a>
  <a href="https://tokspur.com/#gh-dark-mode-only"><img src="https://tokspur.com/assets/brand/tokspur-wordmark-reversed-960.png" width="320" alt="tokspur"></a>
</p>

# Run Qwen on your Mac

Use Qwen in Claude Code, Codex CLI or your editor. Ask about your codebase. Check a contract against your policies and open the edits in Word. The model runs on your Mac with no charge per token.

**Qwen4 runs on Macs with 32 GB.** On a 128 GB M5 Max it reached **194.26 tokens/s** in [Anubis](#coding-on-a-128-gb-m5-max), the fastest of 21 Qwen4-35B-A3B entries on 19th December 2026.

**The full 177B Flash-Next model fits on a 128 GB Mac.** In our [million-token test](#flash-next-with-a-million-tokens) on a 128 GB M5 Max, the v0.13.0 candidate answered 208 questions in **24m 24s**, down from **55m 10s** in v0.12.0. It got **14 more answers right**.

[Install tokspur](#install-in-seconds) | [Choose a model](#choose-a-model) | [Connect a client](#connect-a-client) | [Review a contract](#review-a-contract) | [Benchmarks](#how-fast-is-it)

## Choose a model

You need macOS 26 or later and at least 32 GB of unified memory. M1 to M4 Macs use Metal 3.2. M5 Macs can use Metal 4 NAX on macOS 27 or later.

| Unified memory | Recommended default | Download | Model licence |
| --- | --- | --- | --- |
| 32 GB to under 128 GB | [Qwen4-35B-A3B](#run-qwen4) | 32.90 GB plus 790 MB for DFlash2 | Apache 2.0 |
| 128 GB or more | [Qwen3.8 Flash-Next](#run-flash-next) | 118.2 GB including the built-in drafter | Qwen Community License 1.0 |

On a new installation, tokspur picks the model that fits your Mac. If you’ve already set up a model, it keeps using it. Run `tokspur doctor` to check. [Memory and disk space](https://tokspur.com/docs/requirements/)

## Install in seconds

```sh
curl -fsSL https://tokspur.com/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
tokspur --version
tokspur doctor
```

Already installed? Run `tokspur update` and restart your server. Use `tokspur verify-build` to check the [signed release](https://github.com/san-digital/tokspur/releases/latest).

Once you’ve downloaded the model, you can run it offline. Your editor or agent may use its own online services. [Privacy and update settings](https://tokspur.com/privacy/)

## Run Qwen4

```sh
tokspur --model qwen4 pull --dflash2
tokspur --model qwen4 serve --speed-preset
```

Leave the server running and [connect your client](#connect-a-client) in another terminal. DFlash2 suggests up to 7 tokens at once. Qwen4 checks them together. With the speed preset, you can send the same code with a different question. Qwen4 and Flash-Next can reuse the part they’ve already read.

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

With DFlash2, Qwen4 supports 65,536 tokens on 32 GB and 36 GB Macs, 131,072 on 48 GB, 262,144 on 64 GB, 524,288 on 96 GB and 1,048,576 on 128 GB.

On M5 with Metal 4, Qwen4 and DFlash2 now share a 50 MiB workspace. In our [long-prompt test](https://tokspur.com/results/#qwen4-context), a 65,447-token prompt and a 3-token answer fitted within a 25 GiB worker budget on a 128 GB M5 Max.

For agents that start with the same files, add `--agents 4` or `--agents 8` to the speed preset. The server stores the shared prefix once. Each agent can ask a different question. [Memory limits and batching](https://tokspur.com/docs/configuration/#qwen4)

To keep long conversation prefixes warm across server restarts, allocate a private SSD checkpoint budget. On a 128 GB M5 Max, a saved 72,035-token prefix restores from SSD in **1.81 seconds**.

```sh
tokspur --model qwen4 serve --speed-preset --checkpoint-cap-gib 6
```

Keep checkpoint directories in private local storage, as saved snapshots store prompt state for fast restoration.

</details>

[Qwen4 weights](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | [DFlash2 for tokspur and llama.cpp](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2)

## Run Flash-Next

On a fresh 128 GB Mac, these commands download the full 177B model with its built-in drafter and start the server. There’s no extra `adopt`, `configure` or `pack build` step. If you’ve already set up Qwen4, add `--model flash-next` after `tokspur` in both commands.

```sh
tokspur pull
tokspur serve --speed-preset
```

<details>
<summary>Give Flash-Next a million tokens of context</summary>

On a 128 GB or larger M5 Mac running macOS 27 or later, stop the server and add the 1.21 GB DFlash2 drafter. Close other memory-heavy apps before you start.

```sh
tokspur --model flash-next pull --dflash2
tokspur --model flash-next serve --speed-preset --drafter dflash2 --shared-prefix-cache \
  --context-length 1048576 --native-memory-gib 116 --kv-mode share --parked-lanes-mib 1024
```

The experimental 1M window includes the prompt, tool results and reply. For shorter projects, DFlash2 supports 262,144 tokens within the standard 96 GiB budget. [Flash-Next setup and memory limits](https://tokspur.com/guides/flash-next/)

</details>

[Flash-Next weights](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF) | [Flash-Next drafter](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-DFlash2)

## Connect a client

Run `tokspur key` for the local API key and set the model name to `tokspur`. Claude Code and Codex CLI talk directly to the server. For MCP tools, configure your client to launch `tokspur mcp` over standard input and output.

| Client | Base URL or command | Native protocol |
| --- | --- | --- |
| Cline, OpenCode, Aider and Chat Completions clients | `http://127.0.0.1:18081/v1` | `/v1/chat/completions` |
| Codex CLI | `http://127.0.0.1:18081/v1` | `/v1/responses` |
| Claude Code | `http://127.0.0.1:18081` | `/v1/messages` |
| Claude Desktop, Claude Code and MCP hosts | `tokspur mcp` | Local `stdio` MCP tools |

[Client setup guides](https://tokspur.com/docs/integrations/) | [API reference](https://tokspur.com/docs/api/)

## Review a contract

A supplier wants payment in 14 days. Your policy says 30. Ask tokspur to show you both passages and propose wording you can accept or reject in Word.

With the server running, put your policies in `references/` and run this command beside the agreement. Omit `--corpus ./references` to review the agreement on its own.

```sh
tokspur review --document agreement.docx --corpus ./references --session "$PWD/policy-review" \
  --evidence-ledger --verify-claims --thinking-schedule adaptive \
  --export-docx "$PWD/agreement-reviewed.docx" --docx-track-changes
```

Open `agreement-reviewed.docx` for the priorities, comments and tracked changes. Check each suggestion against the quoted text in `policy-review/notes.md`. The verification pass can flag disputed claims. It can still miss an issue. For automation, read `policy-review/notes.json`.

When a new draft arrives, reuse the session.

```sh
tokspur review --resume "$PWD/policy-review" --document revised.docx --corpus ./references \
  --export-docx "$PWD/revised-reviewed.docx" --docx-track-changes
```

[Try the payment example](https://tokspur.com/guides/review-a-contract/) | [DOCX, PDF and text input](https://tokspur.com/docs/review/) | [Custom review rules](https://tokspur.com/docs/review/#references)

## How fast is it?

### Flash-Next with a million tokens

We asked Flash-Next to find records and apply rules in two synthetic archives of just over a million tokens each. Both runs used DFlash2 on a 128 GB M5 Max. We timed each request through to the last token. The total includes both initial reads and excludes server startup.

| Flash-Next | All 208 requests | Median of 206 cached follow-ups | Exact answers |
| --- | ---: | ---: | ---: |
| [v0.12.0](https://github.com/san-digital/tokspur/releases/tag/v0.12.0) | 55m 10s | 931 ms | 122/208 |
| [v0.13.0 candidate, 17th December 2026](https://github.com/san-digital/tokspur/pull/42) | **24m 24s** | **435 ms** | **136/208** |

The candidate took about 11 minutes to read each archive and answer the first question. With the text cached, the next 206 replies took **435 ms** at the median. The candidate corrected 16 mistakes and missed 2 questions that v0.12.0 got right. [Test method](https://tokspur.com/results/methodology/#archives)

### Coding on a 128 GB M5 Max

| Task | Result | What we timed |
| --- | ---: | --- |
| Qwen4 on [Anubis 3.9](https://tokspur.com/results/#anubis) | **194.26 tokens/s** | Submitted run on 14th December 2026 with v0.11.0. The 5 runs averaged 195.42 tokens/s including thinking tokens. |
| Qwen4 returning 256 tokens of Rust | **0.71 seconds** | The full HTTP reply with 2,059 tokens cached. The first payload arrived in 38 ms, compared with 2.10 seconds on a fresh prompt. |
| Qwen4 with DFlash2 | **8.1×** as fast | Generation across 11 tests rose from 42.59 to 343.93 tokens/s. All 484 tokens matched direct decoding. On the 6 scored prompts alone, Qwen4 reached 405 tokens/s. |
| Flash-Next writing Rust | **232.4 tokens/s** | 4 complete HTTP requests with 2,048 tokens cached. All 4 solutions compiled and passed execution tests. |

On a physical 64 GB M1 Max running Metal 3.2, Qwen4 matched all `3,872/3,872` reference tokens across eight configurations and completed cached 256-token HTTP replies in 6.53 seconds.

[Full benchmarks and methodology](https://tokspur.com/results/) | [Benchmark your own Mac](COMMUNITY.md)

### Do the answers repeat?

We fixed a timing issue that could change replies at temperature zero. We ran the signed v0.13.0 release twice from a fresh start on a 128 GB M5 Max. With the DFlash2 speed preset, [both models repeated all 50 replies](https://tokspur.com/results/#repeatability) byte for byte.

## Manage tokspur

Check running servers with `tokspur status` and stop them with `tokspur stop`. [Updates and releases](https://tokspur.com/releases/)

## Need a custom deployment?

San Digital can train a drafter on your vocabulary, set up local review rules or help your team run Qwen on its own Macs. [Talk to San Digital](https://tokspur.com/consulting/)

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
