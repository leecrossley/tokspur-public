<p align="center">
  <a href="https://tokspur.com/#gh-light-mode-only"><img src="https://tokspur.com/assets/brand/tokspur-wordmark-960.png" width="320" alt="tokspur"></a>
  <a href="https://tokspur.com/#gh-dark-mode-only"><img src="https://tokspur.com/assets/brand/tokspur-wordmark-reversed-960.png" width="320" alt="tokspur"></a>
</p>

# Run Qwen faster on your Mac

Connect your editor or coding agent to Qwen4 or Flash-Next. Check a contract against your own policies and see the wording behind each finding. tokspur processes your code and documents on your Mac, with no charge per token.

Qwen4-35B-A3B generated **169.77 tokens/s** on a 128 GB M5 Max with tokspur. That was the [fastest run for this model on Anubis](https://devpadapp.com/leaderboard.html#q=qwen4-35b-a3b) on 12th December 2026.

[Get started](https://tokspur.com/get-started/) | [Connect a client](#connect-a-client) | [Review a contract](#review-a-contract) | [See the benchmarks](#how-fast-is-it)

## Choose a model

You need an Apple silicon Mac with at least 32 GB of unified memory and macOS 26 or later. M1 to M4 Macs use Metal 3.2. On M5, Metal 4 NAX acceleration needs macOS 27 or later.

| Unified memory | Default on a new installation | Download | Model licence |
| --- | --- | --- | --- |
| 32 GB to under 128 GB | [Qwen4-35B-A3B](#run-qwen4) | 32.90 GB plus 790 MB for DFlash2 | Apache 2.0 |
| 128 GB or more | [Qwen3.8 Flash-Next](#run-flash-next) | 118.2 GB including the built-in drafter | Qwen Community License 1.0 |

Run `tokspur --model qwen4 doctor` to check your memory profile. We tested all 4 profiles on a 128 GB M5 Max with a 40-core GPU. We haven’t tested them on Macs with less physical memory. [Hardware and storage](https://tokspur.com/docs/requirements/)

## Install

```sh
curl -fsSL https://tokspur.com/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
tokspur --version
tokspur doctor
```

Check `selected_model` and `model_licence` in the output. If only Qwen4 or Flash-Next is set up, tokspur reuses it. To choose a model yourself, put `--model qwen4` or `--model flash-next` before the command.

The installer and updater tell tokspur.com the type of check and the installed version. To opt out, run `export TOKSPUR_ANALYTICS=0` before installation or run `tokspur update --count-off` afterwards. [Privacy](https://tokspur.com/privacy/)

## Run Qwen4

```sh
tokspur --model qwen4 pull --dflash2
tokspur --model qwen4 serve --drafter dflash2 --shared-prefix-cache
```

tokspur reads the 3 Q4_K files directly. DFlash2 suggests up to 7 tokens at a time and Qwen4 checks them together. By default the drafter uses its full vocabulary. For English and code, try `tokspur --model qwen4 serve --speed-preset` to use the smaller 98K draft vocabulary.

With the speed preset, tokspur sends the first token as soon as it can. To use the previous setting, add `--first-output-packet 8`.

If you repeat a short request at temperature zero, Qwen4 with DFlash2 can reuse the prompt and generate a fresh answer. It can also reuse the start of a prompt when you ask different questions about the same text. The shared cache keeps up to four short entries in memory. Use `--no-shared-prefix-cache` to turn it off.

<details>
<summary>Japanese prompts and other languages</summary>

For Japanese, install the drafter trained on Japanese alongside the default one.

```sh
tokspur --model qwen4 pull --dflash2-variant japanese
tokspur --model qwen4 serve --speed-preset --dflash2-variant japanese --dflash2-vocab-gather cjk80k
```

tokspur remembers the last drafter you downloaded or used. Pass `--dflash2-variant default` to switch back. For Chinese, Japanese or Korean with the speed preset, use `--dflash2-vocab-gather cjk80k` or `--dflash2-vocab-slice 0` for the full vocabulary.

</details>

[Qwen4 weights](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | [DFlash2 for tokspur and llama.cpp](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2)

## Run Flash-Next

On a fresh installation with 128 GB or more, these commands download the full 177B model and start the server. There’s no extra `adopt`, `configure` or `pack build` step.

```sh
tokspur pull
tokspur serve --speed-preset
```

<details>
<summary>Use DFlash2 with Flash-Next</summary>

Flash-Next includes its own drafter. To use the separate 1.21 GB DFlash2 download, run these commands instead.

```sh
tokspur --model flash-next pull --dflash2
tokspur --model flash-next serve --speed-preset --drafter dflash2 --shared-prefix-cache
```

For Japanese, Chinese or Korean, add `--dflash2-vocab-gather cjk64k` or `--dflash2-vocab-gather cjk80k` to the server command.

</details>

[Flash-Next weights](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF) | [Flash-Next drafter](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-DFlash2)

## Connect a client

Leave the server running. In another terminal, run `tokspur key` to get the API key. If both models are set up, use `tokspur --model qwen4 key` or `tokspur --model flash-next key`. Use `tokspur` as the model name.

| Client | Base URL | API |
| --- | --- | --- |
| OpenAI-compatible editors, Aider and OpenCode | `http://127.0.0.1:18081/v1` | Chat Completions |
| Codex CLI | `http://127.0.0.1:18081/v1` | Responses |
| Claude Code | `http://127.0.0.1:18081` | Messages |

The default 65,536 tokens cover the prompt, conversation, tool calls and reply. The server handles `/v1/chat/completions`, `/v1/responses` and `/v1/messages` directly.

Check which files and network services your client can access before sharing private code. [Client setup](https://tokspur.com/docs/integrations/) | [API reference](https://tokspur.com/docs/api/)

## Review a contract

With the server running, open another terminal in the folder containing your agreement. Use a DOCX file, Markdown, plain text or a PDF with selectable text.

```sh
tokspur review --document agreement.pdf --session "$PWD/review-out" --evidence-ledger
```

Read the findings and quotations in `review-out/notes.md`. Check each conclusion against the agreement. For detailed notes, leave out `--evidence-ledger`.

To compare a contract with your own policies, put the reference files in `references/` and start a new session. Resume that session when the next draft arrives.

```sh
tokspur review --document agreement.docx --corpus ./references --session "$PWD/policy-review" --evidence-ledger
tokspur review --resume "$PWD/policy-review" --document revised.docx --corpus ./references
```

Use `--rubric policy.json` to set your own checks when you start a review. [Review guide](https://tokspur.com/docs/review/)

<details>
<summary>Sources, citations and saved sessions</summary>

With `--document`, tokspur numbers clauses `"1"`, `"2"` and so on. In `clauses.extracted.json` the SHA-256 digest covers the original file. Byte offsets and paragraph numbers refer to the extracted, normalised UTF-8 text. PDF page numbers refer to the original. You can also supply a JSON array of `{id, title, text}` objects with `--clauses`.

The evidence ledger allows up to 6 findings per clause. Each must cite the current clause. `C01.S1` identifies the first sentence of clause `"1"`. A finding can also cite a retrieved policy passage such as `S01.P1`. tokspur copies the wording into `notes.md` and `notes.json`. The ledger checks claims about liability limits, control and decision rights against the cited contract sentences. A policy can establish what your organisation requires. You still need to check what the agreement says.

```sh
tokspur review --resume "$PWD/review-out"
```

Resuming uses the saved inputs and rubric. Add `--document` or `--clauses` for a revised agreement. In a session with references, add `--corpus` to refresh them. tokspur reopens ledger notes that cite changed or removed passages and keeps unaffected notes. If either input fails validation, the previous checkpoint stays available. Start a new session to change the review mode or rubric.

</details>

## How fast is it?

[Anubis](https://devpadapp.com/leaderboard.html#q=qwen4-35b-a3b) ranked our run first among 15 Qwen4-35B-A3B entries on 12th December 2026. We used tokspur 0.10.2, Q4_K weights and DFlash2 for the Python palindrome task. Our 5 runs averaged **171.65 tokens/s**, including thinking tokens. We submitted the fifth run. Other entries used different prompts and model precision. [Try the same test](COMMUNITY.md#repeat-the-anubis-test)

On a 128 GB M5 Max MacBook Pro, Qwen4 returned 256 tokens of Rust in **0.74 seconds** with the prompt cached. The reply began after **74 ms**. With a fresh prompt, it began after **2.30 seconds**. We ran this test with tokspur 0.8.0.

| tokspur 0.7.0 tests on the same Mac | Result | Timing |
| --- | ---: | --- |
| Qwen4, all 11 tests, 98K draft vocabulary | **8.1×** | Generation at 343.93 tokens/s with DFlash2 and 42.59 tokens/s without it. All 484 output tokens matched. We ran the 98K setting twice and the baseline once. |
| Qwen4, 6 prompts, 98K draft vocabulary | **405 tokens/s** | Generation from the first token to the last on the 6 scored prompts. |
| Qwen4, 6 prompts, full draft vocabulary | **9.1×** | Generation at 392.42 tokens/s with DFlash2 and 43.30 tokens/s without it. |
| Flash-Next, 4 Rust completions with DFlash2 | **230.5 tokens/s** | Full HTTP requests. Each reused all 2,048 prompt tokens. All 4 passed the compiler checks. |

[Results and test conditions](https://tokspur.com/results/) | [Test your Mac and share the results](COMMUNITY.md)

## Manage tokspur

Use `tokspur status` to see running servers and `tokspur stop` to stop them. Run `tokspur update` to install the latest release, then restart the server. [Signed releases and updates](https://tokspur.com/releases/)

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

The runtime uses the [Apache 2.0 licence](LICENSE). The weights have their own [model licences](MODEL_LICENCES.md). See [NOTICE](NOTICE) for credits and [Security](https://github.com/san-digital/tokspur/security) to report a vulnerability.
