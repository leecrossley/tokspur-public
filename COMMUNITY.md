# Benchmark Qwen on your Mac

How quickly can your Mac fix a line of Python? Ask Qwen to correct a basket total and a ticket expiry check. The script sends each request three times at temperature zero and checks all six answers.

For a generation test, try [Anubis](#reproduce-the-1-anubis-qwen4-result). Our Qwen4-35B-A3B entry led all 21 matching results on 19th December 2026. Anubis measures output speed, including thinking tokens.

## Check that two chats overlap

Try the [live forks example](https://tokspur.com/guides/live-forks/) with the signed v1.1.0 release. Start a guest email, then branch from the original booking policy to write a checklist. The example sends the second request as soon as the first reply starts.

We checked that each branch generated tokens before the first reply finished. [See the overlap test](https://tokspur.com/results/methodology/#live-forks). Restart the server without `--live-forks` before running the edit test below.

## Run the two-edit speed test

[Install tokspur](https://tokspur.com/get-started/), pull Qwen4 with DFlash2 and start a clean server.

```sh
tokspur --model qwen4 pull --dflash2
tokspur --model qwen4 serve --speed-preset
```

In a second terminal, run the local benchmark script with Python 3.12 or later.

```sh
git clone https://github.com/san-digital/tokspur.git
cd tokspur
python3.12 scripts/community_benchmark.py --model qwen4
```

For Flash-Next on a Mac with 128 GB or more, use these commands instead and pass `--model flash-next` to the benchmark script.

```sh
tokspur --model flash-next pull --dflash2
tokspur --model flash-next serve --speed-preset --drafter dflash2 --shared-prefix-cache
```

Look for `"passed": 6` in the JSON. For each edit, compare `first` with `repeat-1` and `repeat-2`. The script measures how long you wait for the first text (`first_text_ms`) and the complete reply (`complete_ms`). It checks Python syntax trees without running the generated code.

These are exact repeats of short prompts. To try [follow-up questions](README.md#get-faster-follow-ups), send the same long file twice and change the question at the end.

## Compare another local runtime

Test `llama.cpp` or MLX on the exact same prompts, power state and context window. Stop the first server, launch the other runtime on your chosen port with thinking disabled and run these commands.

```sh
python3.12 scripts/community_benchmark.py --model qwen4 --runtime llama.cpp --port 8080 --model-id qwen4
python3.12 scripts/community_benchmark.py --model qwen4 --runtime mlx --port 8080 --model-id qwen4
```

Set `BENCH_API_KEY` in your shell if the target server requires authentication. Include the runtime version, quantisation and drafter settings when comparing results.

## Reproduce the #1 Anubis Qwen4 result

Start a fresh Qwen4 server with Q4_K weights, the BF16 DFlash2 drafter and the speed preset.

```sh
tokspur --model qwen4 serve --speed-preset
```

The original submission used tokspur 0.11.0. Record your installed version with `tokspur --version` when you repeat it.

Open [Anubis 3.9](https://github.com/uncSoft/anubis-oss/releases/tag/v3.9.0), connect to `http://127.0.0.1:18081/v1` with model `tokspur`, and select **Algorithm Implementation** (longest palindromic substring in Python). Leave thinking enabled, set maximum tokens to 4,096, temperature to 0, top p to 1 and fixed seed to 42, and run 5 repetitions. On our 128 GB M5 Max on 14th December 2026 ([entry #2066](https://devpadapp.com/leaderboard.html#q=tokspur)), run 5 recorded **194.26 tokens/s** and the five-run group averaged **195.42 tokens/s** (95% confidence interval `194.52–196.54 tokens/s`).

## Share your Mac benchmark

[Post a Mac benchmark report on GitHub](https://github.com/san-digital/tokspur/issues/new?template=mac-benchmark.yml) with your Mac model, unified memory and JSON summary (omitting local paths or keys). See [published results and methodology](https://tokspur.com/results/) for full M5 Max and M1 Max measurements.
