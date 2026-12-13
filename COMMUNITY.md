# Benchmark Qwen on your Mac

See how fast your Mac edits code and generates completions with tokspur, and compare local runtimes head to head on the same hardware.

On a 128 GB M5 Max with tokspur 0.11.0, Qwen4-35B-A3B completes repeated Python edits in **38.5 ms** (**26.8 ms** to first text) and leads all 16 public `Qwen4-35B-A3B` entries on Anubis at **194.26 tokens/s** (**195.42 tokens/s** five-run average). Community reports across 32 GB, 36 GB, 48 GB, 64 GB and 128 GB Macs help teams pick the fastest configuration for every Apple silicon machine.

## Run the two-edit speed test

[Install tokspur](https://tokspur.com/get-started/), pull Qwen4 with DFlash2 and start a clean server.

```sh
tokspur --model qwen4 serve --speed-preset
```

In a second terminal, run the local benchmark script with Python 3.12 or later.

```sh
git clone https://github.com/san-digital/tokspur.git
cd tokspur
python3.12 scripts/community_benchmark.py --model qwen4
```

On a 128 GB Mac with Flash-Next, start `tokspur --model flash-next serve --speed-preset --drafter dflash2 --shared-prefix-cache` and pass `--model flash-next`.

The script talks exclusively to `127.0.0.1`, verifies the returned Python syntax tree on every pass, and reports time to first text and full completion across initial and repeated requests. Nothing leaves your Mac.

## Compare another local runtime

Test `llama.cpp` or MLX on the exact same prompts, power state and context window. Stop the first server, launch the other runtime on your chosen port with thinking disabled, and run:

```sh
python3.12 scripts/community_benchmark.py --model qwen4 --runtime llama.cpp --port 8080 --model-id qwen4
python3.12 scripts/community_benchmark.py --model qwen4 --runtime mlx --port 8080 --model-id qwen4
```

Set `BENCH_API_KEY` in your shell if the target server requires authentication. Include the runtime version, quantisation and drafter settings when comparing results.

## Reproduce the #1 Anubis Qwen4 result

Start a fresh Qwen4 server on tokspur 0.11.0 with Q4_K weights, the BF16 DFlash2 drafter and the speed preset:

```sh
tokspur --model qwen4 serve --speed-preset
```

Open [Anubis 3.9](https://github.com/uncSoft/anubis-oss/releases/tag/v3.9.0), connect to `http://127.0.0.1:18081/v1` with model `tokspur`, and select **Algorithm Implementation** (longest palindromic substring in Python). Leave thinking enabled, set maximum tokens to 4,096, temperature to 0, top p to 1 and fixed seed to 42, and run 5 repetitions. On our 128 GB M5 Max on 14th December 2026 ([entry #2066](https://devpadapp.com/leaderboard.html#q=tokspur)), run 5 recorded **194.26 tokens/s** and the five-run group averaged **195.42 tokens/s** (95% confidence interval `194.52–196.54 tokens/s`).

## Share your Mac benchmark

[Post a Mac benchmark report on GitHub](https://github.com/san-digital/tokspur/issues/new?template=mac-benchmark.yml) with your Mac model, unified memory and JSON summary (omitting local paths or keys). See [published results and methodology](https://tokspur.com/results/) for full M5 Max and M1 Max measurements.
