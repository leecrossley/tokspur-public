# How fast is Qwen on your Mac?

Help other Mac owners choose a model. We’re especially interested in results from Macs with 32, 36, 48 or 64 GB of physical memory. We also welcome larger Macs and comparisons on the same machine.

The test asks for a price calculation and an expiry check to be fixed. It compares Python syntax without running the reply. It records the time to the first visible text, the time to the end of the reply and whether the edit matched. It sends the same request twice more. A repeat does not prove a cache hit.

## Run the test

[Install tokspur](https://tokspur.com/get-started/) and download the model. Close other inference servers. Start a fresh server and leave it running.

```sh
tokspur --model qwen4 serve --drafter dflash2 --shared-prefix-cache
```

In a second terminal, run the following commands with Python 3.12 or later. Skip the clone if you already have the current source.

```sh
git clone https://github.com/san-digital/tokspur.git
cd tokspur
python3.12 scripts/community_benchmark.py --model qwen4
```

For Flash-Next, use a Mac with at least 128 GB. Start it with `tokspur --model flash-next serve --speed-preset` and change the test to `--model flash-next`.

The script connects only to the local server. It reads the model key with `tokspur key`. Nothing is uploaded. An incomplete request or a different edit counts as a failure and the command exits with a non-zero status. Include those attempts too.

## Compare another runtime

Use the same Mac, model files, context limit, power settings and prompts. Stop the first server. Start the next server with thinking off and select its local port and model name. For a server that requires a key, set `BENCH_API_KEY` in your shell. Leave it unset otherwise.

```sh
python3.12 scripts/community_benchmark.py --model qwen4 --runtime llama.cpp --port 8080 --model-id qwen4
python3.12 scripts/community_benchmark.py --model qwen4 --runtime mlx --port 8080 --model-id qwen4
```

The server must support streaming Chat Completions. Use the model name it expects. Record the exact software versions, quantisation and drafter settings. If the weights, cache behaviour or thinking settings differ, describe each setup separately. This test requests greedy decoding with a limit of 256 tokens. Both tasks are short. The results measure responsiveness on these edits and say little about longer coding tasks.

## Repeat the Anubis test

The [Anubis leaderboard](https://devpadapp.com/leaderboard.html#q=qwen4-35b-a3b) measures output speed. Our entry used a different prompt from the 2 edits above. To repeat it, start a fresh server with `tokspur --model qwen4 serve --speed-preset` on tokspur 0.10.2. We used the Q4_K weights, the BF16 DFlash2 drafter and a 65,536-token context.

In [Anubis 3.9](https://github.com/uncSoft/anubis-oss/releases/tag/v3.9.0), connect to your local server and choose **Algorithm Implementation**. It asks for a Python function to find the longest palindromic substring. Leave thinking on. Set the output limit to 4,096 tokens, temperature to 0, top p to 1 and the fixed seed to 42. Run it 5 times without a warm-up. The first request read 51 prompt tokens. The next 4 reused them.

Report the submitted run and the mean separately. Include your Mac, memory, model precision and drafter. Anubis counts thinking tokens in the output rate. It does not check the generated code.

## Share your result

[Open a Mac benchmark report](https://github.com/san-digital/tokspur/issues/new?template=mac-benchmark.yml). Check the JSON before posting. Leave out keys, logs, local paths, serial numbers and private code. GitHub issues are public.

We group reports by chip, memory and model. We keep the first attempt separate from repeats and distinguish community submissions from [our own measurements](https://tokspur.com/results/).
