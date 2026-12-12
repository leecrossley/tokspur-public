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

## Share your result

[Open a Mac benchmark report](https://github.com/san-digital/tokspur/issues/new?template=mac-benchmark.yml). Check the JSON before posting. Leave out keys, logs, local paths, serial numbers and private code. GitHub issues are public.

We group reports by chip, memory and model. We keep the first attempt separate from repeats and distinguish community submissions from [our own measurements](https://tokspur.com/results/).
