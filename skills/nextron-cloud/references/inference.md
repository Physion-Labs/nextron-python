# Inference

## Serverless chat

Call a base model with the same key you use for training. You can also replace `model=...` with
`job_id="job_..."` to serve a saved model. Check the estimate and get approval for the cost before running.
Use `client.inference.estimate(model="qwen3.8-27b", max_hours=1)` for the example below.

```python
from nexcloud import NexCloud

with NexCloud() as client:
    reply = client.chat.completions.create(
        model="qwen3.8-27b",
        messages=[{"role": "user", "content": "Why is the sky blue?"}],
        max_tokens=256,
    )
    print(reply.choices[0].message.content)
```

`client.inference.serverless` is a shorter name for the same method. For streaming, consume the iterator
inside the client context. The first iteration sends the request.

```python
with NexCloud() as client:
    for chunk in client.inference.serverless(
        model="qwen3.8-27b",
        messages=[{"role": "user", "content": "Write a two-line poem about snow."}],
        stream=True, temperature=0.7, max_tokens=256,
    ):
        for choice in chunk.choices:
            print(choice.delta.content or "", end="", flush=True)
```

- Keep a client open across requests. Calls with the same model or job, `max_hours` and `idle_timeout`
  share a run, even when several threads make the first call together. Separate clients create separate runs.
  To attach media or use a separate OpenAI client, use the explicit run API below.
- The first request waits for capacity and model loading. `startup_timeout` defaults to 600 seconds.
  A startup failure triggers a stop request. Generation uses the client's HTTP timeout.
- Pass chat options directly or in `extra_body`. For example, use `response_format` for structured replies.
  Read token counts from `reply.usage`. A stream may include a final usage chunk with no choices.
- Each run reserves balance and bills for tokens. The default idle timeout is 120 seconds.
  `max_hours` (default 1) limits **each run**. After expiry the next request can start a new run with a
  new balance hold. The SDK can queue a prompt while the model loads. It only resubmits after confirmed
  withdrawal of an unclaimed request or a pre-dispatch rejection by an expired run. A network failure or interrupted stream propagates to the caller.
- Finish requests before closing the client. Leaving the context or calling `client.close()` requests a stop
  for runs started by this helper. Runs started with `inference.start` remain under your control.

## Managing runs explicitly

An inference run serves the model a training job or an RL run saved, on the GPUs of the cluster that trained it: try
a fine-tune right after training, and download it (checkpoints.md) only when it is good. A job's model stays there for
7 days after training. `--job rl_.../<name>` serves what an RL run saved under a name (serverless-rl.md, "Saves during
a run"), also while that run is still open. Billed by its tokens, like an RL run's sampling: prompt tokens read, cached prompt tokens and
generated tokens, at the model's `token_prices` (`inference start` without `--yes` prints them; an answer's `usage`
names its cached prompt tokens); loading the model and idle time are not billed. `nextron-cloud jobs billing inf_...`
(`jobs.billing(id)` in Python) shows what the run holds and, once it has ended, what it was charged. A run stops itself after `--max-hours`, or
after `--idle-timeout` seconds without a request (default 1800).

An organisation has two inference runs at once: a third stays `queued` until one of them stops. A queued run's
`waiting_for` says what it waits for: `your_runs` (your organisation's own jobs and runs hold all it may use at once)
or `capacity` (no GPUs are free yet). `starting` means its GPUs are taken and the model loads.

A run can also serve a base model with no training job, to measure it on your evaluation set before training: start
it with `--model` (a model whose `methods` list `inference`) instead of `--job`.

```bash
nextron-cloud inference start --job job_... --max-hours 1          # the price only (exit code 3)
nextron-cloud inference start --job job_... --max-hours 1 --yes    # prints the run: inf_...
nextron-cloud inference start --model qwen3.8-27b --max-hours 1 --yes   # or a base model
nextron-cloud inference wait inf_...                               # until the model is loaded, 3 to 5 minutes
nextron-cloud inference url inf_...                                # the base URL for an OpenAI client
nextron-cloud inference stop inf_... --wait                        # always, when you are done
```

## Call it

Many prompts at once (an evaluation set): `connect` sends a whole batch in one request, as in an RL run.

```python
from nextron_cloud import NexTron

client = NexTron()
with client.inference.connect("inf_...") as live:
    batch = live.sample(prompts, n=1, max_tokens=512, temperature=0)   # prompts: strings or chat message lists
    replies = [group[0].text for group in batch]
```

Code written for OpenAI's API works with the run's base URL and your NexCloud key (`uv pip install openai`):

```python
import os

from openai import OpenAI

llm = OpenAI(base_url=client.inference.openai_base_url("inf_..."), api_key=os.environ["NEXTRON_API_KEY"])
reply = llm.chat.completions.create(model="any", messages=[{"role": "user", "content": "..."}], max_tokens=512)
```

- `chat/completions`, `completions` and `models`; any `model` name means the run's model.
- Chat prompts render with thinking off, as jobs train (data.md). Ask for it with
  `extra_body={"chat_template_kwargs": {"enable_thinking": True}}`.
- A model that reasons before it answers (`muse-glimmer-30b`) returns the answer as the content and the reasoning
  apart: `reasoning_content` in a chat completion, `reasoning` on a sample. Give `max_tokens` room for both.
- `qwen4-35b-a3b` with thinking on returns its reasoning apart as well (the message's `reasoning`), and takes how
  much to think beside it: `extra_body={"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"}}`
  (`low`, `high` or `xhigh`; `high` when unset).
- `stream=True` streams the answer as it is generated; a long answer should stream. Without it, one call must finish
  in about 90 seconds through the public API: keep `max_tokens` moderate, and send large batches with `connect`
  instead (it polls, so it has no such limit).

The models that can be served list `inference` in `client.models()[i].methods`.

## Images and videos

A job trained on images or videos is served with them when the run starts with `images=True` (CLI `--images`):
prompts then hold image and video parts as in media.md ("Serve the trained model"). Videos are read with the frame
settings the job trained with. A prompt's images and videos count toward the run's context (`max_seq_len` of the
`inference` method). 
Files the run has not seen are uploaded and checked first, which can take minutes while the run waits. For
an evaluation set, check the files before the run starts and give them to it:

```python
media = client.datasets.upload_images(paths)                 # checked now, before any run starts
run = client.inference.wait(client.inference.start(job_id="job_...", max_hours=1, images=True).id)
with client.inference.connect(run.id) as live:
    live.add_images(paths, dataset_id=media.id)                 # the run takes the checked files: seconds
    batch = live.sample(prompts, max_tokens=64, temperature=0)  # prompts name the same paths
client.inference.stop(run.id)
```

Reuse `media` for every run of the same set. Without it, each run uploads its files as a dataset of its own
(`images of inf_...`), deleted once the run has ended; it counts toward the 50 datasets an account keeps meanwhile.
