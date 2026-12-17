# Serverless RL

NexCloud has two modes.

| | Managed training | Serverless RL |
|---|---|---|
| You send | a dataset and settings | prompts and rewards from your own loop |
| NexCloud runs | the whole training run | every sample and every optimizer step, on the run's GPUs |
| Client | this SDK: `jobs` | this SDK: `rl.connect`; or the `tinker` SDK, pointed at the run |
| Billed by | tokens trained | tokens: prompts read, replies sampled, sequences trained |
| Use it for | fine-tuning on examples; RL with a built-in reward | your own RL loop: environments, tools, multi-turn episodes, your reward code |

An RL run is a model loaded on a node of GPUs, kept for you until you stop it. Your loop, environments and reward code run on your machine; NexCloud
samples with vLLM and trains all of the model's weights (not an adapter) on the same GPUs. There are two ways to drive
one: NexCloud's own calls (below, the default) and Tinker's API, for code already written for the `tinker` SDK.

A model that has Serverless RL lists `interactive` under its methods in `nextron-cloud models`, with its
`token_prices`; `rl start` answers "coming soon" for one without it.

## Start and stop

```bash
nextron-cloud rl start --model qwen3.8-27b --max-hours 2                   # the price only: exits 3, starts nothing
nextron-cloud rl start --model qwen3.8-27b --max-hours 2 --yes             # after the owner agreed
nextron-cloud rl wait rl_...                                               # 6-12 minutes; progress on stderr
...                                                                        # your loop, one of the two ways below
nextron-cloud rl stop rl_... --wait                                        # stop the run; returns when it has closed
```

An RL run is billed by its tokens, at four prices per million (`token_prices` of the model's `interactive` method, US
cents; `rl start` without `--yes` prints them): `prefill` for the prompt tokens a sample reads, `cached_prefill` for
those it had read before (a fifth of `prefill`), `sample` for the tokens it generates, `train` for the tokens a
training step trains (a forward pass that only scores counts as `train`). A loop that sends the conversation so far
every turn has most of its prompt tokens counted as `cached_prefill`: 75-90% in three agent runs of `qwen3.8-27b`
(2026-12-09). Runs of `qwen4-35b-a3b` read every prompt in full and count none. Starting holds `credits` for `--max-hours`;
when the run stops, the hold is returned and its tokens are charged. `rl.get(id).usage` is its tokens so far by kind.
`nextron-cloud jobs billing rl_...` (`jobs.billing(id)` in Python) shows what the run holds and, once it has ended, what it was charged.
Loading the model and idle time are not billed.

## Your loop with this SDK: sample, score, train

```python
from nextron_cloud import NexTron

client = NexTron()
run = client.rl.wait(client.rl.start(model="qwen3.8-27b", max_hours=2).id)
try:
    with client.rl.connect(run.id) as live:
        for step in range(20):
            batch = live.sample([p["question"] for p in problems], n=8, max_tokens=512)   # one call, every prompt
            rewards = [[score(p, reply.text) for reply in group] for p, group in zip(problems, batch)]   # your code
            result = live.train(batch, rewards, learning_rate=2e-6)                        # one optimizer step
            print(step, result.reward_mean, result.zero_variance_fraction, result.client_s)
        live.finish()                       # saves the model and stops the run
finally:
    client.rl.stop(run.id)                  # also when your loop fails
```

- `sample`: a prompt is a string (one user message), a list of chat messages, or `{"messages": [...], "tools": [...]}`;
  the run renders it with the model's chat template, so you need no tokenizer. All prompts of a call are generated
  together. `batch[i][j]` is reply `j` to prompt `i`: `.text`, `.finish_reason` (`stop` or `length`), `.tokens`. On a model that
  reasons before it answers (`muse-glimmer-30b`), `.text` is the answer and `.reasoning` what it wrote before it.
- `train`: one reward per reply. The run kept each reply's tokens and sampler logprobs, so only the rewards
  travel. The advantage of a reply is its reward minus the mean reward of the replies to the same prompt
  (`advantage="centered"`); `"normalized"` also divides by their standard deviation, `"raw"` uses the reward as it is.
- Several turns (tools, an environment that answers): sample each turn with the conversation so far as the prompt,
  then train on episodes: `live.train(episodes=[Episode([turn1, turn2], reward=1.0, group="task-7")], ...)`. An
  episode has one reward; `group` names the episodes it is compared with.
- Per call: `learning_rate` (required), `loss` (`importance_sampling`, `ppo`, `cispo`; `clip_low` / `clip_high`),
  `substeps` (optimizer steps the episodes are split over), `beta1`, `beta2`, `eps`, `weight_decay`.
- The weights change with every `train`: replies sampled before it cannot be trained after it.
- `result` is the step's record, and the run keeps one per training call (`client.rl.metrics(run_id)`):
  - how it went: `reward_mean`, `reward_std`, `zero_variance_fraction` (groups whose replies all got the same reward
    teach nothing: mostly `all_best_fraction` means the task is too easy, `all_worst_fraction` too hard),
    `truncated_fraction` (replies cut by `max_tokens`), `completion_length_mean`, `kl_sample_train` (near 0 when the
    sampler and the trainer agree; a rising value says the learning rate is too high. On `qwen4-35b-a3b` it is
    0.3-0.5 from the first step, as the two round differently and this model amplifies it: watch whether it rises);
  - where the time went: `idle_s` before the step, then `step_s` = `generation_s` + `train_s` + `client_s`. `client_s` is the run waiting for
    you (scoring, the network): it is not billed, but the run's GPUs wait, so speed up your reward code if it is large;
  - what was trained: `tokens`, `tokens_per_s_per_gpu`, `rows`, `row_fill`; and `session_s`, the run's time so far.
- Look at what the model writes: `nextron-cloud rl rollouts rl_...` (`client.rl.rollouts(id, step=N)`)
  shows the best and the worst group of a training call with their rewards, kept by the run itself.
- Keep a record of the run: `client.rl.connect(id, log_dir="runs/math-1")` appends every step's record to
  `metrics.jsonl` and the first groups it trained (prompts, replies, rewards) to `rollouts.jsonl`. Read a few
  rollouts every so often: a reward that rises while the replies get worse is the model gaming your reward code. For
  Weights & Biases, `wandb.log(result.model_dump())` after each `train`.
- Size your steps to fill the trainer's rows. A step's sequences are packed into rows of at most `result.row_tokens`
  tokens on each GPU, and a row costs a few seconds however full it is. `result.row_fill` says how full they were:
  aim for 0.9 or more by sampling `gpus * rows * row_tokens` tokens a step (prompts included) for a whole number of
  `rows`. Just over a multiple is the worst case: one more row on every GPU, each partly empty. `row_tokens` differs by
  model, and a mixture-of-experts model (`gemma-4-26b-a4b`) pads every row to a fixed length: there a partly filled
  row costs as much as a full one, and the first step at a row length takes 20-50 s longer than the ones after it
  (1-3 minutes on `qwen4-35b-a3b`).
- An open `LiveRun` tells the run you are alive every 20 seconds, so slow reward code is fine; if your process dies
  the run stops 3 minutes later.

## With the tinker SDK

An RL run also serves Tinker's HTTP API: code written for the `tinker` SDK (your own, or
[tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook)'s loops and recipes) runs unchanged once
two environment variables point at the run. It sends one request per prompt and the sampled tokens back with
every step, so a step takes longer on the wire than with the calls above.

```bash
eval "$(nextron-cloud rl env rl_...)"                                      # TINKER_BASE_URL, TINKER_API_KEY
pip install tinker tinker-cookbook
python -m tinker_cookbook.recipes.math_rl.train env=gsm8k model_name=Qwen/Qwen3.8-27B \
    renderer_name=qwen3_8_disable_thinking loss_fn=importance_sampling learning_rate=1e-6 \
    group_size=4 groups_per_batch=16 max_tokens=1024 max_steps=3 eval_every=0 save_every=0
```

In Python: `os.environ.update(client.rl.env(run.id))` before `import tinker` (it holds your key: do not
print it). On `qwen4-35b-a3b` the `tinker` SDK's `get_tokenizer()` cannot load the model's tokenizer:
`pip install tiktoken xgrammar` and load it with `AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B", trust_remote_code=True)`. [nextron-cookbook](https://github.com/Physion-Labs/nexcloud-cookbook) has tested settings for cookbook
recipes (`nextron-cookbook run math`), measured results and the full compatibility table.

## Rules

- An RL run keeps its GPUs and its hold of credits until it is stopped, whether or not anything trains. Show the
  owner the prices first (`rl start` without `--yes`), and always stop it: when your loop ends, and when it fails.
- It also stops itself: when your training client ends its session (with the `tinker` SDK: the end of a
  `with tinker.ServiceClient() as service:` block, or `service.close("success").result()`; the state becomes
  `closing` within about 15 seconds), after `--max-hours`, and after `--idle-timeout` seconds (default 1800) without
  a sample or a training step. A client that goes away without ending its session leaves the run ready, with its
  hold, until 3 minutes after its last heartbeat: a killed process, and also a script that made a bare
  `tinker.ServiceClient()` and returned (the `tinker` SDK does not end the session when the process exits). Stop it
  yourself to release it sooner, and in scripts stop it in a `trap` or `finally`.
- When the run begins to stop (state `closing`: your `rl stop`, the client finishing, or the limits above), the
  engine saves the model if it trained and releases the GPUs a few minutes later (`closed`). The hold is then
  returned and the run's tokens are charged. A new run of the same model may wait in `queued` until then.
- One training loop per RL run, driven one way: the `tinker` SDK is refused on a run used through `rl.connect` (and
  the other way round). Two `rl.connect` loops on one run are not told apart, and their steps would mix: start
  another RL run for another loop.
- `rl env` never prints your key (its line refers to `$NEXTRON_API_KEY`). `client.rl.env()` returns it for
  `os.environ`: never print or log that value.
- Learning rates are for full-parameter training: 1e-6 to 2e-6 for RL on a 27B model, about 10x below LoRA defaults.

## Settings

| `rl start` | Default | |
|---|---|---|
| `--model` | | the model to load |
| `--max-hours` | required | stops itself after this long; credits for it are held at the start |
| `--max-context` | 65536 | tokens: a prompt with its reply, and a training sequence; at most the model's ([Long context](#long-context)). 16384 with `--images`. Smaller leaves more memory for parallel sampling |
| `--max-grad-norm` | 1.0 | gradient clipping for every optimizer step |
| `--no-grad-clip` | clipping on | no gradient clipping (`grad_clip=False`). The optimizer then runs beside the backward pass and a step is about 2 s shorter; clipping is a guard against the rare very large gradient, so keep it on unless your runs are stable |
| `--idle-timeout` | 1800 | seconds without a sample or a step before it stops |
| `--from-job` | the base model | a finished training job or RL run of the model (`job_...`, `rl_...`), what an RL run saved under a name (`rl_.../<name>`, [Saves during a run](#saves-during-a-run)) or an uploaded checkpoint (`ckpt_...`): the run starts from the model it saved (training.md) |
| `--lora-rank` | all weights | train LoRA adapters of this rank instead of all weights. With it: `--lora-alpha` (64), `--lora-save` (`adapter` or `merged`; default: the model's `lora_save` in `models`), `--no-train-attn`, `--no-train-mlp` (the LoRA params of training.md). With the `tinker` SDK, create the training client with the same `rank` |

A LoRA run's learning rate: ten times what you would give all weights is the usual start (1e-5 where a full run takes
1e-6). On `muse-glimmer-30b` stay there or lower: its answers degraded within four steps at 1e-4 in our check, and held at
1e-5.

Per step, from your loop: Adam's `learning_rate`, `beta1`, `beta2`, `eps`, `weight_decay` and the loss
(`importance_sampling`, `ppo`, `cispo` with their clip thresholds). Through Tinker's API also: `cross_entropy`, `dro`
(`loss_fn_config={"beta": ...}`), `gspo`, a loss function of your own (`forward_backward_custom`; it runs in your
process), an advantage or a weight per token, and `grad_clip_norm` (in a run that clips gradients; 0 keeps the run's
`--max-grad-norm`). A custom-loss step first scores its sequences at the current weights: one more forward pass,
billed as one; so does a `gspo` step in a run that splits sequences over GPUs ([long context](#long-context)) or
with a `sequence_ratio_mask`.

### Long context

Multi-turn agents need it: a coding agent with tools fills 16K in 7-28 turns. A model's limit is `max_seq_len` of
its `interactive` method in `nextron-cloud models`:

| model | `--max-context` up to | one GPU a sequence up to |
|---|---|---|
| `qwen3.8-27b` | 262,144 | 65,536 |
| `gemma-4-26b-a4b` | 262,144 | 131,072 |
| `muse-glimmer-30b` | 131,072 | 65,536 |
| `qwen4-35b-a3b` | 1,048,576 | 131,072 |

```bash
nextron-cloud rl start --model qwen3.8-27b --max-hours 4 --max-context 131072 --yes
```

`max_context` is fixed for the run and decides how every step trains, so ask for the length you need, not the most:

- up to the one-GPU length of the table, a sequence trains on one GPU, as at 16K;
- above that, every step of the run splits its sequences over 2, 4 or 8 GPUs. The run's first training step compiles
  (2-6 minutes), and the run takes no images or videos: `--images` with such a length is refused.

Measured at each model's longest context (2026-12-09 and 12-10):

| | `qwen3.8-27b` 262K | `gemma-4-26b-a4b` 262K | `muse-glimmer-30b` 131K | `qwen4-35b-a3b` 1M |
|---|---|---|---|---|
| sampling one reply to a full-length prompt | 17 s | 13 s | 11 s | 71 s |
| the first training step (one full-length sequence) | 378 s | 371 s | 136 s | 150 s |
| a later step, on full-length sequences | 123 s (4) | 74 s (4) | 97 s (8) | 103 s (2) |
| `forward` on a full-length sequence (Tinker's API) | 17 s | 20 s | 11 s | 108 s |

At 65,536 on `qwen3.8-27b`: 16 samples of 65K at once in 30 s, training them 83 s. On `qwen4-35b-a3b` at 524,288:
one 524K prompt samples in 28 s, two such sequences train in 53 s.

## States and the trained model

`queued` (no GPUs yet; `waiting_for` says why: `your_runs` or `capacity`) -> `starting` (the model loads, 6-8 minutes, about 12 on `qwen4-35b-a3b`; not billed) -> `ready` -> `closing` -> `closed`, or
`failed`. `rl get` shows `usage`, its tokens so far by kind. A failed run is not charged.

The `tinker` SDK's paths name the run by the same id: `tinker://rl_.../weights/<name>`.

## Saves during a run

The run saves its model once, when it stops. To keep the weights at other moments, save them under a name with the
`tinker` SDK's `training_client.save_state("<name>")` between two steps: the call returns when they are written
(about 30-45 seconds on `qwen3.8-27b`, 60-80 on `qwen4-35b-a3b`; a few seconds in a run that trains LoRA adapters,
which also saves the optimizer's state), and the save is in storage a few minutes later.

```bash
nextron-cloud rl saves rl_...                          # name, step, state (uploading, ready), bytes, expires
nextron-cloud rl saves                                 # every save you still keep, across runs
nextron-cloud rl download-save rl_... best ./best      # the model is in ./best/model
nextron-cloud rl keep-save rl_... best --ttl-seconds 86400
nextron-cloud rl delete-save rl_... best
nextron-cloud rl start --model qwen3.8-27b --max-hours 2 --from-job rl_.../best --yes
```

In Python: `client.rl.saves(run_id)`, `save`, `download_save`, `keep_save`, `delete_save`.

- A save is kept 30 days after it was stored, or as long as `save_state(ttl_seconds=...)` or `keep-save` say when
  that is less. Saving a name again needs `overwrite=True`.
- A job or RL run starts from a save with `from_job="<run>/<name>"`, also while the run that saved it is still open.
  A save cannot be deleted while such a job or run is open.
- A run with `--lora-rank` started from a save of the same adapters (same rank, alpha and layers, saved as adapters)
  trains those adapters on; its `params` then show `lora_continues`. Otherwise the saved model is the starting point
  and new adapters, or all weights, are trained on it. The optimizer starts anew, except in a run that goes on
  from the adapters and is started with `--with-optimizer`: it takes the save's optimizer state too, and its first
  step continues the run that saved it.
- `service_client.create_training_client_from_state("tinker://rl_.../weights/<name>")` works in a run that was
  started from that save (`--from-job rl_.../<name>`), before it trains: a run loads weights when it starts.
  `create_training_client_from_state_with_optimizer` works in a run started with `--with-optimizer`, and only there.
- A sampling client on a saved path samples until the run trains its next step; after that it is refused, because
  a run samples its current weights only.

### Prompts with images and videos

The models whose `input` lists `image` (or `video`) take them in a run's prompts; [media.md](media.md) has the
models, the format and the limits. Start the run with `images=True` (`nextron-cloud rl start ... --images`) and write
an image or a video as a content part of a user message, as in a dataset:

```python
run = client.rl.start(model="qwen3.8-27b", max_hours=1, images=True)
...
with client.rl.connect(run.id) as live:
    live.add_images(paths)                 # once, before the loop: every image and MP4 file the prompts will use
    prompt = [{"role": "user", "content": [{"type": "image", "image": "charts/q3.png"},
                                           {"type": "text", "text": "What was revenue in Q3?"}]}]
    batch = live.sample([prompt], n=8, max_tokens=64)
```

- `add_images` takes image files and MP4 videos (a path ending in `.mp4` is sent as a video). The run must have a
  file before a prompt uses it: `add_images` uploads the files it lacks as one dataset, the server checks and decodes
  them, and the run fetches them, a minute or two (more for thousands). `sample` does the same for files it has not
  seen, so a loop that adds new ones every round waits every round: send the whole set first.
- Each upload is a dataset of the organisation (named `images of rl_...`, kind `images`), deleted once the run has
  ended. An uploaded dataset with images can be given to a run without a new upload:
  `POST /v1/training/sessions/{id}/images {"dataset_id": ...}`, then name its images `sha256:<hex>`.
- Images and videos count as tokens of the run's context (media.md), and are billed as the prompt tokens they are. Images are read at up to the run's `image_tokens` (`rl.start(image_tokens=2048)`, 512 by default), videos sampled by its video settings (`rl.start(video_fps=...)`).
- Not with images or videos: tools in the same prompt, and Tinker's API (`rl.connect` only).

When an RL run that trained at least one step stops, the model is saved and uploaded like a job's checkpoint. The
run's id works with the job commands: `nextron-cloud jobs wait-checkpoint rl_...`, `jobs download rl_...`,
`jobs logs rl_...`.

## What is not there yet

Either way: sampling from earlier weights, a second model in the same run. Through `rl.connect`: supervised steps (`cross_entropy`), per-token advantages, a sampling seed, top-k logprobs
and scoring text without training; Tinker's API has them. Through Tinker's API: `loss_fn=stable_reinforce` (pass
`importance_sampling` to cookbook recipes whose default it is) and logprobs of tokens you name
(`target_prompt_logprobs`; `topk_prompt_logprobs` gives a position's likeliest tokens). Unsupported calls fail with a
message that says so.
