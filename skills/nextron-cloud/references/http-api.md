# HTTP API reference

Everything the SDK and CLI do goes through this API; use it directly from any language. The SDK calls are in
[api.md](api.md); the meaning of each setting is in training.md, data.md, media.md, rl.md, dpo.md, serverless-rl.md and
inference.md.

## Basics

- Base URL: `https://nexcloud.physionlabs.ai`. Every path below starts with `/v1`.
- Authentication: `Authorization: Bearer nk_live_...` (an API key from the console's **API keys** page; a key belongs to
  one organisation).
- Requests and responses are JSON. Money is in **US cents**, times are **Unix seconds**, sizes are **bytes**.
- Errors: a 4xx or 5xx status with a JSON body whose `detail` says what to change; most also have a short `error`
  code (`{"error": "invalid_api_key", "detail": ...}`). 401 a missing or wrong key,
  402 not enough balance, 403 not open to your organisation, 404 not found (or not yours), 409 the resource is busy (a
  dataset in use, a checkpoint still uploading), 410 gone (expired), 422 a request the server refuses (bad value, a
  setting the model does not take; the message names it), 429 a limit (10 open jobs, 50 datasets) or too many requests in a
  minute.
- Retries: reads, `POST /v1/training/jobs` with an `Idempotency-Key` header, and cancels are safe to retry on
  connection errors and 429 / 502 / 503 / 504. The same `Idempotency-Key` with the same body returns the same job;
  once that job has failed, the key starts a new one (held and charged like any job).

## Account

| call | returns |
|---|---|
| `GET /v1/me` | `org` (`id`, `name`, `role`, `credits`: balance), `orgs` (every organisation of a signed-in user), `billing` (`prices`: `{model: {method: cents per million tokens}}`, `checkout`, `min_cents`, `max_cents`) |
| `GET /v1/models` | every model a job can train, live (below) |
| `GET /v1/layouts` | every GPU setup: `id`, `name`, `nodes`, `gpus`, `models`, `tokens_per_s` (per GPU, per model), `available`, `queued`, `coming_soon` |
| `GET /v1/billing/usage` | this month's charges by day: `month_start`, `days` (`[{day, credits}]`), `held` (credits held for running jobs). A signed-in console session only: 403 with an API key |
| `GET /v1/billing/ledger` | every balance change (top-ups, grants, charges). Console session only, as above |

`GET /v1/models` returns, per model: `id`, `name`, `maker`, `params`, `active_params`, `architecture`, `input` (`text`,
and `image` / `video` on the models that take them), `tools` (whether it trains on tool calls), `batch_size` (whether `params.batch_size` is taken),
`validation_set`, `long_context` (null, or what a job may use once its longest sample, after `max_seq_len`, is over
`samples_over` tokens: `methods`, `layouts`, `batch_size`, `max_tokens_per_gpu`, `validation_set`), `layouts`
(`{id: {gpus, tokens_per_s_per_gpu, available, queued}}`) and `methods`:

| method | fields |
|---|---|
| `full`, `lora` | `max_seq_len`, `layouts`, `price_per_mtok`, `learning_rate` (what a job trains with unless it sets one), `defaults` (the optimizer and step settings a job trains with unless it sets them: `max_grad_norm` (0 = no clipping), `adam_beta1`, `adam_beta2`, `adam_epsilon`, and for `lora` `lora_rank`, `lora_alpha`, `lora_dropout`), for `lora` `lora_save` (`adapter` or `merged`, what a job saves unless it sets it), `max_tokens_per_gpu` (the largest `tokens_per_gpu`; null where the model trains with its tuned step) |
| `dpo` | as above; `learning_rate` is the model's own |
| `grpo` | `max_seq_len` (prompt + completion), `max_prompt_len`, `max_completion_length`, `rewards`, `defaults` (as above: `max_grad_norm`, `adam_beta1`, `adam_beta2`, `adam_epsilon`) |
| `grpo`, `interactive` (Serverless RL), `inference` | also `token_prices`: US cents per million tokens by kind (`prefill`, `cached_prefill`, `sample`, `train`) |
| `interactive` (Serverless RL), `inference` | `max_seq_len` (a prompt and its reply), `layouts` |

## Datasets

| call | does |
|---|---|
| `POST /v1/datasets` `{"name", "bytes", "images": false}` | reserves an upload. Returns the dataset (`state: "uploading"`) with `upload_url` and `upload_headers` (one `PUT` of the file), or `part_urls` for a large file (multipart, then `complete`). `images: true` means the upload is a bundle (a tar of the samples and their image and video files, as the SDK writes it) |
| `POST /v1/datasets/{id}/complete` | after the upload: the server's check starts (`checking`, then `ready` or `invalid`) |
| `GET /v1/datasets`, `GET /v1/datasets/{id}` | your datasets and the sample datasets: `id`, `name`, `state`, `samples`, `est_tokens`, `too_long`, `tokens` (`{model: {total, max, over: {max_seq_len: count}}}`), `estimated` (data.md), `errors`, `kind` (`chat`, `rl`, `preference`, `images`), `images`, `videos`, `tools`, `sample`, `validation`, `source`, `converted_from` |
| `DELETE /v1/datasets/{id}` | 409 while an unfinished job uses it |
| `GET /v1/datasets/{id}/download` | a one-hour link to the file as training reads it |
| `GET /v1/datasets/{id}/plan?model=&layout=&max_seq_len=&batch_size=&tokens_per_gpu=&gradient_accumulation_steps=&train_type=` | the batch a job would train with: `layout`, `gpus`, `batch` (samples a step), `pack_len`, `tokens_per_gpu`, `micro_steps`, `steps_per_epoch`, `min_batch`, `efficient`, `fits`; 409 for an `estimated` dataset before the model's first job |
| `POST /v1/datasets/huggingface/splits` `{"url", "hf_token"?}` | `{"repo", "splits": [{"config", "split", "rows", "bytes"}]}` |
| `POST /v1/datasets/huggingface` `{"url", "config", "split", "name"?, "hf_token"?}` | imports one split (`importing`, then `checking`) |

The file format is in data.md, images and videos in media.md. Limits: 50 datasets, 10 GB a file, 20 GB a bundle.

## Training jobs

`POST /v1/training/estimate` and `POST /v1/training/plan` take the same body as `POST /v1/training/jobs` and start
nothing: `estimate` returns the price (`tokens`, `price_per_mtok`, `credits` held, `balance`, `enough`, `metered`,
`params`, `steps`, `truncated_samples`, `warnings`, `video`); `plan` returns the checks only (`params`, `steps`,
`truncated_samples`, `warnings`). For a request `jobs` would refuse, `plan` answers 422 and `estimate` answers 200
with `valid: false` and the reason in `error` (a sentence, or a list naming each wrong field); the SDK raises
`APIError` 422 for both.

`POST /v1/training/jobs` (header `Idempotency-Key` optional):

| field | |
|---|---|
| `model` | a model id from `GET /v1/models` |
| `dataset_id` | a `ready` dataset of the method's kind |
| `layout` | required: a GPU setup id, or `"auto"`: the smallest free one that trains the model (a larger setup picked by hand costs 5% more per size step) |
| `params` | the training settings, below |
| `wandb` | optional `{"api_key", "project", "entity"?, "run_name"?}`: also log to your Weights & Biases (the key is stored encrypted, never returned) |
| `name`, `tags` | your label (up to 200 characters) and up to 20 tags of `A-Z a-z 0-9 _ . : = / + -` |

### `params`

All optional. "Model's" means the model's template: `GET /v1/models` shows it under `methods[...].defaults`.

| key | default | allowed | method |
|---|---|---|---|
| `train_type` | `"full"` | `full`, `lora`, `grpo`, `dpo` | |
| `learning_rate` | 1e-5 (lora 1e-4, grpo 1e-6, dpo the model's) | > 0, up to 1e-3 | all |
| `num_train_epochs` | 1 | 1-20 | full, lora, dpo |
| `max_steps` | | 1-100,000; with epochs, whichever comes first; required for grpo (rounds) | all |
| `lr_scheduler_type` | `"cosine"` (grpo `"constant"`) | `cosine`, `linear`, `constant`; `constant` has no warmup | all |
| `warmup_ratio` | 0.03 (grpo 0) | 0-0.5; grpo: `warmup_ratio` x `max_steps` rounds, rounded down, and needs `linear` or `cosine` | all |
| `weight_decay` | 0.1 (grpo 0) | 0-1 | all |
| `max_seq_len` | the method's longest | 32768, 65536, 131072, 262144, 1048576, up to the method's | full, lora |
| `seed` | 42 | 0 to 2^31-1 | all |
| `max_grad_norm` | model's | 0 (no clipping) to 1e6 | all |
| `adam_beta1`, `adam_beta2` | model's (0.9, 0.999 unless the model sets them) | 0 to < 1 | all |
| `adam_epsilon` | model's (1e-8) | > 0, up to 1e-3 | all |
| `batch_size` | each GPU packs `max_tokens_per_gpu` tokens | samples a step (grpo: prompts a round, up to 256), multiple of 8 and of the GPUs, 8-8,192; where `batch_size` is true in `/v1/models` | full, lora, grpo |
| `tokens_per_gpu` | model's (`max_tokens_per_gpu`) | each GPU's packed row a micro-step: 8,192 up to `max_tokens_per_gpu`, at least the dataset's longest sample; not with `batch_size` | full, lora, dpo (where `max_tokens_per_gpu` is set) |
| `gradient_accumulation_steps` | 1 | 1-64 micro-steps an optimizer step; not with `batch_size` (which is split into micro-steps itself) | full, lora, dpo (as above) |
| `lora_rank` | 32 | 1-512 | lora |
| `lora_alpha` | 64 | 1-2048 | lora |
| `lora_dropout` | model's | 0-0.5 | lora |
| `lora_save` | model's | `adapter` (peft adapters alone) or `merged` (the full model) | lora |
| `train_attn`, `train_mlp` | true | false: no LoRA adapters on the attention / the MLP layers (Tinker's flags; not both false); on `qwen3.5-4b`, `qwen3.5-9b`, `qwen3.5-9b-base`, `qwen3.8-27b`, `muse-glimmer-30b` | lora |
| `train_vision` | false | `true` adds LoRA adapters to the vision encoder's linear layers; on models whose `input` lists `image` | lora |
| `train_unembed` | false | `true` trains `embed_tokens` and `lm_head` as full parameters alongside LoRA (`modules_to_save`) | lora |
| `train_norm` | false | `true` trains layer-norm weights as full parameters alongside LoRA (`modules_to_save`) | lora |
| `train_experts` | false | `true` adds packed per-expert LoRA adapters to routed MoE experts; on MoE models | lora |
| `freeze_aligner` | true | false also trains the projector between the vision tower and the language model, in full; on the models whose `input` lists `image` | full, lora |
| `from_job` | | a finished training job or RL run of the same model, or an uploaded checkpoint (`ckpt_...`): start from its model (training.md) | all |
| `resume_from` | | a failed job of yours with a `resumable_step`: go on from that step; every other field of the request must equal that job's (training.md) | full, lora |
| `val_dataset_id` | | a ready dataset of at most 5,000 samples; one with images or videos only when the training dataset has images (media.md) | full, lora |
| `eval_steps` | about 10 evaluations | steps between validation passes | full, lora |
| `video_fps`, `video_max_frames`, `video_frame_tokens` | the model's | media.md | full, lora, grpo |
| `image_tokens` | 512 | 512, 1024 or 2048 on the Qwen models that take it (media.md) | full, lora, RL runs |
| `reward` | | `boxed`, `exact`; required | grpo |
| `num_generations` | 8 | 2-16 | grpo |
| `max_completion_length` | 8192 | 256-8192 | grpo |
| `temperature` | 1.0 | > 0, up to 2 | grpo |
| `beta` | 0.1 | > 0, up to 1 | dpo |
| `engine_debug_log` | false | also log the engine's setup | all |

A step trains `gpus x tokens_per_gpu x gradient_accumulation_steps` tokens (rows are packed with whole samples, so a
little less), or `batch_size` samples. A setting a method does not take, or a value the model does not allow, is
refused with the reason.

### Reading a job

| call | returns |
|---|---|
| `GET /v1/training/jobs` | your organisation's jobs, newest first |
| `GET /v1/training/jobs/{id}` | `id`, `name`, `tags`, `state` (`queued`, `submitting`, `pending`, `running`, `succeeded`, `failed`, `cancelled`), `model`, `layout`, `dataset_id`, `params`, `metrics`, `checkpoint`, `error`, `done`, `checkpoint_ready`, `timeline`, `notices`, `tokens_trained`, `config` |
| `GET /v1/training/jobs/{id}/progress` | `phase`, `jobs_ahead`, `training` (step, ETA), `checkpoint` (stage, bytes), `timeline`, `last_activity`, `idle_seconds` |
| `GET /v1/training/jobs/{id}/events?after=&limit=` | `{events: [{seq, ts, type, data}], next_cursor}`: `job.state`, `training.step`, `training.validation`, `checkpoint.stage`, ...; poll with `after` = the last `seq` |
| `GET /v1/training/jobs/{id}/metrics` | per step: `step`, `total_steps`, `loss`, `val_loss`, `lr`, `step_time_s`, `tokens_per_s_per_gpu`, `tokens_per_s_total`, `samples`, `real_tokens`, `trained_tokens`, `padding_tokens`, `ts` (grpo adds the reward fields) |
| `GET /v1/training/jobs/{id}/logs?cursor=&limit=` | `{lines: [{seq, ts, line}], next_cursor}`; pass `next_cursor` back as `cursor` |
| `GET /v1/training/jobs/{id}/billing` | also for an RL or inference run (`rl_...`, `inf_...`): `billing` (`held`, `settled`, `released`, `not_metered`), `held_credits`, `charged_credits`, `price_per_mtok`, `tokens_charged`, `settled_at`; a run billed by tokens has `token_prices`, and `usage_charged` once it is charged; one billed by time has `price_per_hour` and `seconds_charged`. While a run holds, the answer has `price_per_hour` (the hold's rate), `seconds_charged` null and `token_prices` |
| `POST /v1/training/jobs/{id}/cancel` | queued: cancelled now; running: stops soon, no checkpoint; charged for the tokens trained |
| `POST /v1/checkpoints` `{"model", "name", "files": [{"name", "bytes"}]}` | starts the upload of a model's weights (`.safetensors` files, plus `adapter_config.json` for a PEFT LoRA adapter): `id`, `part_bytes`. 403 until open to the organisation |
| `POST /v1/checkpoints/{id}/parts` `{"name", "parts": [1, 2, ...]}` | `urls`: one to `PUT` each of those parts of the file to (`part_bytes` each, the last one shorter), good for 30 minutes |
| `POST /v1/checkpoints/{id}/complete` | joins the parts and checks the tensors against the model: `state` `ready`, or `invalid` with `errors` |
| `GET /v1/checkpoints[/{id}]`, `DELETE /v1/checkpoints/{id}` | uploaded checkpoints; one is kept 30 days after its upload (`expires`) |
| `GET /v1/training/jobs/{id}/checkpoint` | `step`, `bytes`, `expires`, `files` (`name`, `bytes`, `sha256`, `url`: a 24-hour link). 409 while uploading, 410 after 30 days |
| `GET /v1/training/jobs/{id}/manifest`, `.../export`, `.../trace`, `.../telemetry` | the sha256 manifest, the job record as a zip, a per-rank Chrome trace, GPU and host utilisation |
| `GET /v1/training/jobs/{id}/rollouts`, `POST .../rollouts/{batch_id}/scores` `{"scores": [...]}` | remote-reward grpo: the batch waiting for scores, and its scores (rl.md) |
| `POST /v1/training/jobs/{id}/exports` `{"target": "huggingface", "repo", "token", "private"}` or `{"target": "s3", "bucket", "prefix", "region", "endpoint_url", "access_key_id", "secret_access_key"}` | starts copying the checkpoint there (201): `id`, `state` `queued`, `target` without the credentials. 409 once the checkpoint is gone, 429 while this checkpoint's export or the organisation's limit of exports runs |
| `GET /v1/training/jobs/{id}/exports` | every export of the job, oldest first: `id`, `state` (`queued`, `copying`, `done`, `failed`), `target`, `bytes_done`, `bytes_total`, `files` (`name`, `bytes`, `sha256`), `error` |

## Serverless RL runs

| call | does |
|---|---|
| `POST /v1/training/sessions/estimate` `{"model", "max_hours"}` | `credits` held for `max_hours` (returned when the run stops; it pays for its tokens), `balance`, `enough` |
| `POST /v1/training/sessions` | starts a run: `model`, `max_hours` (required), `max_context` (2,048 to `max_seq_len` of the model's `interactive` method; 65,536 if unset, or the model's limit if lower; 16,384 with `images`), `max_grad_norm`, `grad_clip`, `idle_timeout` (60-14,400 s), `lora_rank` (LoRA adapters instead of all weights; with it `lora_alpha`, `lora_save`, `train_attn`, `train_mlp`), `images`, `video_fps` / `video_max_frames` / `video_frame_tokens`, `image_tokens` (with `images`), `name`, `tags` |
| `GET /v1/training/sessions`, `GET /v1/training/sessions/{id}` | `id`, `state` (`queued`, `starting`, `ready`, `closing`, `closed`, `failed`), `model`, `params`, `ready`, `token_prices`, `usage` (its tokens so far by kind), `close_requested`, `checkpoint`, `error`, `images` |
| `POST /v1/training/sessions/{id}/close` | the run stops; the model is saved if it trained a step |
| `POST /v1/training/sessions/{id}/images` `{"dataset_id"}` | gives a run started with `images` a dataset's images and videos (named `sha256:<hex>` in prompts) |
| `GET /v1/training/sessions/{id}/rollouts?step=` | the best and worst group of a training call |
| `/v1/training/sessions/{id}/nextron/v1/...` | the run's own calls: `sample`, `batches/{id}`, `train`, `steps/{id}`, `info`, `heartbeat`, `images/missing`, `finish` (serverless-rl.md) |
| `/v1/training/sessions/{id}/tinker/...` | Tinker's HTTP API, for the `tinker` SDK |

## Inference runs

| call | does |
|---|---|
| `POST /v1/inference/estimate` `{"job_id" or "model", "max_hours"}` | the price, as for an RL run |
| `POST /v1/inference` `{"job_id" or "model", "max_hours", "idle_timeout"?, "images"?, "name"?, "tags"?}` | serves a job's model (a job that succeeded in the last 7 days), or a base model with inference in its `methods` |
| `GET /v1/inference`, `GET /v1/inference/{id}`, `POST /v1/inference/{id}/stop` | as for RL runs |
| `POST /v1/inference/{id}/images` `{"dataset_id"}` | images and videos for a run started with `images` |
| `/v1/inference/{id}/v1/chat/completions`, `.../v1/completions`, `.../v1/models` | OpenAI's API: the base URL is `/v1/inference/{id}/v1`, the key your NexCloud key |
| `/v1/inference/{id}/nextron/v1/...` | `sample` and `batches/{id}` for a whole batch of prompts |

## Support requests

| call | does |
|---|---|
| `POST /v1/support` `{"subject", "body", "run_id"?}` | opens a request (`run_id`: a job, RL or inference run); at most 10 a day per organisation |
| `GET /v1/support`, `GET /v1/support/{id}` | your organisation's requests; one with its `messages` |
| `POST /v1/support/{id}/messages` `{"body"}`, `POST /v1/support/{id}/close` | write in the thread (a closed request opens again); close it |

`status` is `open` (NexCloud's turn), `answered` (yours) or `closed`. NexCloud's replies also go by email to whoever
opened the request (for an API key, the person who made it).

## API keys

For a signed-in console session only: an API key gets 403 (`api_key_not_allowed`).

| call | does |
|---|---|
| `GET /v1/keys` | your organisation's keys (never the secret) |
| `POST /v1/keys` `{"name"}` | a new key; its secret is returned once. Organisation owners only |
| `DELETE /v1/keys/{id}` | revokes a key |
