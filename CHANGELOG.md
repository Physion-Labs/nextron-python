# Changelog

<!-- towncrier release notes start -->

## [0.2.0] - 2026-12-17

### Serverless inference

- Call `client.chat.completions.create` or `client.inference.serverless` with a base model
  (`model`) or a trained checkpoint (`job_id`). The first request starts inference automatically.
  Use `stream=True` for incremental replies. See the [chat examples](skills/nextron-cloud/references/inference.md).
- The SDK can queue your first prompt while the model loads on supported servers. If you manage
  runs yourself, `client.inference.start(..., serverless=True)` requests the same fast startup profile.
- Calls on one client share a run when the model or job, `max_hours` and `idle_timeout` match.
  Each new run reserves balance and bills for tokens. Defaults are 120 seconds idle and one hour
  per run. Closing the client requests a stop only for runs the chat helper started.

### Checkpoint exports

- Copy a checkpoint to Hugging Face or S3 with `jobs.export_checkpoint_huggingface` or
  `jobs.export_checkpoint_s3`. Track the transfer with `jobs.checkpoint_exports` or
  `jobs.wait_checkpoint_export`. The CLI equivalents are `jobs export-checkpoint`,
  `jobs checkpoint-exports` and `jobs wait-checkpoint-export`. The existing `jobs.export`
  still saves the job record. See the [export guide](skills/nextron-cloud/references/checkpoints.md).

### Training and model metadata

- Inspect `ModelInfo.long_context` for restrictions on long samples and method defaults for
  learning rates. The default learning rate is `1e-4` for LoRA and `1e-5` for full training.
- The [training guide](skills/nextron-cloud/references/training.md) explains how to target attention
  or MLP layers with `train_attn` and `train_mlp` on supported models.
- The [managed GRPO guide](skills/nextron-cloud/references/rl.md) covers `lr_scheduler_type`,
  `warmup_ratio`, `weight_decay` and `max_grad_norm`.
- Use `jobs.billing(id)` to check the cost of [inference](skills/nextron-cloud/references/inference.md)
  and [RL runs](skills/nextron-cloud/references/serverless-rl.md).

## 0.1.6

- `inference.wait` checks the run every 0.5 seconds instead of 2.

## 0.1.5

- `inference.wait` checks the run every 2 seconds instead of 15, so it returns as soon as the run is ready.

## 0.1.4

- 0.1.3 with a test fixed for Python 3.14; 0.1.3 itself was not published to PyPI.

## 0.1.3

- An RL run takes `image_tokens` (512, 1024 or 2048 on the Qwen models) like a job: `rl.start(images=True,
  image_tokens=2048)`, CLI `rl start --images --image-tokens 2048`. A model trained by SFT at 2,048 then starts RL at
  the same image detail.
- An image or video a JSONL file names must be inside the file's folder: a relative path without `..`, not an
  absolute path or a network share. `datasets prepare` links or copies a file from outside its output folder into
  its `media/` folder.
- The CLI writes control characters it gets from the server (in names, states and log lines) as `\uXXXX`, and
  `rl env` quotes the URL it prints.
- A malformed API key is refused without being printed. A plain-http `base_url` on this computer no longer goes
  through `HTTP_PROXY`.
- A dataset's image or video must be a regular file (a named pipe or a device is refused, not read) and is read up to
  its size limit only; a link to a file outside the JSONL file's folder is refused. A file named many times is read
  once per check, upload or `prepare`. The check stops reading files once a dataset has more different images and
  videos than it may hold.
- A line nested too deeply, Ai2 `function_calls` nested too deeply, and an RL row with fields of two formats are
  reported as bad lines instead of stopping the check. Hermes tags and many tool calls in one sample are read in
  linear time.
- `rl.connect` and `inference.connect` take `media_root`: image and video paths in prompts are relative to it (default
  the working directory) and must stay inside it. `add_images` still takes any path.
- Files the SDK writes (`datasets prepare`, `write_jsonl`, checkpoint downloads, `jobs.export`, `LiveRun` logs) are
  readable by you only (0600) and never written through a link or a file put in their place: each is written under a
  temporary name and then renamed. A failed `prepare` or `write_jsonl` leaves earlier files as they were, and a row
  with a lone surrogate is a skipped row. A checkpoint file is downloaded as `.<name>.partial`, never past its
  size, and gets its name once its sha256 matches.
- A storage transfer that fails raises `StorageError` (a `NexTronError`) with the status only; the CLI no longer
  prints a traceback holding the signed URL. Request logs that httpx writes at INFO show signed storage URLs without
  their query.
- A request whose path has a `.` or `..` segment, `#`, `\` or an encoded slash or dot is refused before it is sent,
  so an id cannot point a call (a `delete`, say) at another kind of resource.
- `examples/compare_outputs.py` reads each server's key from its own environment variable (`FT_API_KEY`,
  `BASE_API_KEY`; `--ft-key-env`, `--base-key-env`) instead of `--api-key`, so the baseline server never gets the
  fine-tuned server's key. It takes https URLs, or http to this computer without `HTTP_PROXY`; reads only the
  `--limit` rows it needs; and writes `--out` readable by you only, replacing a link there instead of writing through it.
- The setup in the guide, the README and the scripts reads the key with `read -rs` instead of a command line that
  shell history keeps.

## 0.1.2

- An RL run saves its weights under a name and keeps them: `rl.saves`, `rl.save`, `rl.download_save`, `rl.keep_save`,
  `rl.delete_save` (CLI `rl saves`, `rl download-save`, `rl keep-save`, `rl delete-save`); Tinker's
  `save_state` / `save_weights` do the same from the training client.
- A run starts from a save: `rl.start(from_job="<run>/<name>")`, a LoRA run trains the same adapters on, and
  `with_optimizer=True` (`--with-optimizer`) brings Adam's state too.
- An inference run serves an RL run's model or a save: `inference.start(job_id="<run>/<name>")`.
- Qwen4-35B-A3B LoRA jobs and RL runs save the adapters alone, like the other models in the list.

## 0.1.1

- Added `nexcloud` aliases alongside `nextron-cloud` (100% backward-compatible):
  - `from nexcloud import NexCloud, NexCloudError` (same client as `from nextron_cloud import NexTron, NexTronError`).
  - `nexcloud` CLI command (same CLI as `nextron-cloud`).
  - `NEXCLOUD_API_KEY` and `NEXCLOUD_BASE_URL` environment variables (falling back to `NEXTRON_API_KEY` / `NEXTRON_BASE_URL`).
- Updated cookbook links to `Physion-Labs/nexcloud-cookbook`.

## 0.1.0

- First stable `0.1.0` release: install directly with `pip install nextron-cloud` or `uv pip install nextron-cloud`
  (no `--prerelease=allow` / `--pre` required).
- Includes all managed training (full, LoRA, DPO, RFT/GRPO), Serverless RL, inference, checkpoint upload/download
  (full weights and PEFT LoRA adapters), CLI, and agent guide features from `0.1.0rc1`–`0.1.0rc61`.
- Added LoRA fields (`lora_rank`, `lora_alpha`, `lora_dropout`, `lora_save`, `train_attn`, `train_mlp`, `train_vision`,
  `train_unembed`, `train_norm`, `train_experts`, `freeze_aligner`) to the `TrainingParams` `TypedDict`.

## 0.1.0rc61

- `checkpoints.upload` now supports PEFT LoRA adapter directories (`adapter_config.json` + `adapter_model.safetensors`,
  float32/bfloat16/float16) in addition to full-model weights.
- Guide: LoRA `lora_rank` up to 512 (`lora_alpha` up to 2048), and new LoRA parameters `train_vision` (vision encoder
  adapters on image models), `train_unembed` / `train_norm` (full-parameter `modules_to_save`), and `train_experts`
  (packed per-expert adapters on MoE models).

## 0.1.0rc60

- Serverless RL and RFT can train LoRA adapters instead of all weights: `rl.start(lora_rank=...)` and
  `rl start --lora-rank` (with `--lora-alpha`, `--lora-save`, `--no-train-attn`, `--no-train-mlp`); an RFT job takes
  `--param lora_rank=...`.
- An RL run's default `max_context` is 65,536 (16,384 with `--images`).
- Guide: through Tinker's API an RL run takes an advantage or a weight per token, `loss_fn` `dro` and `gspo`, custom
  losses that run in your process (`forward_backward_custom`), `grad_clip_norm` per step, a sampling `seed`, top-k
  logprobs and `prompt_logprobs_last_n`.

## 0.1.0rc59

- Guide and `rl start --help`: an RL run takes `--max-context` up to 262,144 on `qwen3.8-27b` and `gemma-4-26b-a4b`,
  131,072 on `muse-glimmer-30b` and 1,048,576 on `qwen4-35b-a3b` (a model's limit is `max_seq_len` of its `interactive`
  method), with what a long run costs in time; a multi-turn run of
  `qwen3.8-27b` has its repeated prompt tokens counted as `cached_prefill`.

## 0.1.0rc58

- Guide: uploading a checkpoint to train from is open to every organisation; an RFT job's estimate holds the most it
  could use at the model's token prices (no separate RFT price).

## 0.1.0rc57

- Guide: images and videos are open to every organisation (they were opened one by one).

## 0.1.0rc56

- A run is `queued` until it has its GPUs, and `waiting_for` says why it waits: `your_runs` (your organisation's own
  jobs and runs hold all it may use at once) or `capacity`. `inference wait` prints it.
- `image_tokens` (512, 1024 or 2048) on a full or LoRA job of the Qwen models: the most tokens an image takes. An
  uploaded image is stored at up to 2.1 million pixels (was 1.6), so a 1920 x 1080 screenshot keeps its size.
- Guide: an inference run's model loads in 3 to 5 minutes (was about 8); an organisation has two inference runs at
  once; an adapter's upload does not wait behind other jobs' uploads.

## 0.1.0rc55

- `rl start` and `inference start` without `--yes` print the token prices and the hold (`credits`, `balance`, `enough`):
  no price per GPU-hour. `RLEstimate` has `token_prices`; `price_per_gpu_hour`, `gpus` and `price_per_hour` are gone from
  it, from a model's methods and from a run.

## 0.1.0rc54

- Guide: an RL or inference run is billed by its tokens in every page (some still said by time); what a
  `qwen4-35b-a3b` RL run measures (load time, `kl_sample_train`, no cached prompt tokens, its tokenizer with the
  `tinker` SDK); an organisation's jobs hold at most 2 GPU nodes at once; per-GPU row lengths come from
  `max_tokens_per_gpu`. A `muse-glimmer-30b` RL reply has its reasoning apart (`Sample.reasoning`).

## 0.1.0rc53

- RFT, Serverless RL and inference are billed by tokens at four prices (prompt, cached prompt, generated, trained):
  `token_prices` on a model's methods, `usage` on a run, `token_prices` and `usage_charged` in `jobs.billing`; `rl start`
  and `inference start` print the token prices. The guide no longer names a price per GPU-hour.

## 0.1.0rc52

- Guide: `qwen4-35b-a3b` trains on samples with tool calls, and its checkpoint is in the layout of Qwen's release.

## 0.1.0rc51

- Guide: `qwen4-35b-a3b` (full, LoRA, DPO, RFT, Serverless RL, inference; images and videos) and its 1M-token id
  `qwen4-35b-a3b-1m`: its chat layout in training, thinking and `reasoning_effort` in inference, start-up, save and
  upload times.

## 0.1.0rc50

- Guide: a validation set can have images and videos when the training set has images, and Nemotron-3-Super-120B and
  the 256K models take a validation set (`validation_set` in `client.models()`).

## 0.1.0rc49

- `inference.start(model=...)` and `inference start --model`: an inference run of a base model, with no training job
  (to measure it before training). `inference.estimate` takes `model` too.

## 0.1.0rc48

- Guide: http-api.md says what the API returns in six places it had wrong or left out: `layout` is required, `estimate`
  answers a refused request with `valid: false`, the shapes of `events` and of Hugging Face `splits`, an error's body,
  and that keys and billing answer the console only.

## 0.1.0rc47

- Guide and CLI help: Qwen3.8-Flash-Next (`qwen3.8-next-180b` and its 256K id) is no longer offered; its mentions are
  gone from training.md, checkpoints.md, media.md, dpo.md and serverless-rl.md.

## 0.1.0rc46

- Guide: LoRA checkpoints are the adapters alone by default on most LoRA models (`lora_save`, training.md and
  checkpoints.md); inference and `from_job` take them. Gradient clipping at 1.0 is the default on more models. A failed
  job's idempotency key starts a new job. `ModelInfo` methods carry `lora_save`.

## 0.1.0rc45

- `support.create / list / get / reply / close` and `nextron-cloud support`: ask NexCloud for help from code, optionally
  about a run; replies come in the request's thread and by email.

## 0.1.0rc44

- `params["truncation_side"]`: `"right"` keeps a long sample's first `max_seq_len` tokens instead of its last
  (`full` and `lora`; `models` lists the values each method takes in `truncation_sides`).

## 0.1.0rc43

- `jobs.resume(job_id)` and `nextron-cloud jobs resume`: a new job that goes on from the last step a failed job saved
  (`Job.resumable_step`), with that job's own request. `models` lists `resume` for the models whose jobs save while
  they train.

## 0.1.0rc42

- Docs: `kimi-k3.1-pro` trains LoRA (64 H100s, samples up to 32K); its checkpoint is the LoRA adapters alone.

## 0.1.0rc41

- The default base URL is `https://nexcloud.physionlabs.ai`, the console's new address. The older
  `https://nextron.physionlabs.ai` keeps serving the API, so earlier versions and a set `NEXTRON_BASE_URL` still work.

## 0.1.0rc40

- Docs: tools in RFT prompts and DPO pairs in rl.md and dpo.md; data.md no longer says a Serverless RL run's prompts
  take no tools (they do, in `live.sample`).

## 0.1.0rc39

- RFT prompts and DPO pairs may have `tools`: the prompt may end with a tool's result, a DPO reply may be tool calls.
  The local check refused such samples before.

## 0.1.0rc38

- Fix: a dataset with tool calls could not be read (`datasets.upload`, `get` and `list` raised a validation error):
  `Dataset.tools` is the number of samples with tool calls, as the service returns it.

## 0.1.0rc37

- Docs: `from_job` also takes an RL run (`rl_...`), so a job or an RL run can start from the model an earlier RL run
  saved. No code change: any version sends the id as given.

## 0.1.0rc36

- `client.checkpoints.upload(directory, model=...)` and `nextron-cloud checkpoints upload|list|delete`: upload a
  model's weights (`.safetensors`) and start jobs from them with `from_job=ckpt_...`. Opened per organisation.

## 0.1.0rc35

- Guide: `from_job` takes a job for as long as its checkpoint is stored (30 days), not only the 7 days its model
  stays on the cluster.

## 0.1.0rc34

- `from_job`: a job (`params`) or an RL run (`rl.start(from_job=...)`, `rl start --from-job`) starts from the model a
  finished training job saved, instead of the base model.

## 0.1.0rc33

- Guide: `freeze_aligner` (`--param freeze_aligner=false`) also trains the projector between the vision tower and the
  language model on the models that train on images (`full` and `lora`; the default keeps it frozen).

## 0.1.0rc32

- A dataset file can be up to 10 GB (was 5 GB).

## 0.1.0rc31

- `Dataset.estimated`: a file over 50 MB is ready with token counts from a sample; a model's first job measures every
  sample before it starts.

## 0.1.0rc30

- `jobs.wait_checkpoint` raises when the checkpoint was deleted before its upload, instead of waiting on.
- Guide: a run's own `images of ...` dataset is deleted once the run has ended.

## 0.1.0rc29

- Guide: an inference run serves its model's training length (65,536; 131,072 on `muse-glimmer-30b`), not 16K.

## 0.1.0rc28

- `datasets.upload_images(paths)` checks an evaluation set's images and videos before an inference or RL run starts;
  `live.add_images(paths, dataset_id=...)` gives them to the run without another upload (inference.md).
- `ModelInfo.tools` and `Dataset.videos` / `tools` / `converted_from` are typed fields.
- Guide: the small Qwen models (`qwen3.5-4b`, `qwen3.5-9b`, `qwen3.5-9b-base`, `qwen3.6-35b-a3b`,
  `qwen3.5-35b-a3b-base`) in media.md, their time and checkpoint sizes, image prompts on inference runs, and the
  inference context limit for videos.

## 0.1.0rc27

- Tool calls in chat datasets, in OpenAI's format (`tools`, assistant `tool_calls`, `tool` messages). Ai2/Dolci,
  ShareGPT (`function_call` / `observation`) and Hermes (`<tool_call>`) rows are converted to it; `nextron-cloud
  models` shows which models take tools (data.md, "Tool calls").

## 0.1.0rc26

- Training settings: `max_grad_norm` (0 = no clipping), `adam_beta1`, `adam_beta2`, `adam_epsilon`, `tokens_per_gpu`,
  `gradient_accumulation_steps`, and for LoRA `lora_rank`, `lora_alpha`, `lora_dropout` (training.md).
  `client.models()` shows each method's `defaults` and `max_tokens_per_gpu`.
- Guide: a full HTTP API reference (`nextron-cloud guide http-api`): every endpoint, field and setting.

## 0.1.0rc25

- Media guide: hosted Qwen and Gemma video settings and verified evaluation results.

## 0.1.0rc24

- Hosted inference supports reusable media uploads with `images=True` and `live.add_images`.

## 0.1.0rc23

- Guide: images and videos have their own page (`nextron-cloud guide media`): models, format, limits, how each video
  setting samples frames, tokens and cost, converting with ffmpeg, an end-to-end example, and serving a video model
  with the frames it trained on. Videos in Serverless RL prompts are 1 to 60 seconds (not 10 minutes).
- `jobs.estimate` returns `video`: the video settings the job would train with.
- Guide: shorter cost section in training.md; repeated sentences removed.

## 0.1.0rc22

- Guide: Gemma-4-26B-A4B jobs take `video_max_frames` 1 to 256 and `video_frame_tokens` 70, 140 or 280 (at most
  20,480 tokens a video); its RL runs keep 32 x 70.

## 0.1.0rc21

- Video settings: `video_fps`, `video_max_frames` and `video_frame_tokens` on jobs (`--param`) and RL runs
  (`rl.start`, `rl start --video-fps / --video-max-frames / --video-frame-tokens`) on the Qwen models; the guide lists the
  choices (Gemma at its defaults for now).
  Videos are 1 to 60 seconds, cleaned at up to 16 frames a second.

## 0.1.0rc20

- Guide: Qwen3.8-27B packs about 128K tokens per GPU a step by default; the long-context ids have no LoRA; DPO's
  default learning rate is the model's (`methods["dpo"].learning_rate`); `rl start --images` in the CLI reference.

## 0.1.0rc19

- `nextron-cloud rl start --images`: a run whose prompts hold images and videos, from the command line.
- Guide: videos are opened per organisation apart from images; a dataset with videos an organisation cannot use ends
  `invalid` with "videos are not open to this organisation yet".

## 0.1.0rc18

- Serverless RL runs with images: `rl.start(..., images=True)`; a prompt's user message may hold image and video
  parts with local paths, which `sample` sends to the run first (`live.add_images` sends a set ahead of the loop).
- Videos (MP4) in datasets and Serverless RL prompts: `{"type": "video", "video": "clip.mp4"}` in a user message, up to
  4 a sample, checked locally from the MP4 boxes, packed into the upload as images are; `CheckResult.videos` counts
  them and `live.add_images` takes `.mp4` files.
- RFT datasets (prompts with an answer) may hold images and videos in their user messages, as chat samples do.
- The long-context model ids of Qwen3.8-27B, Gemma-4-26B-A4B and Qwen3.8-Next-180B take datasets with images and
  videos (guide).

## 0.1.0rc17

- Guide: LoRA is on every model but `kimi-k3.1-pro`, and the larger models train it on fewer GPUs than a full
  fine-tune.

## 0.1.0rc16

- The product is called NexCloud: the guides, the CLI's help and the docstrings say so. The package, the
  `nextron-cloud` command, `NEXTRON_API_KEY` and the `NexTron` client keep their names.

## 0.1.0rc15

- `datasets prepare` with column options leaves out and counts a row that lacks one of the named columns (it kept the
  row without that part of the prompt) and a row that is not an object (it stopped with a traceback).
- An RL or preference sample whose prompt (its last user message) is empty or only whitespace does not pass
  `datasets check`, as on the server.
- In a file with images, `datasets check` refuses `<image>`, `<video>` or `<audio>` written in any message, the system
  prompt and every sample format, as the trainer reads them all; it checked only the text of user messages.
- `datasets check` holds a file with images to a bundle's limits (its samples without the images up to 5 GB, with them
  up to 20 GB, at most 200,000 different images); it refused such a file over 5 GB, data URIs included.
- `datasets prepare` reads each image and leaves out a row whose image cannot be used, and in a file with images a row
  without images that has a media tag in its text; `write_jsonl` raises on both. They passed and the check failed later.

## 0.1.0rc14

- `jobs.wait_checkpoint` and `jobs.events(until="checkpoint")` end for an RL run that trained no step and so saved no
  checkpoint (`wait_checkpoint` raises `NexTronError`); they waited without end.
- `live.sample` refuses a single prompt given without its list (a string was sampled once per character, a list of
  chat messages was sent as prompts the run could not read), and `n` above 1 at `temperature=0`, before sending.
- `train` on `inference.connect(...)` raises `NexTronError` saying an inference run does not train; it was a 404.
- `datasets upload` sends a file without images as it is; it first packed a copy of it into a temporary tar.
- `datasets prepare` refuses `--prompt-column` without `--response-column` or `--answer-column` (and the reverse), and
  both of those together; it ignored the extra option. A row that lacks a column is left out and counted, not a `KeyError`.
- `datasets prepare` writes image paths that are found from an `--out-dir` reached through a symlink (`/tmp` on macOS).
- `TrainingParams.max_seq_len` takes 1048576 (`kimi-k3.1-pro-1m`); `guide --help` lists every topic.
- Guide serverless-rl: the `tinker` SDK ends its session, and so the run, only at the end of a
  `with tinker.ServiceClient()` block or on `close()`; a script that just returns is billed 3 more minutes.
- `datasets check`, `datasets prepare` and `write_jsonl` take a sample whose text holds `<image>`, `<video>` or
  `<audio>` when the file has no images, as the server does; they refused it. In a file with images the line is
  still an error.
- Guide dpo: Qwen3.8-Flash-Next 180B needs the model's own replies.
- `jobs.billing` reads the bill of an RL or inference run (`price_per_hour`, `seconds_charged`); it raised a
  validation error for a run billed by time.
- A live call's `timeout` also ends a poll whose answer stalls (the request waited out the client's own 60 s).
- `datasets upload` and `datasets import` exit 1 when the server's check finds the dataset invalid; it is still printed.
- `rl start` and `inference start` refuse `--max-hours` and the other numbers at or below zero before asking a price.
- A file that is missing or cannot be read is printed as `{"error": ...}` with exit code 1, not as a traceback.
- Guide inference: the OpenAI example installs `openai` and imports `os`.

## 0.1.0rc13

- A live call's `timeout` also ends its wait through an API outage (the two-minute outage wait ignored it).
- `rl start` and `inference start` without `--yes` say when the model has no such runs, instead of printing an
  empty price and "rerun with --yes".

## 0.1.0rc12

- `datasets prepare` and `write_jsonl` keep samples with images (they were left out with "images go in the user
  messages"); `prepare` rewrites image paths for its output folder.
- `datasets check` reads each image's header as the server does: a file that is not a complete JPEG or PNG, has over
  36 million pixels, or one side over 200 times the other is reported before upload.

## 0.1.0rc11

- Datasets with images: a user message of a `messages` sample can carry JPEG or PNG images as content parts
  (`{"type": "image", "image": "photos/cat.jpg"}`, a path relative to the JSONL file or a base64 `data:` URI; OpenAI's
  `image_url` part is read the same way). `datasets check` reads every image, `datasets upload` sends the samples and
  the image files in one upload, and `Dataset.images` is their number. Qwen3.8-27B and Gemma-4-26B-A4B train on them
  (SFT, full-parameter or LoRA), for organisations images are opened to. Guide: `references/data.md`, "Images".

## 0.1.0rc10

- A `timeout` runs for its whole length: `wait` calls no longer give up one poll interval early (at once when the
  timeout was shorter than the interval), and a live `sample` or `train` poll is no longer than the time left.

## 0.1.0rc9

- Preference training (DPO): `train_type="dpo"` with `beta`, on a dataset of preference pairs (`kind="preference"`):
  `{"messages" | "prompt", "chosen", "rejected"}` or two conversations that differ only in their last reply.
  `data.py` checks and converts them like the server. `nextron-cloud guide dpo`.
- Guides: managed GRPO is reinforcement fine-tuning (RFT).

## 0.1.0rc8

- Inference guide: `stream=True` streams the answer as it is generated (no 100 s limit while it streams); a call
  without it must finish in about 90 seconds.

## 0.1.0rc7

- `LiveRun` keeps calling through a 500 while the API restarts (it repeated only 502-504), so an RL loop survives a
  deploy of the service.
- Inference: a sample keeps a reasoning model's reasoning apart (`Sample.reasoning`, Muse-Glimmer).

## 0.1.0rc6

- Inference: `client.inference` and `nextron-cloud inference start|wait|url|stop|list|get` serve the model of a
  training job that succeeded in the last 7 days, on the GPUs that trained it, billed by time. Call it with
  `client.inference.connect(id).sample(...)` (a batch of prompts in one call) or any OpenAI client
  (`client.inference.openai_base_url(id)`, your NexTron key). `nextron-cloud guide inference`.
- Serverless RL: `qwen3.8-next-180b` (two nodes); the load-time texts say about 20 minutes for it.

## 0.1.0rc5

- Serverless RL: `rl start --no-grad-clip` (`client.rl.start(grad_clip=False)`) starts a run without gradient clipping.

## 0.1.0rc4

- Serverless RL: `client.rl` and `nextron-cloud rl start|wait|env|stop|list|get|metrics|rollouts`: an RL run is a
  loaded model your own loop samples from and trains. `client.rl.connect(id)` drives one with NexTron's own
  calls (`sample` a batch of chat prompts, `train` on a reward per reply or per conversation); it also serves Tinker's
  API for the `tinker` SDK and tinker-cookbook. Every training call returns its record (reward statistics, the time
  split into sampling, training and waiting for your code, how full the trainer's rows were), and
  `rl.metrics(id)` lists them; `rl.rollouts(id)` shows what the model wrote in a call (its best and worst group).
  `nextron-cloud guide serverless-rl`.
- Your own reward for a managed GRPO job (client side only; the service does not take `reward="remote"` yet):
  `jobs.serve_rewards` (CLI `jobs serve-rewards FILE.py:FUNCTION`), `jobs.rollouts`, `jobs.score`; RL samples keep an
  optional `metadata` value for it.

## 0.1.0rc3

- The README's agent prompt covers reinforcement learning: when replies can be checked against known answers it
  weighs GRPO, plans a 2-3 round first run, and reports the reward per round.
- Reinforcement learning: `train_type="grpo"` with the `reward`, `num_generations`, `max_completion_length` and
  `temperature` params; RL samples (prompt + answer) in `check_file`, `write_jsonl` and `datasets prepare --answer-column`;
  `Dataset.kind`; per-round GRPO metrics. Guide: `nextron-cloud guide rl`.

## 0.1.0rc2

- The README's agent prompt asks what you need instead of leaving brackets to fill, and links the source.
- The local format check accepts lines up to 32 MB, as the server now does.
- `datasets list --sample --table --model M`: sample datasets with tokens, longest sample and samples over the
  model's `max_seq_len`. The agent prompt asks whether to use a sample dataset or your own data.
- CLI output of a job includes `done` and `checkpoint_ready`.
- Guide: plan with the steps `estimate` returns, budgets against estimates, `engine_debug_log`, where to get
  `compare_outputs.py`.

## 0.1.0rc1

First release candidate.

- `NexTron` client: `me`, `models`, `layouts`; datasets (upload with a local format check, Hugging Face import,
  wait, download link, delete); jobs (estimate with the server's checks, create with name and tags, wait, progress,
  events, logs, metrics, billing, cancel, checkpoint download with sha256 checks, export).
- Data helpers: `to_messages`, `write_jsonl`, `check_file`, `prepare_file` for messages, ShareGPT, Alpaca, Dolly,
  OpenOrca, prompt/completion, question/answer, problem/solution and input/output rows.
- Experiments: `sweep` (one job per combination, repeat-safe) and `report`.
- `nextron-cloud` CLI, JSON output; `nextron-cloud guide` prints the agent guide shipped in the package.
