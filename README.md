# SoundStorm
A custom implementation inspired by Google Research: Efficient Parallel Audio Generation

This repository implements SoundStorm ([Borsos et al., 2023](https://arxiv.org/abs/2305.09636),
[samples](https://google-research.github.io/seanet/soundstorm/examples/)) from scratch with
PyTorch Lightning. The Conformer, multi-head attention, rotary position embeddings, the RVQ
masking scheme, and the confidence-based parallel decoder are all written from basic layers.

![alt text](docs/img/ui_train.png)

## How it works

```
audio file --(random crop, soundfile + torch resample)--> 24 kHz waveform
           --(frozen Mimi codec, on GPU)--> codebook 0 = semantic tokens (condition)
                                            codebooks 1..Q = acoustic tokens (targets)
           --> SoundStorm (sum of embeddings -> Conformer -> Q heads)
```

- **Training (paper Sec. 3.2):** sample a prompt length t, an RVQ level q and a cosine masking
  ratio. Mask level q at random after the prompt, and mask all finer levels. The loss is
  computed only on the masked tokens of level q.
- **Generation (paper Sec. 3.3):** fill the levels coarse-to-fine. Level 1 takes 16 MaskGIT
  iterations, every other level takes 1 greedy iteration.

Audio is cropped and tokenized every time a batch is drawn, so each epoch sees new windows.
No precomputed token files are used.

## Setup

```bash
uv venv --python 3.14 .venv
# Pick the CUDA index that matches your driver (cu134 shown here).
uv pip install --python .venv/Scripts/python.exe torch==2.15.0 --index-url https://download.pytorch.org/whl/cu134
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

The Mimi checkpoint (`kyutai/mimi`, CC-BY-4.0) is downloaded from Hugging Face on first use.
torchaudio is not used anywhere.

The optional text-to-speech stage lives in a git submodule with its own environment. See
[Text-to-speech (Kyutai TTS)](#text-to-speech-kyutai-tts).

## Training

Put audio files (`.wav` / `.flac` / `.ogg`, any sample rate, mono or stereo) under
`data/train` and `data/val`, then run:

```bash
python train.py fit -c configs/soundstorm_small.yaml   # proposed options, fits 6 GB
python train.py fit -c configs/soundstorm_paper.yaml   # paper settings (~350M)
```

Any value can be overridden on the command line, for example `--data.train_dir=/path/to/wavs`
or `--model.conv_norm=batch_norm`. Logs and checkpoints are written to `lightning_logs/`.

### Interrupting and resuming

Long runs don't need to finish in one go:

- `last.ckpt` is refreshed every `every_n_train_steps` (1000 for small, 2000 for paper), so a
  crash loses at most that many steps.
- **Ctrl+C** saves `checkpoints/interrupted.ckpt` before exiting (`utils/callbacks.py`).
- Resume with the same config. Weights, optimizer, LR schedule and the step counter are
  restored:

```bash
python train.py fit -c configs/soundstorm_small.yaml \
    --ckpt_path lightning_logs/version_0/checkpoints/interrupted.ckpt   # or last.ckpt
```

To train for longer, raise `trainer.max_steps` when you resume. The cosine schedule is computed
from `max_steps`.

## Generation

```bash
python generate.py --ckpt lightning_logs/version_0/checkpoints/last.ckpt \
    --input speech.wav --prompt speaker.wav --output outputs/generated.wav
```

`--input` provides the semantic tokens (the content). The optional `--prompt` provides the
voice and acoustic conditions. `--prompt_seconds N` (without `--prompt`) keeps the first N
seconds of the input as the prompt and continues from there.

## Web UI

![alt text](docs/img/ui_loss.png)

```bash
python web_ui/server.py            # opens http://127.0.0.1:7860
python web_ui/server.py --ckpt lightning_logs/version_0/checkpoints/last.ckpt --port 8000 --no-browser
```

The server uses only the Python standard library (`http.server`) plus the project's torch /
soundfile / Mimi inference code. The page is plain HTML, CSS and JavaScript.

- **Generate tab:** load a checkpoint, drop or record the input audio, and pick a voice prompt:
  none, another recording, or the start of the input. Then tune the steps, temperature, greedy
  last step and seed. Each result plays side by side with the Mimi resynthesis (the quality
  ceiling) and the input. Results are saved to `outputs/web_ui/<id>/`.
- **Tasks (Generate tab):** besides free input, the tab runs the two inference demos of the
  [paper's sample page](https://google-research.github.io/seanet/soundstorm/examples/).
  With **Use Google's sample audio**, the page's inputs are downloaded on first use (cached in
  `outputs/google_samples/`), and Google's outputs for the same example play next to ours for
  comparison only. They are never fed to the model.
  - **Dialogue Synthesis:** Google's voice prompt is the input. What is said comes from the
    content audio. Make it from the dialogue text with Kyutai TTS (see below), or record or drop
    your own audio.
  - **Unprompted / Prompted:** from Google's LibriSpeech original, N unprompted samples (one seed
    each, the model picks the voice) and one prompted sample that keeps the first seconds of the
    original as the voice prompt.
- **Train tab:** open a config from `configs/`, edit the YAML in place, validate it with the real
  LightningCLI (`--print_config`), save it (or save it under a new name), and start or stop
  `train.py fit`. The console output and loss/accuracy curves (from `metrics.csv`) update live.
  **Interrupt** works like Ctrl+C: it saves `interrupted.ckpt` and stops. **Force quit** kills
  the process right away. To continue, pick the run under **Runs**, optionally edit its config
  (for example `max_steps`), and press **Resume**.
  Each run keeps its exact config, logs and checkpoints in `outputs/train_runs/<id>/`.
- **Language:** English by default. Switch to 日本語 in the toolbar. Strings live in
  `web_ui/static/translations/<lang>.json`. To add a language, add a JSON file and list it in
  `LANGUAGES` in `i18n.js`.

## Text-to-speech (Kyutai TTS)

SoundStorm needs semantic tokens (Mimi codebook 0) for the content. The paper gets them from
text with SPEAR-TTS, which is not public. Here, text is spoken by
[Kyutai TTS](https://huggingface.co/kyutai/tts-1.6b-en_fr) (1.6B, English and French) and the
resulting audio is encoded with Mimi. Only its codebook 0 is used: SoundStorm replaces the TTS
voice with the voice prompt.

### Setup (once)

`moshi` pins `torch<2.10` and `huggingface-hub<1.0`, which conflict with the main environment,
so it gets its own venv `tts/.venv`. The `moshi` source is the `tts/moshi` git submodule
(kyutai-labs/moshi). Its dependencies are installed from its own pins and are not tracked in this
repository (`tts/.venv/` and `tts/uv.lock` are ignored).

```bash
git submodule update --init tts/moshi   # or clone with --recurse-submodules
cd tts && uv sync                       # Python 3.12 + torch CUDA (cu128) + moshi
```

The model is downloaded from Hugging Face on the first run. In bfloat16 it peaks at about 4 GB
of GPU memory, so it fits a 6 GB GPU. On Windows `torch.compile` is disabled
(`NO_TORCH_COMPILE=1`) because Triton is not available there.

### In the web UI

1. Start the UI and load a SoundStorm checkpoint in the sidebar.
2. In the Generate tab, choose the **Dialogue Synthesis** task.
3. Turn on **Use Google's sample audio** and pick an example. The voice prompt is filled with
   Google's `_prompt.mp3`, and the text box with the dialogue, one turn per line (editable).
4. Press **Text → content audio**. Kyutai TTS speaks the text and the result becomes the content
   audio. Speakers alternate at every line (two Expresso voices).
5. Press **Generate**. The result plays next to Google's two synthesized dialogues.

The TTS runs as a subprocess, so its GPU memory is released when it finishes. It cannot run
while training uses the GPU.

### From the command line

```bash
tts/.venv/Scripts/python tts/kyutai_tts.py \
    --text "Where did you go last summer? | I went to Greece, it was amazing." --out out.wav
```

- `|` separates the turns. Use `--text-file script.txt` to read the script from a file.
- `--voices VOICE_A,VOICE_B` changes the voices (names from
  [kyutai/tts-voices](https://huggingface.co/kyutai/tts-voices)).
- Also `--seed`, `--temp` (default 0.6) and `--cfg-coef` (default 2.0).

Use the WAV as the input audio of `generate.py` or of the free-input task.

## Paper vs. proposed options

| Config key                       | Paper        | Proposal                | Why the proposal                                             |
| -------------------------------- | ------------ | ----------------------- | ------------------------------------------------------------ |
| `model.conv_norm`                | `batch_norm` | `layer_norm`            | BatchNorm statistics also see padded frames                  |
| `model.ensure_masked_token`      | `false`      | `true`                  | An example with no masked token gives no training signal     |
| `data.min_duration`              | `0.0`        | `1.0`                   | Very short crops carry little information                    |
| `generate.py --greedy_last_step` | on (default) | `--no-greedy_last_step` | Paper default; the flag lets you sample at the last step too |

Differences forced by the codec: the paper uses SoundStream (50 Hz, Q=12, 1024 codes) and
w2v-BERT semantic tokens (25 Hz, duplicated to 50 Hz). Neither is public. Mimi provides both
semantic and acoustic tokens at 12.5 Hz with 2048 codes, so no duplication is needed.

## Layout

```
train.py                 LightningCLI entry point
generate.py              command-line inference
web_ui/                  browser UI: server.py, trainer_process.py, static/ (html, css, js, translations)
configs/                 YAML configs
models/                  rotary.py, attention.py, conformer.py, embedding.py,
                         masking.py, decoding.py, soundstorm.py, scheduler.py,
                         lightning_module.py
dataloaders/             dataset.py, collate.py, datamodule.py
utils/                   audio.py (soundfile I/O), resample.py (sinc resampler), codec.py (Mimi)
tts/                     kyutai_tts.py (text -> speech), pyproject.toml (own venv), moshi/ (submodule)
tests/                   pytest unit tests
```

## Tests

```bash
python -m pytest tests
```
