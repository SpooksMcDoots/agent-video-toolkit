# Running models on your own GPU

Voiceover (Qwen3-TTS), image generation and editing (FLUX.2 klein 4B, Qwen-Image-Edit-2511), upscaling (Real-ESRGAN), music
(ACE-Step 1.5 XL turbo), video clips (LTX-2.3 distilled) and talking heads (SoulX-FlashHead) can run on this PC's
NVIDIA card instead of Modal or RunPod. No cloud account is needed, and prompts, scripts, pictures and recordings
stay on the PC.

| Tool | Local | Weights |
|---|---|---|
| `voiceover.py --provider qwen3`, `qwen3_tts.py` | yes | ~14GB |
| `flux2.py` | yes | ~17GB |
| `upscale.py` | yes | ~0.6GB |
| `music_gen.py` | yes, except `--extract` | ~22GB |
| `ltx2.py`, `ltx_extend.py`, `chain_video.py` | yes | ~56GB |
| `soulx.py` | yes | ~15GB |
| `image_edit.py` | yes | ~31GB |
| `video_job.py` | yes, using the voice, FLUX.2, LTX and music models above | |
| `sadtalker.py` | not yet, cloud only | |

`dewatermark.py` has its own older local mode: [optional-components.md](optional-components.md).

## Setup

Needs an NVIDIA card (developed on a 16GB RTX 4060 Ti), [uv](https://docs.astral.sh/uv/), Git and ffmpeg.
LTX and the Qwen image editor also need about 25GB of free RAM (developed on a PC with 64GB).

```bash
uv run tools/local_gpu.py setup               # everything
uv run tools/local_gpu.py setup qwen3_tts     # or one
uv run tools/local_gpu.py status
```

Setup can be re-run, and continues where it stopped. To choose where things go, set these in `.env` first:

| Variable | Default | Holds |
|---|---|---|
| `LOCAL_GPU_HF_HOME` | `HF_HOME` if set, else `LOCAL_GPU_HOME/huggingface` | Model weights. Use an SSD: `video_job.py` loads them in turn. It moves this toolkit's weights only, where `HF_HOME` moves every program's |
| `LOCAL_GPU_HOME` | `.local-gpu/` in this repo | Python environments, uv cache, logs, and the upscaling, LTX and Qwen weights. Use an SSD |
| `LOCAL_GPU_IDLE_MINUTES` | `10` | How long a loaded model waits for more work |
| `TOOLKIT_GPU` | `modal` | `local` makes this PC the default for the tools above |

## Use

```bash
uv run tools/voiceover.py --provider qwen3 --cloud local --speaker Ryan --script script.txt --output vo.mp3
uv run tools/flux2.py --cloud local --prompt "A lighthouse at dawn" --output lighthouse.png
uv run tools/upscale.py --cloud local --input lighthouse.png --output lighthouse_4x.png
uv run tools/music_gen.py --cloud local --prompt "Calm acoustic guitar, no vocals" --duration 60 --output bg.mp3
uv run tools/ltx2.py --cloud local --input lighthouse.png --prompt "Slow push in, waves rolling" --output clip.mp4
uv run tools/soulx.py --cloud local --image presenter.png --audio vo.mp3 --output talking.mp4
uv run tools/image_edit.py --cloud local --input photo.jpg --prompt "Make the jumper red" --output edited.png
```

With `TOOLKIT_GPU=local` in `.env`, leave `--cloud local` out. A local job that fails reports the error;
it is never retried on a cloud.

`video_job.py --cloud local` makes a whole captioned video this way:
[agent-video-jobs.md](agent-video-jobs.md#on-your-own-nvidia-card).

Measured on an RTX 4060 Ti 16GB, model already loaded: a 1920x1088 image or an edit takes about 22s, and
a short spoken line about 12s. Upscaling a 1920x1088 picture takes about 9s, 30 seconds of music about 7s,
and three minutes of music about 20s. The first call after a start or a switch adds 15 to 80 seconds of loading,
depending on whether Windows still has the weights in memory. Peak VRAM for the whole PC, desktop included,
was 12.8GB for images, 7.3GB for voice, 9.3GB for upscaling and 15.3GB for music. Music leaves the least room, so
close games first; a ten minute track still fitted.

## Video clips

Five seconds with sound, measured on the same card. A new prompt has to read a 24GB text encoder from the SSD;
another seed, or an extension with the same prompt, skips that.

| Clip | New prompt | Same prompt again | Peak VRAM |
|---|---|---|---|
| 768x512, 5s | about 2m15s | not measured | 10.1GB |
| 1024x576, 5s | about 2m30s | about 1m | 10.6GB |
| 1024x576, 8s | about 3m10s | not measured | 10.6GB |
| 1920x1088, 5s | not measured | about 4m | 12.0GB |

The first clip after a start takes about a minute longer.

This is not quite the cloud version. The endpoint runs the full LTX-2.3 with guidance, about 120 passes through a
44GB model. Here the distilled 8-bit model takes 11 passes on a fixed schedule, so `--steps`, `--quality` and
`--negative-prompt` do nothing, and the tool says so. The same seed gives a different clip than on Modal. The two
have not been compared side by side for quality.

While LTX is loaded about 20GB of RAM is in use, on top of the VRAM. `uv run tools/local_gpu.py stop` frees both.

## Image editing

`image_edit.py` runs Qwen-Image-Edit-2511, as the Modal endpoint does by default, from 8-bit files with the 8-step
Lightning distillation merged in. The same seed gives a different picture than on Modal. Measured on the same card,
output about one megapixel:

| Edit | Time | Peak VRAM |
|---|---|---|
| One picture | about 1m05s | 12.7GB |
| Three pictures combined | about 2m25s | 13.8GB |

The first edit after a start takes about 80 seconds longer. While the editor is loaded about 20GB of RAM is in use.

It runs without guidance, so `--guidance` and `--negative` do nothing, and the tool says so. Keep `--steps` at 8.
`flux2.py --input` edits in about 22 seconds: use it for quick changes, and this for ones that must keep a face
or combine pictures. Qwen-Image-2.1, the non-commercial option on Modal, has no local version.

## Talking heads

SoulX-FlashHead, with the model files and settings the Modal endpoint uses. Measured on the same card:

| Variant and size | Time per second of video | Peak VRAM |
|---|---|---|
| Lite 512x288 | 0.6s | 7.6GB |
| Pro 768x432 (the default) | 13s | 10.8GB |
| Pro 1280x720 | 55s | 14.9GB |

A server that has just done 1280x720 keeps more memory: a 768x432 take right after one peaked at 14.7GB.

Loading adds 20 to 40 seconds, and switching between Pro and Lite loads again. A minute of Pro at the default size is
about 13 minutes of work, so check the framing and the reading with `--model lite --width 512 --height 288` first.
Lite is visibly softer, so render finals with Pro.

`torch.compile` is off here, so a new size costs nothing extra. What [soulx.md](soulx.md) says about compile times
applies to Modal only.

Use a picture of yourself, of someone who agreed to it, or of nobody real.

## Licences

Qwen-Image-Edit-2511, its Lightning version and the 8-bit text encoder are published under Apache 2.0.

LTX-2.3 is under Lightricks' LTX-2 Community License, which sets conditions on commercial use by larger companies.
Its text encoder is Google's Gemma 3, under the Gemma Terms of Use. Setup takes it from Unsloth's copy, whose
weights have the same checksums as Google's, because Google's own repo needs an approved account.

## How it works

The first call starts a server on `127.0.0.1` that keeps the model loaded, so later calls skip the load. It stops
after ten idle minutes, or at once with `uv run tools/local_gpu.py stop`. Only one tool's server runs at a
time: switching tools unloads one model and loads the other, so do all of one kind of work, then the next.

The server runs the handler in `docker/modal-<tool>/app.py`, so both paths behave the same. `local/loaders.py`
holds the one difference, loading models in a way that fits 16GB. Upscaling works in tiles for the same reason,
LTX keeps its layers in RAM and sends them to the card one at a time, and the Qwen editor does so with the half
that does not fit (`local/fp8.py`).

Stem extraction needs ACE-Step's base model, which is not installed: `--extract` says so and stops.

Weights on a hard disk are read straight through before a model loads (`_read_ahead` in `local/loaders.py`). Without
that, the loader's scattered reads ran at 20MB/s, against 100 to 160MB/s.

If a call fails, look in `.local-gpu/logs/<tool>.log`, or `<tool>.previous.log` if the server has
restarted since. If it ran out of memory, close games and other GPU
programs, or ask for a smaller image.
