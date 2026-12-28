"""How each model is loaded on a 16GB desktop card that also drives the screen.

make_runner() returns payload -> result, calling the Modal class's own generate().
"""
import gc
import mmap
import os
import sys
import types
from pathlib import Path

APPS = {
    "qwen3_tts": ("modal-qwen3-tts", "Qwen3TTS"),
    "flux2": ("modal-flux2", "Flux2"),
    "upscale": ("modal-upscale", "Upscaler"),
    "music_gen": ("modal-music-gen", "MusicGen"),
    "ltx2": ("modal-ltx2", "LTX2"),
    "soulx": ("modal-soulx", "SoulXFlashHead"),
    "image_edit": ("modal-image-edit", "ImageEditor"),
}


def make_runner(tool, module, cls):
    return {"qwen3_tts": _qwen3_tts, "flux2": _flux2,
            "upscale": _upscale, "music_gen": _music_gen, "ltx2": _ltx2, "soulx": _soulx,
            "image_edit": _image_edit}[tool](module, cls)


def _weights(repo, index="config.json"):
    """The folder setup downloaded. Given a repo name, some loaders still query the Hub.

    Found through one file, because snapshot_download refuses a folder that lacks the
    files setup skips.
    """
    from huggingface_hub import hf_hub_download

    return str(Path(hf_hub_download(repo, index, local_files_only=True)).parent)


def _read_ahead(*folders):
    """Read weights straight through once, so that loading finds them in Windows' or Linux's file cache.

    Loaders map the files and touch them in small pieces, several at a time. On a hard disk that ran at
    20MB/s, against 100 to 160MB/s for this, and 20GB of music model took over a quarter of an hour.
    Files that are cached already pass in a few seconds.
    """
    files = [f for folder in folders for f in sorted(Path(folder).rglob("*.safetensors"))]
    try:
        import psutil

        if sum(f.stat().st_size for f in files) > psutil.virtual_memory().available * 0.8:
            return  # it would push itself out again
    except ImportError:
        pass
    buffer = bytearray(16 << 20)
    for file in files:
        with open(file, "rb", buffering=0) as f:
            while f.readinto(buffer):
                pass


def _qwen3_tts(module, cls):
    """The app keeps up to three 1.7B models loaded. Keep only the one in use."""
    repos = {"custom_voice": "CustomVoice", "clone": "Base", "voice_design": "VoiceDesign"}

    class Local(cls):
        def __init__(self):
            self._mode = self._model = None

        def _get(self, mode):
            if self._mode != mode:
                import torch
                from qwen_tts import Qwen3TTSModel

                self._mode = self._model = None
                gc.collect()
                torch.cuda.empty_cache()
                print(f"Loading {repos[mode]}...", flush=True)
                weights = _weights(f"Qwen/Qwen3-TTS-12Hz-1.7B-{repos[mode]}")
                _read_ahead(weights)
                self._model = Qwen3TTSModel.from_pretrained(
                    weights,
                    device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
                self._mode = mode
            return self._model

        custom_voice_model = property(lambda self: self._get("custom_voice"))
        base_model = property(lambda self: self._get("clone"))

        def _get_voice_design(self):
            return self._get("voice_design")

    return Local().generate


def _flux2(module, cls):
    """Text encoder (8GB) and transformer (8GB) take turns on the GPU; the rest waits in RAM."""
    app = cls()

    def run(payload):
        if not hasattr(app, "pipeline"):
            import torch
            from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline

            print(f"Loading {module.MODEL_ID}...", flush=True)
            weights = _weights(module.MODEL_ID, "model_index.json")
            _read_ahead(weights)
            vae = AutoencoderKLFlux2.from_pretrained(_weights(module.VAE_ID), torch_dtype=torch.bfloat16)
            pipeline = Flux2KleinPipeline.from_pretrained(
                weights, vae=vae, torch_dtype=torch.bfloat16)
            pipeline.enable_model_cpu_offload()
            app.pipeline = pipeline
        return app.generate(payload)

    return run


def _upscale(module, cls):
    """Real-ESRGAN in tiles: the app upscales in one piece, which a 1080p picture is too big for."""
    weights = Path(os.environ["LOCAL_GPU_HOME"]) / "weights" / "upscale"
    os.chdir(weights)  # gfpgan reads its face models from ./gfpgan/weights, or downloads them there

    class Local(cls):
        def __init__(self):
            self._upscalers = {}

        def _get_upscaler(self, model="general", scale=4, face_enhance=False):
            key = (model, scale, face_enhance)
            if key not in self._upscalers:
                self._upscalers[key] = self._face(model, scale) if face_enhance else self._plain(model)
            return self._upscalers[key]

        def _plain(self, model):
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
            from realesrgan.archs.srvgg_arch import SRVGGNetCompact

            if model == "photo":  # a different network from the other two
                net = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32,
                                      upscale=4, act_type="prelu")
            else:
                net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_grow_ch=32, scale=4,
                              num_block=6 if model == "anime" else 23)
            return RealESRGANer(scale=4, model_path=str(weights / f"{model}.pth"), model=net,
                                tile=512, tile_pad=10, pre_pad=0, half=True, gpu_id=0)

        def _face(self, model, scale):
            from gfpgan import GFPGANer

            return GFPGANer(model_path=str(weights / "GFPGANv1.3.pth"), upscale=scale, arch="clean",
                            channel_multiplier=2, bg_upsampler=self._get_upscaler(model, scale))

    return Local().upscale


def _music_gen(module, cls):
    """ACE-Step XL turbo: the 10GB transformer stays on the GPU, the VAE and text encoder visit."""
    project = Path(os.environ["HF_HOME"]) / "ace-step"
    os.environ["ACESTEP_PROJECT_ROOT"] = str(project)
    app = cls()

    def run(payload):
        if payload.get("task_type") == "extract":
            return {"error": "Stem extraction needs ACE-Step's base model; the turbo model installed here "
                             "cannot do it."}
        if not hasattr(app, "dit_handler"):
            from acestep.handler import AceStepHandler

            handler = AceStepHandler()
            # Its own check also wants 8.5GB of models that are never loaded, and downloads them.
            handler._ensure_models_present = lambda **_: None
            _read_ahead(*(project / "checkpoints" / name
                          for name in (module.DIT_CONFIG, "vae", "Qwen3-Embedding-0.6B")))
            status, ok = handler.initialize_service(
                project_root=str(project), config_path=module.DIT_CONFIG, device="cuda", offload_to_cpu=True)
            if not ok:
                return {"error": f"ACE-Step init failed: {status}"}
            app.dit_handler = handler
        return app.generate(payload)

    return run


def remember(encode, seen, keep=8):
    """Reuse the last few prompts' encodings: another seed, or an extension, skips a minute of loading."""
    def cached(prompts, **options):
        if options.get("enhance_first_prompt"):
            return encode(prompts, **options)
        key = tuple(prompts)  # the other options, such as the picture, only steer the enhancer
        if key not in seen:
            seen[key] = encode(prompts, **options)
            if len(seen) > keep:
                del seen[next(iter(seen))]
        return seen[key]

    return cached


def _ltx2(module, cls):
    """LTX-2.3 distilled in 8-bit: its layers wait in RAM (about 20GB) and visit the GPU one by one.

    The app's pipeline takes about 120 passes through a 44GB model. This takes 11 through a
    25GB one, on a fixed schedule without guidance, so steps and the negative prompt do nothing.
    """
    weights = Path(os.environ["LOCAL_GPU_HOME"]) / "weights" / "ltx2"
    module.LORA_DIR = str(weights / "loras")
    encoded = {}

    class Local(cls):
        def __init__(self):
            self.pipeline = None
            self._current_style_lora = None

        def _build_pipeline(self, style_lora):
            import torch
            from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps, buffers
            from ltx_core.loader.placement import NO_RETENTION, Placement
            from ltx_core.loader.registry import ModelRegistry
            from ltx_core.loader.units import PatchedUnitSpec, StreamedUnit
            from ltx_core.quantization.fp8_scaled_mm import build_policy
            from ltx_pipelines.distilled import DistilledPipeline
            from ltx_pipelines.utils import args
            from ltx_pipelines.utils.blocks import PromptEncoder
            from ltx_pipelines.utils.model_paths import ModelPaths
            from ltx_pipelines.utils.types import ImageConditioningInput, OffloadMode

            if os.name == "nt":  # LTX-2 allocates its RAM buffers with flags only Unix has
                buffers.mmap = types.SimpleNamespace(
                    MAP_PRIVATE=0, MAP_ANONYMOUS=0, mmap=lambda fd, size, flags: mmap.mmap(fd, size))
            # The app calls this with the arguments its older LTX-2 pin takes.
            args.ImageConditioningInput = ImageConditioningInput.at

            class KeepLayersInRam:
                """Otherwise both stages of every clip read the 20GB from disk again."""

                def placement(self, spec):
                    streamed = isinstance(spec, PatchedUnitSpec) and isinstance(spec.clean.unit, StreamedUnit)
                    return Placement(torch.device("cpu"), pin_memory=True) if streamed else NO_RETENTION

            # Frees the previous layers before loading a second set.
            self.pipeline = self._current_style_lora = None
            gc.collect()
            loras = []
            if style_lora:
                meta = module.AVAILABLE_LORAS[style_lora]
                loras = [LoraPathStrengthAndSDOps(str(weights / "loras" / style_lora / meta["filename"]),
                                                  meta["strength"], LTXV_LORA_COMFY_RENAMING_MAP)]
            checkpoint = str(weights / "ltx-2.3-22b-distilled-fp8.safetensors")
            paths = ModelPaths.from_monolith(checkpoint, str(weights / "gemma3"))
            pipeline = DistilledPipeline(
                paths, str(weights / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"), loras,
                quantization=build_policy(checkpoint), offload_mode=OffloadMode.CPU,
                registry=ModelRegistry(placement_policy=KeepLayersInRam()))
            # Runs once per prompt, so its 24GB goes from disk to GPU without a stay in RAM.
            pipeline.prompt_encoder = remember(PromptEncoder(
                paths, pipeline.dtype, pipeline.device, offload_mode=OffloadMode.DISK), encoded)
            self.pipeline, self._current_style_lora = pipeline, style_lora

        def _render_23(self, prompt, seed, height, width, num_frames, fps, images, output_path, **_):
            import torch
            from ltx_pipelines.utils.media_io import encode_video

            with torch.inference_mode():  # covers encode_video, which decodes as it goes
                result = self.pipeline(prompt=prompt, seed=seed, height=height, width=width,
                                       num_frames=num_frames, frame_rate=float(fps), images=images)
                encode_video(video=result.video, fps=fps, audio=result.audio, output_path=output_path,
                             video_chunks_number=None)
            return result.num_frames

    app = Local()

    def run(payload):
        if app.pipeline is None and payload.get("lora") is None:
            app._build_pipeline(None)
        return app.generate(payload)

    return run


def _decode_alone(pipeline, from_pixels=800_000):
    """Decoding a chunk takes 13GB at 1280x720. Beside the transformer that spills into RAM, 4x slower."""
    decode = pipeline.vae.decode

    def decode_alone(latent):
        import torch

        if latent.shape[-1] * latent.shape[-2] * 64 < from_pixels:
            return decode(latent)
        # Emptied caches too: what PyTorch keeps for reuse also counts as taken.
        pipeline.model.to("cpu")
        torch.cuda.empty_cache()
        try:
            return decode(latent)
        finally:
            torch.cuda.empty_cache()
            pipeline.model.to(pipeline.device)

    pipeline.vae.decode = decode_alone


def _soulx(module, cls):
    """SoulX-FlashHead: Pro or Lite, whichever was asked for last. The app keeps both loaded."""
    source = Path(os.environ["LOCAL_GPU_HOME"]) / "src" / "soulx"
    module.APP_DIR = str(source)
    module.MODELS_DIR = str(Path(os.environ["HF_HOME"]) / "soulx")
    # torch.compile takes minutes per picture size, and needs a C++ compiler on Windows.
    os.environ["SOULX_COMPILE"] = "0"
    sys.path.insert(0, str(source))
    os.chdir(source)  # flash_head opens its settings by relative path

    class Local(cls):
        def __init__(self):
            self.pipeline = self.lite = self.load_error = None
            self.use_compile = False
            self._infer_overrides = {}

        def _not_ready(self, model_type="pro"):
            if (self.lite if model_type == "lite" else self.pipeline) is None:
                import torch

                self.pipeline = self.lite = None
                gc.collect()
                torch.cuda.empty_cache()
                if model_type == "lite":
                    self._load_lite()
                else:
                    self._load()
                    _decode_alone(self.pipeline)

    app = Local()

    def run(payload):
        result = app.generate_web(payload)
        if str(result.get("error", "")).startswith("CUDA OOM"):  # the app suggests a bigger cloud GPU
            result["error"] = "Out of GPU memory. Use a smaller --size, or close games and other GPU programs."
        return result

    return run


def _image_edit(module, cls):
    """Qwen-Image-Edit-2511 in 8-bit. Its 20GB transformer waits in RAM; the text encoder is read per edit.

    The transformer has the 8-step Lightning distillation merged in, which runs without guidance:
    a negative prompt would switch guidance on, and spoil the picture.
    """
    weights = Path(os.environ["LOCAL_GPU_HOME"]) / "weights" / "image_edit"
    app = cls()

    def build():
        import math

        import torch
        from accelerate import init_empty_weights
        from diffusers import (AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler,
                               QwenImageEditPlusPipeline, QwenImageTransformer2DModel)
        from fp8 import Shelf, Streamed, fill
        from transformers import AutoConfig, AutoProcessor, AutoTokenizer, Qwen2_5_VLForConditionalGeneration

        base = weights / "base"
        print(f"Loading {module.MODEL_ID} (8-bit)...", flush=True)
        with init_empty_weights():
            transformer = QwenImageTransformer2DModel.from_config(
                QwenImageTransformer2DModel.load_config(base / "transformer"))
            encoder = Qwen2_5_VLForConditionalGeneration._from_config(
                AutoConfig.from_pretrained(base / "text_encoder"))
        encoder.lm_head = torch.nn.Identity()  # only its hidden states are used

        layers = [Shelf() for _ in transformer.transformer_blocks]
        rest, words = Shelf(), Shelf(in_ram=False)
        fill(transformer, weights / "qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_8steps_v1.0.safetensors",
             "weight_scale",
             lambda name: layers[int(name.split(".")[1])] if name.startswith("transformer_blocks.") else rest)

        def rename(name):  # the file has the layout of older transformers releases
            for old, new in (("model.", "model.language_model."), ("visual.", "model.visual.")):
                if name.startswith(old):
                    return new + name[len(old):]
            return name

        fill(encoder, weights / "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "scale_weight",
             lambda name: None if name.startswith("lm_head") else words, rename)
        streamed = Streamed(transformer.transformer_blocks, layers, spare_gb=5)

        class Pipeline(QwenImageEditPlusPipeline):
            _execution_device = torch.device("cuda")

            def encode_prompt(self, *args, **kwargs):
                words.load()
                try:
                    return super().encode_prompt(*args, **kwargs)
                finally:
                    words.unload()
                    torch.cuda.empty_cache()

            def prepare_latents(self, *args, **kwargs):  # the last step before the transformer starts
                latents = super().prepare_latents(*args, **kwargs)
                rest.load()
                streamed.load()
                return latents

            def _unpack_latents(self, *args):  # the first step after it
                streamed.unload()
                return super()._unpack_latents(*args)

        # The noise schedule Lightning was distilled for.
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            base / "scheduler", base_shift=math.log(3), max_shift=math.log(3), shift_terminal=None)
        return Pipeline(
            scheduler=scheduler, transformer=transformer, text_encoder=encoder,
            vae=AutoencoderKLQwenImage.from_pretrained(base / "vae", torch_dtype=torch.bfloat16).to("cuda"),
            tokenizer=AutoTokenizer.from_pretrained(base / "tokenizer"),
            processor=AutoProcessor.from_pretrained(base / "processor")), streamed

    def run(payload):
        if not hasattr(app, "pipeline"):
            app.pipeline, app.streamed = build()
        try:
            return app.edit({k: v for k, v in payload.items() if k != "negative_prompt"})
        finally:
            app.streamed.unload()  # also after an error halfway

    return run
