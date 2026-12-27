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
}


def make_runner(tool, module, cls):
    return {"qwen3_tts": _qwen3_tts, "flux2": _flux2,
            "upscale": _upscale, "music_gen": _music_gen, "ltx2": _ltx2, "soulx": _soulx}[tool](module, cls)


def _weights(repo, index="config.json"):
    """The folder setup downloaded. Given a repo name, some loaders still query the Hub.

    Found through one file, because snapshot_download refuses a folder that lacks the
    files setup skips.
    """
    from huggingface_hub import hf_hub_download

    return str(Path(hf_hub_download(repo, index, local_files_only=True)).parent)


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
                self._model = Qwen3TTSModel.from_pretrained(
                    _weights(f"Qwen/Qwen3-TTS-12Hz-1.7B-{repos[mode]}"),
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
            vae = AutoencoderKLFlux2.from_pretrained(_weights(module.VAE_ID), torch_dtype=torch.bfloat16)
            pipeline = Flux2KleinPipeline.from_pretrained(
                _weights(module.MODEL_ID, "model_index.json"), vae=vae, torch_dtype=torch.bfloat16)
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
