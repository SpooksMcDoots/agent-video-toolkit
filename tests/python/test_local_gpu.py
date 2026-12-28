"""Local GPU provider: routing, privacy, server lifecycle and app reuse. No GPU, no network."""
import base64
import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "local"))

import cloud_gpu  # noqa: E402
import image_edit  # noqa: E402
import loaders  # noqa: E402
import local_gpu  # noqa: E402
import ltx2  # noqa: E402
import music_gen  # noqa: E402
import qwen3_tts  # noqa: E402
import requests  # noqa: E402
import server  # noqa: E402
import soulx  # noqa: E402
import upscale  # noqa: E402


class DefaultProvider(unittest.TestCase):
    def test_modal_unless_set(self):
        for value, expected in (("", "modal"), ("local", "local"), (" LOCAL ", "local"), ("runpod", "runpod")):
            with mock.patch.dict(os.environ, {"TOOLKIT_GPU": value}):
                self.assertEqual(cloud_gpu.default_provider(), expected)

    def test_a_typo_is_refused_rather_than_sent_to_a_cloud(self):
        with mock.patch.dict(os.environ, {"TOOLKIT_GPU": "locl"}), self.assertRaises(SystemExit):
            cloud_gpu.default_provider()


class Routing(unittest.TestCase):
    def test_local_unwraps_the_payload_and_logs_no_spend(self):
        with mock.patch.object(local_gpu, "call", return_value={"success": True}) as call, \
                mock.patch.object(cloud_gpu, "record_spend") as spend, \
                mock.patch.object(cloud_gpu.requests, "post") as post:
            result, _ = cloud_gpu.call_cloud_endpoint("local", {"input": {"prompt": "x"}}, "flux2", verbose=False)
        self.assertTrue(result["success"])
        self.assertEqual(call.call_args.args[:2], ("flux2", {"prompt": "x"}))
        spend.assert_not_called()
        post.assert_not_called()

    def test_missing_install_and_unsupported_tool_explain_themselves(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"LOCAL_GPU_HOME": tmp}):
            self.assertIn("setup flux2", local_gpu.call("flux2", {}, 1)["error"])
            self.assertIn("no local version", local_gpu.call("sadtalker", {}, 1)["error"])

    def test_cloning_locally_never_uploads_the_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "me.wav"
            ref.write_bytes(b"x" * 4_000_000)  # over the inline limit the clouds have
            with mock.patch.object(qwen3_tts, "upload_to_storage") as upload, \
                    mock.patch.object(cloud_gpu, "call_cloud_endpoint", return_value=({"error": "stop"}, 0)) as call:
                qwen3_tts.generate_audio("hi", str(Path(tmp) / "o.mp3"), ref_audio=str(ref), ref_text="t",
                                         cloud="local", verbose=False)
        upload.assert_not_called()
        self.assertIn("ref_audio_base64", call.call_args.kwargs["payload"]["input"])

    def test_upscaling_locally_sends_and_receives_the_picture_inline(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "in.png", Path(tmp) / "out.png"
            source.write_bytes(b"small")
            reply = {"success": True, "image_base64": base64.b64encode(b"big").decode()}
            with mock.patch.object(upscale, "upload_to_storage") as upload, \
                    mock.patch.object(cloud_gpu, "call_cloud_endpoint", return_value=(reply, 1)) as call:
                result = upscale.process_with_cloud(str(source), str(target), cloud="local", verbose=False)
            upload.assert_not_called()
            sent = call.call_args.kwargs["payload"]["input"]
            self.assertEqual(base64.b64decode(sent["image_base64"]), b"small")
            self.assertNotIn("image_url", sent)
            self.assertEqual(target.read_bytes(), b"big")
            self.assertNotIn("image_base64", result["cloud_output"])

    def test_talking_heads_keep_the_face_and_voice_on_this_pc(self):
        with tempfile.TemporaryDirectory() as tmp:
            face, voice, target = (Path(tmp) / n for n in ("f.png", "v.mp3", "o.mp4"))
            face.write_bytes(b"face")
            voice.write_bytes(b"voice")
            reply = {"success": True, "model_type": "pro", "video_base64": base64.b64encode(b"video").decode()}
            with mock.patch.object(soulx, "upload_to_storage") as upload, \
                    mock.patch.object(soulx, "get_r2_payload_config", return_value={"secret_access_key": "k"}), \
                    mock.patch.object(cloud_gpu, "call_cloud_endpoint", return_value=(reply, 1)) as call:
                result = soulx.process_with_cloud(str(face), str(voice), str(target), cloud="local", verbose=False)
            sent = call.call_args.kwargs["payload"]["input"]
            self.assertTrue(result["success"])
            self.assertEqual(target.read_bytes(), b"video")
        upload.assert_not_called()
        self.assertEqual([base64.b64decode(sent[k]) for k in ("image_base64", "audio_base64")], [b"face", b"voice"])
        self.assertFalse({"image_url", "audio_url", "r2"} & sent.keys())

    def test_image_editing_sends_three_pictures_at_most_and_warns_about_guidance(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "in.png", Path(tmp) / "out.png"
            image_edit.Image.new("RGB", (8, 8)).save(source)
            reply = {"success": True, "edited_image_base64": base64.b64encode(b"new").decode()}
            with mock.patch.object(cloud_gpu, "call_cloud_endpoint", return_value=(reply, 1)) as call, \
                    mock.patch("builtins.print") as printed:
                image_edit.edit_image([str(source)] * 5, "x", str(target), guidance=2.0, cloud="local",
                                      open_result=False)
            self.assertEqual(target.read_bytes(), b"new")
        self.assertEqual(call.call_args.kwargs["provider"], "local")
        self.assertEqual(len(call.call_args.kwargs["payload"]["input"]["images_base64"]), 2)
        self.assertIn("without guidance", str(printed.call_args_list))

    def test_weights_are_read_through_before_loading_unless_they_would_not_fit_in_ram(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "sub").mkdir()
            for name in ("a.safetensors", "sub/b.safetensors", "readme.md"):
                (Path(tmp) / name).write_bytes(b"x" * 100)
            for free, expected in ((10_000, ["a.safetensors", "b.safetensors"]), (150, [])):
                psutil = mock.Mock(virtual_memory=lambda free=free: mock.Mock(available=free))
                with mock.patch.dict(sys.modules, psutil=psutil), \
                        mock.patch.object(loaders, "open", side_effect=open, create=True) as opened:
                    loaders._read_ahead(tmp)
                self.assertEqual([Path(c.args[0]).name for c in opened.call_args_list], expected)

    def test_the_toolkits_own_weights_folder_wins_over_the_one_all_programs_share(self):
        with mock.patch.dict(os.environ, {"HF_HOME": "shared", "LOCAL_GPU_HF_HOME": "ours"}):
            self.assertEqual(local_gpu.hf_home(), Path("ours"))
            os.environ["LOCAL_GPU_HF_HOME"] = ""
            self.assertEqual(local_gpu.hf_home(), Path("shared"))

    def test_music_follows_toolkit_gpu_over_a_cloud_endpoint(self):
        env = {"TOOLKIT_GPU": "local", "MODAL_MUSIC_GEN_ENDPOINT_URL": "https://x"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(music_gen.default_cloud(), "local")


class VideoTools(unittest.TestCase):
    def test_default_provider_follows_toolkit_gpu_and_falls_back_to_modal(self):
        """LTX has no RunPod endpoint, so TOOLKIT_GPU=runpod must not break these tools."""
        for value, expected in (("local", "local"), ("runpod", "modal"), ("", "modal")):
            env = {**os.environ, "TOOLKIT_GPU": value, "COLUMNS": "200"}
            with mock.patch.dict(os.environ, env), \
                    mock.patch.object(sys, "argv", ["ltx2.py", "--prompt", "x", "--no-open"]), \
                    mock.patch("builtins.print"), \
                    mock.patch.object(ltx2, "generate_video", return_value="x.mp4") as generate:
                try:
                    ltx2.main()
                except SystemExit:
                    pass
            self.assertEqual(generate.call_args.kwargs["cloud"], expected)


class Setup(unittest.TestCase):
    def test_ltx_weights_go_beside_the_environments_and_count_against_that_drive(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"LOCAL_GPU_HOME": tmp, "HF_HOME": tmp + "/hf", "LOCAL_GPU_HF_HOME": ""}), \
                mock.patch.object(local_gpu, "_free_gb", return_value=1000) as free, \
                mock.patch.object(local_gpu.shutil, "which", return_value="uv"), \
                mock.patch("builtins.print"), \
                mock.patch.object(local_gpu.subprocess, "run") as run:
            (Path(tmp) / "envs" / "ltx2").mkdir(parents=True)
            local_gpu.setup("ltx2")
            weights = local_gpu.weights_dir("ltx2").as_posix()
            checked = [c.args[0] for c in free.call_args_list]
        repos = next(json.loads(c.args[0][3]) for c in run.call_args_list if "snapshot_download" in str(c))
        self.assertTrue(all(kw["local_dir"].startswith(weights) for kw in repos.values()))
        self.assertEqual(checked, [Path(tmp).resolve()])


    def test_soulx_code_is_checked_out_at_its_pinned_commit(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"LOCAL_GPU_HOME": tmp, "HF_HOME": tmp + "/hf", "LOCAL_GPU_HF_HOME": ""}), \
                mock.patch.object(local_gpu, "_free_gb", return_value=1000), \
                mock.patch.object(local_gpu.shutil, "which", return_value="uv"), \
                mock.patch("builtins.print"), \
                mock.patch.object(local_gpu.subprocess, "run") as run:
            (Path(tmp) / "envs" / "soulx").mkdir(parents=True)
            local_gpu.setup("soulx")
            source = str(local_gpu.source_dir("soulx"))
        commit = local_gpu.TOOLS["soulx"]["source"][1]
        self.assertIn(["git", "-C", source, "checkout", "-q", "--force", commit],
                      [c.args[0] for c in run.call_args_list])


class PinsMatchTheEndpoint(unittest.TestCase):
    def test_soulx(self):
        """The local loader reaches into the same internals as the Modal app."""
        with mock.patch.dict(sys.modules):
            module, _ = server.load_app("soulx")
        spec = local_gpu.TOOLS["soulx"]
        self.assertEqual(spec["source"], (module.REPO_URL, module.REPO_REF))
        self.assertEqual({repo: kw["revision"] for repo, kw in spec["repos"].items()},
                         {module.MODEL_REPO: module.MODEL_REV, module.WAV2VEC_REPO: module.WAV2VEC_REV})


class Download(unittest.TestCase):
    def test_keeps_only_a_file_that_matches_its_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "a" / "w.pth"
            for sha256, kept in (("0" * 64, False), (hashlib.sha256(b"weights").hexdigest(), True)):
                response = requests.Response()
                response.status_code, response.raw = 200, io.BytesIO(b"weights")
                with mock.patch.object(local_gpu.requests, "get", return_value=response), \
                        mock.patch("builtins.print"):
                    if kept:
                        local_gpu._download("https://x", sha256, target)
                    else:
                        with self.assertRaises(local_gpu.LocalGpuError):
                            local_gpu._download("https://x", sha256, target)
                self.assertEqual(target.exists(), kept)
                self.assertEqual(list(target.parent.glob("*.part")), [])


class Server(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ, {"LOCAL_GPU_HOME": self.tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.seen, self.threads = [], []
        worker = server.Worker("flux2", run=self._run)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(worker, "secret"))
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.state = {"tool": "flux2", "port": self.httpd.server_address[1], "token": "secret"}
        local_gpu._state_path().write_text(json.dumps(self.state))

    def _run(self, payload):
        self.seen.append(payload)
        self.threads.append(threading.get_ident())
        Path(tempfile.mkdtemp(), "leftover").write_text("x")  # as ACE-Step's handler does
        if payload.get("boom"):
            raise RuntimeError("boom")
        return {"success": True}

    def test_reuses_the_running_server_and_drops_storage_credentials(self):
        with mock.patch.object(local_gpu, "is_installed", return_value=True), \
                mock.patch.object(local_gpu, "_start_server") as start:
            result = local_gpu.call("flux2", {"prompt": "x", "r2": {"secret_access_key": "k"}}, 1)
        self.assertEqual(result, {"success": True})
        self.assertEqual(self.seen, [{"prompt": "x"}])
        start.assert_not_called()

    def test_files_a_handler_leaves_behind_are_removed(self):
        with mock.patch.object(local_gpu, "is_installed", return_value=True):
            local_gpu.call("flux2", {}, 1)
        self.assertEqual(list((Path(self.tmp.name) / "tmp").iterdir()), [])

    def test_a_crash_in_the_model_comes_back_as_an_error(self):
        with mock.patch.object(local_gpu, "is_installed", return_value=True):
            self.assertIn("boom", local_gpu.call("flux2", {"boom": 1}, 1)["error"])

    def test_every_job_runs_on_the_same_thread(self):
        """A thread per request crashes torch's CPU offload on Windows."""
        with mock.patch.object(local_gpu, "is_installed", return_value=True):
            for _ in range(3):
                local_gpu.call("flux2", {}, 1)
        self.assertEqual(len(set(self.threads)), 1)

    def test_refuses_callers_without_the_token(self):
        url = f"http://127.0.0.1:{self.state['port']}"
        for path in ("/generate", "/shutdown"):
            self.assertEqual(requests.post(url + path, json={}, timeout=5).status_code, 403)
        self.assertEqual(self.seen, [])

    def test_stop(self):
        self.assertTrue(local_gpu.stop_server(timeout=10))
        self.thread.join(5)
        self.assertFalse(self.thread.is_alive())


class PromptMemory(unittest.TestCase):
    def test_encodes_a_repeated_prompt_once_and_forgets_the_oldest(self):
        calls = []
        encode = loaders.remember(lambda prompts, **_: calls.append(prompts[0]) or prompts[0].upper(), {}, keep=2)
        self.assertEqual([encode([p], enhance_prompt_image=f"tmp{i}") for i, p in enumerate("aab")], ["A", "A", "B"])
        self.assertEqual(calls, ["a", "b"])
        encode(["c"])  # pushes out "a"
        encode(["b"])
        encode(["a"])
        self.assertEqual(calls, ["a", "b", "c", "a"])


class LargeTalkingHeads(unittest.TestCase):
    def test_transformer_leaves_the_gpu_only_while_a_large_chunk_decodes(self):
        log, sizes = [], {(90, 160): ["cpu", "decode", "cuda"], (54, 96): ["decode"]}
        pipeline = mock.Mock(device="cuda")
        pipeline.model.to.side_effect = log.append
        pipeline.vae.decode = lambda latent: log.append("decode")
        with mock.patch.dict(sys.modules, {"torch": mock.Mock()}):
            loaders._decode_alone(pipeline)
            for size, expected in sizes.items():
                log.clear()
                pipeline.vae.decode(mock.Mock(shape=(16, 9, *size)))
                self.assertEqual(log, expected)


class AppReuse(unittest.TestCase):
    """The Modal apps must stay importable through the stub, or local mode breaks."""

    def test_every_local_tool_exposes_the_modal_handler(self):
        with mock.patch.dict(sys.modules):
            for tool in local_gpu.TOOLS:
                module, cls = server.load_app(tool)
                self.assertTrue(callable(getattr(cls, {"upscale": "upscale", "image_edit": "edit"}.get(tool, "generate"))), tool)


if __name__ == "__main__":
    unittest.main()
