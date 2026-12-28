"""Video jobs on this PC's own card: nothing may reach a cloud GPU or a paid caption service.

    uv run python -m unittest tests/python/test_video_job_local.py -v
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import video_job as vj  # noqa: E402
from test_video_job import Isolated  # noqa: E402

ALL = {"qwen3_tts", "ltx2", "flux2", "music_gen"}


def mixed_spec(**over) -> dict:
    """Clips and stills in turn, with a cloud named wherever a preset could name one."""
    return {"title": "Tea", "format": "16:9", "voice": {"provider": "qwen3", "cloud": "modal", "speaker": "Ryan"},
            "music": {"provider": "modal"},
            "scenes": [
                {"slug": "a", "text": "Water boils.", "visual": {"kind": "text", "headline": "HOT", "cloud": "runpod"}},
                {"slug": "b", "text": "Steam rises.", "visual": {"kind": "ltx", "prompt": "slow push in on a brass kettle"}},
                {"slug": "c", "text": "Leaves open.", "visual": {"kind": "flux", "prompt": "green tea leaves"}},
                {"slug": "d", "text": "Now it is ready.", "visual": {"kind": "ltx", "prompt": "tea poured into a white cup"}},
            ], **over}


class TestLocalJob(Isolated):
    def setUp(self):
        super().setUp()
        os.environ.pop("VIDEO_JOB_SKIP_HOST_CHECK", None)
        self.installed = set(ALL)
        tools = {"ffmpeg": True, "ffprobe": True, "node": 24, "python_packages": {"moviepy": True, "numpy": True}}
        for name, fake in (("_installed", lambda tool: tool in self.installed), ("_local_tools", lambda: tools)):
            patch = mock.patch.object(vj, name, fake)
            patch.start()
            self.addCleanup(patch.stop)

    def run_steps(self, spec: dict) -> list[tuple[str, list[str], dict]]:
        """Every tool call the paid steps of a job make, with a fake tool that writes its output."""
        calls = []

        def fake(job, tool, args, **kw):
            calls.append((tool, args, kw))
            out = ""
            if tool == "voiceover.py":
                out = json.dumps({"scenes": [{"output": f"{s['id']}_{s['slug']}.mp3", "success": True,
                                              "duration_seconds": 2.0} for s in job_spec["scenes"]]})
            elif "--output" in args:
                target = Path(args[args.index("--output") + 1])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"x")
            return {"returncode": 0, "stdout": out, "stderr": "", "cost": kw.get("fallback_cost"), "elapsed": 1.0}

        job = vj.submit(spec, max_usd=0, start_worker=False)     # a cap of nothing: a local job costs nothing
        job_spec = json.loads(Path(job["spec_path"]).read_text(encoding="utf-8"))
        job["project_dir"] = str(vj.create_project(job, job_spec))
        with mock.patch.object(vj, "run_tool", fake):
            vj.step_voiceover(job, job_spec)
            vj.step_visuals(job, job_spec)
            vj.step_captions(job, job_spec, 8.0)
            vj.step_music(job, job_spec, 8.0)
        vj.cancel(job["id"])
        return calls

    def assert_all_local(self, calls):
        self.assertEqual({c[0] for c in calls}, {"voiceover.py", "ltx2.py", "flux2.py", "captions.py", "music_gen.py"})
        for tool, args, kw in calls:
            if tool == "captions.py":
                self.assertEqual(args[args.index("--engine") + 1], "whisper")
            else:
                self.assertEqual(args[args.index("--cloud") + 1], "local", tool)
                self.assertEqual(kw["timeout"], vj.LOCAL_TOOL_TIMEOUT, tool)
            self.assertFalse(kw.get("fallback_cost"), tool)

    def test_every_step_stays_here_even_with_cloud_keys_and_presets_that_name_a_cloud(self):
        for key in ("ELEVENLABS_API_KEY", "MODAL_LTX2_ENDPOINT_URL", "MODAL_QWEN3_TTS_ENDPOINT_URL",
                    "MODAL_FLUX2_ENDPOINT_URL", "MODAL_MUSIC_GEN_ENDPOINT_URL"):
            os.environ[key] = "k"
        calls = self.run_steps(mixed_spec(cloud="local"))
        self.assert_all_local(calls)
        # one model fits at a time: no going back and forth between clips and stills
        self.assertEqual([c[0] for c in calls if c[0] in ("ltx2.py", "flux2.py")],
                         ["ltx2.py", "ltx2.py", "flux2.py", "flux2.py"])
        self.assertNotIn("--negative-prompt", [a for c in calls if c[0] == "ltx2.py" for a in c[1]])

    def test_toolkit_gpu_makes_it_the_default_and_the_spec_can_still_say_modal(self):
        self.assertEqual(vj.normalize_spec(mixed_spec())["cloud"], "modal")
        os.environ["TOOLKIT_GPU"] = "local"
        self.assertEqual(vj.normalize_spec(mixed_spec())["voice"]["cloud"], "local")
        n = vj.normalize_spec(mixed_spec(cloud="modal"))
        self.assertEqual((n["cloud"], n["voice"]["cloud"], n["captions"]["engine"]), ("modal", "modal", "auto"))
        with self.assertRaises(vj.SpecError):
            vj.normalize_spec(mixed_spec(cloud="moon"))

    def test_a_saved_job_stays_where_it_was_submitted(self):
        local = vj.normalize_spec(mixed_spec(cloud="local"))
        old = vj.normalize_spec(mixed_spec(cloud="modal"))
        del old["cloud"]                       # a spec.json from before the key existed
        with mock.patch.object(vj, "_TRUSTED_SPEC", True):
            self.assertEqual(vj.normalize_spec(local)["cloud"], "local")
            os.environ["TOOLKIT_GPU"] = "local"
            self.assertEqual(vj.normalize_spec(old)["cloud"], "modal")

    def test_estimate_is_free_except_for_what_a_card_cannot_make(self):
        est = vj.estimate(mixed_spec(cloud="local"))
        self.assertEqual(est["estimate_usd"], 0)
        self.assertEqual({r["unit"] for r in est["breakdown"] if r["step"] == "visuals"},
                         {"ltx clip (this PC)", "flux background (this PC)"})
        sp = mixed_spec(cloud="local")
        sp["scenes"][0]["visual"] = {"kind": "ideogram", "prompt": "a card"}
        self.assertEqual(vj.estimate(sp)["estimate_usd"], vj.PRICES["ideogram_image"]["DEFAULT"])

    def test_a_missing_model_is_refused_with_the_command_that_installs_it(self):
        os.environ["MODAL_LTX2_ENDPOINT_URL"] = "https://x"      # being able to use a cloud is no reason to
        self.installed.remove("ltx2")
        with self.assertRaises(vj.Unavailable) as ctx:
            vj.submit(mixed_spec(cloud="local"), max_usd=0, start_worker=False)
        self.assertIn("local_gpu.py setup ltx2", str(ctx.exception))
        self.assertFalse(vj.jobs_dir().exists())
        self.assertFalse(vj.host_capabilities()["ltx_clouds"]["local"])

    def test_a_host_without_modal_is_pointed_at_its_own_card(self):
        with self.assertRaises(vj.Unavailable) as ctx:
            vj.submit(mixed_spec(cloud="modal"), max_usd=5, start_worker=False)
        self.assertIn("--cloud local", str(ctx.exception))

    def test_the_flag_wins_over_the_spec(self):
        for extra in (["--spec-json", json.dumps(mixed_spec(cloud="modal"))],
                      ["--scene", "Steam rises. :: ltx: slow push in on a brass kettle"]):
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(vj.main(["estimate", *extra, "--cloud", "local", "--json"]), 0)
            self.assertEqual(json.loads(out.getvalue())["estimate_usd"], 0)

    def test_time_left_ignores_jobs_made_somewhere_else(self):
        job = vj.submit(mixed_spec(cloud="local"), max_usd=0, start_worker=False)
        alone = vj.eta_seconds(job, now=time.time())
        other = vj.job_dir(vj.new_job_id())
        other.mkdir(parents=True)
        (other / "job.json").write_text(json.dumps({
            "id": other.name, "host": vj.platform.node(), "phase": "done", "cloud": "modal",
            "timings": {"steps": {"voiceover": 9999}, "assets": [], "video_s": 10}}), encoding="utf-8")
        self.assertEqual(vj.eta_seconds(job, now=time.time()), alone)
        vj.cancel(job["id"])


if __name__ == "__main__":
    unittest.main()
