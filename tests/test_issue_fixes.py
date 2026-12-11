"""Regression tests for GitHub issues #2, #3, #4, and #5."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import profiles  # noqa: E402
import wheels  # noqa: E402

try:
    import aiohttp  # noqa: F401
except ImportError:
    import types
    aiohttp_stub = types.ModuleType("aiohttp")
    aiohttp_stub.web = types.ModuleType("aiohttp.web")
    sys.modules["aiohttp"] = aiohttp_stub

import serve_openai  # noqa: E402


class WheelsTest(unittest.TestCase):
    def test_rocm_engine_wheel_resolves(self):
        tags = {"py": "cp314", "plat": "linux_x86_64"}
        self.assertEqual(wheels.torch_requirement(tags), "torch==2.13.0+rocm10.0.0")
        self.assertEqual(wheels.rocm_line("rocm10.0.0"), "rocm10.0")
        url = wheels.engine_wheel_url(tags, "2.13.0", "rocm10.0")
        self.assertTrue(url.endswith(
            "/v1.7.1/exllamav3-1.7.1+rocm10.0.torch2.13.0-cp314-cp314-linux_x86_64.whl"))

    def test_no_wheel_means_source_build(self):
        self.assertIsNone(wheels.engine_wheel_url(
            {"py": "cp311", "plat": "linux_x86_64"}, "2.13.0", "rocm10.0"))
        self.assertIsNone(wheels.engine_wheel_url(
            {"py": "cp314", "plat": "linux_x86_64"}, "2.13.0", ""))


class AmdDetectTest(unittest.TestCase):
    def _card(self, root, name, vendor, total, used=0, device="0x7590"):
        d = root / name / "device"
        d.mkdir(parents=True)
        (d / "vendor").write_text(vendor + "\n")
        (d / "device").write_text(device + "\n")
        (d / "mem_info_vram_total").write_text(f"{total}\n")
        (d / "mem_info_vram_used").write_text(f"{used}\n")

    def test_discrete_card_wins_over_igpu_and_other_vendors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._card(root, "card0", "0x1002", 2 * 1024 ** 3, device="0x164e")
            self._card(root, "card1", "0x1002", 17095983104, used=1024 ** 3)
            self._card(root, "card2", "0x10de", 24 * 1024 ** 3)
            (root / "card1-DP-1").mkdir()
            with mock.patch("profiles._pci_name", return_value="Radeon RX 9060 XT"):
                gpus = profiles.amd_gpus(root)
            self.assertEqual(len(gpus), 2)
            self.assertAlmostEqual(gpus[0].total_gib, 15.92, places=2)
            self.assertEqual(gpus[0].arch, "gfx1200")
            self.assertAlmostEqual(gpus[0].used_gib, 1.0)
            self.assertEqual(profiles.budget_gib(gpus[0].total_gib), 14.6)


class VramPlannerTest(unittest.TestCase):
    def test_12gb_card_does_not_falsely_recommend_2bpw_at_10_7gb(self):
        budget, options = profiles.plan(12.0)
        self.assertEqual(budget, 10.7)
        self.assertEqual(options, [])

    def test_16gb_card_25bpw_leaves_headroom_for_mtp(self):
        budget, options = profiles.plan(16.0, want_vision=False)
        self.assertEqual(budget, 14.7)
        q25 = next(o for o in options if o["quant"] == "2.5")
        self.assertEqual(q25["repo"], "Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-16GB")
        self.assertLessEqual(q25["ctx"], 98304)

    def test_v2_quant_lists_for_stock_and_cyber(self):
        stock_repos = [q.repo for q in profiles.quants_for("stock")]
        cyber_repos = [q.repo for q in profiles.quants_for("cyber")]
        self.assertEqual(stock_repos, [
            "Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-24GB",
            "Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-16GB",
            "Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB",
        ])
        self.assertEqual(cyber_repos, [
            "Mia-AiLab/Cyber-Frost-35B-EXL3-v2-24GB",
            "Mia-AiLab/Cyber-Frost-35B-EXL3-v2-16GB",
            "Mia-AiLab/Cyber-Frost-35B-EXL3-v2-12GB",
        ])

    def test_24gb_card_4bpw_leaves_headroom_for_mtp(self):
        budget, options = profiles.plan(24.0, want_vision=False)
        self.assertEqual(budget, 22.1)
        q4 = next(o for o in options if o["quant"] == "4.0")
        self.assertLessEqual(q4["ctx"], 327680)

    def test_choose_installed_keeps_explicit_dir_without_tokenizer_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "Cyber-Frost-35B-EXL3-24GB"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / "model-00001.safetensors").write_bytes(b"x")
            g = profiles.GPU("Radeon RX 7900 XTX", 24.0)
            with mock.patch("profiles.installed", return_value=[]):
                with mock.patch("profiles.unfinished", return_value=[]):
                    res = profiles.choose_installed({"MODEL_DIR": str(model_dir)}, g=g)
            self.assertEqual(res, "keep")


class ReasoningSplitTest(unittest.TestCase):
    def test_unclosed_think_stays_reasoning_when_started_in_think(self):
        reasoning, content = serve_openai.split_reasoning("step 1\nstep 2", started_in_think=True)
        self.assertEqual(reasoning, "step 1\nstep 2")
        self.assertEqual(content, "")

    def test_plain_text_stays_content_when_not_started_in_think(self):
        reasoning, content = serve_openai.split_reasoning("hello world", started_in_think=False)
        self.assertEqual(reasoning, "")
        self.assertEqual(content, "hello world")

    def test_closed_think_splits_normally(self):
        reasoning, content = serve_openai.split_reasoning("thought</think>\nanswer", started_in_think=True)
        self.assertEqual(reasoning, "thought")
        self.assertEqual(content, "answer")


class Qwen4ChatEncoderCompatTest(unittest.TestCase):
    def test_thinking_kwargs_avoids_conflicting_settings(self):
        tok = mock.MagicMock()
        with mock.patch("serve_openai.supported_efforts", return_value=["low", "high", "xhigh"]):
            self.assertEqual(
                serve_openai.thinking_kwargs(tok, False, "high"),
                {"enable_thinking": False},
            )
            self.assertEqual(
                serve_openai.thinking_kwargs(tok, True, "off"),
                {"enable_thinking": False},
            )
            self.assertEqual(
                serve_openai.thinking_kwargs(tok, True, "none"),
                {"enable_thinking": False},
            )
            self.assertEqual(
                serve_openai.thinking_kwargs(tok, True, "high"),
                {"enable_thinking": True, "reasoning_effort": "high"},
            )
            self.assertEqual(
                serve_openai.thinking_kwargs(tok, True, "medium"),
                {"enable_thinking": True},
            )

    def test_ensure_hf_tokenizer_uses_trust_remote_code_for_qwen4(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "tokenization_qwen4.py").write_text("# qwen4", encoding="utf-8")
            tok = type("Tok", (), {"hf_tokenizer": None})()
            fake_auto = mock.MagicMock()
            fake_auto.from_pretrained.return_value = "loaded-qwen4-tok"
            fake_tf = type("TF", (), {"AutoTokenizer": fake_auto})()
            with mock.patch.dict(sys.modules, {"transformers": fake_tf}):
                serve_openai._ensure_hf_tokenizer(tok, tmp)
            fake_auto.from_pretrained.assert_called_once_with(tmp, trust_remote_code=True)
            self.assertEqual(tok.hf_tokenizer, "loaded-qwen4-tok")


if __name__ == "__main__":
    unittest.main()
