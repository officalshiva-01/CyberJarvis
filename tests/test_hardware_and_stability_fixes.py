import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent.agent_core import AgentCore
from agent.diagnostic_analyzer import DiagnosticAnalyzer
from agent.evaluator import Evaluator
from agent.gateway import AgentGateway
from agent.information_path import InformationPathHandler
from agent.planner import Planner
from agent.schemas import AgentPlan, PlanStep
from integrations.github_api import DEFAULT_OWNER, DEFAULT_REPO
from memory import get_facts, init_db, retrieve_memories
from tools.registry import registry
from tools.schemas import ToolResult
from security.policy import SecurityPolicy, RiskLevel, PermissionLevel
from security.confirmation import ConfirmationHandler
from voice.audio_capture import AudioCapture
from voice.stt_engine import LocalWhisperSTTEngine
from voice.text_to_speech import TextToSpeech
from voice.voice_loop import VoiceAssistantLoop


class TestHardwareAndStabilityFixes(unittest.TestCase):
    def setUp(self):
        self.tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp_db.close()
        os.environ["CYBERJARVIS_DB_PATH"] = self.tmp_db.name
        init_db()

    def tearDown(self):
        try:
            Path(self.tmp_db.name).unlink(missing_ok=True)
        except Exception:
            pass
        os.environ.pop("CYBERJARVIS_DB_PATH", None)

    def test_record_phrase_times_out_when_stream_delivers_no_chunks(self):
        """Silent/stalled audio stream with zero chunks must exit on timeout rather than looping forever."""
        cap = AudioCapture(device_index=0, sample_rate=16000, channels=1)
        cap.device_info = {"index": 0, "name": "MockMic", "channels": 1, "default_samplerate": 16000}

        with patch.object(cap, "is_available", return_value=True), patch("sounddevice.RawInputStream") as mock_stream_cls:
            mock_stream = MagicMock()
            mock_stream.__enter__.return_value = mock_stream
            mock_stream.__exit__.return_value = None
            mock_stream_cls.return_value = mock_stream

            t0 = time.perf_counter()
            pcm, status = cap.record_phrase(timeout=0.2, phrase_time_limit=0.5, silence_timeout=0.2)
            elapsed = time.perf_counter() - t0

            self.assertIsNone(pcm)
            self.assertLess(elapsed, 1.2)
            self.assertIn("No", status)

    def test_local_whisper_caps_cpu_threads_and_openmp(self):
        """LocalWhisperSTTEngine must bound CPU threads so OpenMP/CTranslate2 cannot starve input devices."""
        mock_model = MagicMock()
        with patch("faster_whisper.WhisperModel", return_value=mock_model) as mock_cls:
            engine = LocalWhisperSTTEngine(model_size="base", local_files_only=True)
            self.assertGreaterEqual(engine.cpu_threads, 1)
            self.assertLessEqual(engine.cpu_threads, max(2, os.cpu_count() or 2))
            self.assertEqual(engine.num_workers, 1)
            call_kwargs = mock_cls.call_args[1]
            self.assertEqual(call_kwargs["cpu_threads"], engine.cpu_threads)
            self.assertEqual(call_kwargs["num_workers"], 1)

    def test_tts_none_engine_is_noop(self):
        """TextToSpeech(engine='none') must not invoke subprocesses or spawn threads."""
        tts = TextToSpeech(engine="none")
        with patch("subprocess.run") as mock_run:
            tts.speak("Hello world", blocking=True)
            mock_run.assert_not_called()

    def test_ollama_timeout_enforced_on_information_planner_and_evaluator(self):
        """Slow Ollama responses must time out cleanly and engage fallbacks without hanging."""
        def slow_chat(*args, **kwargs):
            time.sleep(0.5)
            return {"message": {"content": "late"}}

        with patch("agent.information_path.ollama.chat", side_effect=slow_chat):
            info = InformationPathHandler(timeout=0.1)
            t0 = time.perf_counter()
            resp, _ = info.handle("what is Python")
            self.assertLess(time.perf_counter() - t0, 0.45)
            self.assertTrue(resp.completed)
            self.assertIn("Python", resp.answer)

        with patch("agent.planner.OLLAMA_TIMEOUT_SECONDS", 0.1), patch("agent.planner.ollama.chat", side_effect=slow_chat):
            planner = Planner()
            t0 = time.perf_counter()
            plan = planner.plan("check cpu")
            self.assertLess(time.perf_counter() - t0, 0.45)
            self.assertEqual(plan.intent, "check_cpu")

        with patch("agent.evaluator.OLLAMA_TIMEOUT_SECONDS", 0.1), patch("agent.evaluator.ollama.chat", side_effect=slow_chat):
            evaluator = Evaluator()
            t0 = time.perf_counter()
            resp = evaluator.evaluate(
                "check time",
                AgentPlan(intent="get_time", goal="Get time", steps=[PlanStep(tool="get_time")]),
                [ToolResult(tool_name="get_time", success=True, output="12:00 PM")],
            )
            self.assertLess(time.perf_counter() - t0, 0.45)
            self.assertTrue(resp.completed)

    def test_diagnostic_analyzer_respects_explicit_sort_by_metadata(self):
        """CPU and memory top-process lists must not swap regardless of parallel completion order."""
        cpu_procs = [
            {"pid": 1, "name": "cpu_hog", "cpu_percent": 90.0, "memory_percent": 20.0},
            {"pid": 2, "name": "other", "cpu_percent": 10.0, "memory_percent": 5.0},
        ]
        mem_procs = [
            {"pid": 3, "name": "mem_hog", "cpu_percent": 1.0, "memory_percent": 65.0},
            {"pid": 4, "name": "other2", "cpu_percent": 0.5, "memory_percent": 15.0},
        ]
        results = [
            ToolResult(
                tool_name="get_top_processes",
                success=True,
                output=cpu_procs,
                verification_details={"parameters": {"limit": 5, "sort_by": "cpu"}},
            ),
            ToolResult(
                tool_name="get_top_processes",
                success=True,
                output=mem_procs,
                verification_details={"parameters": {"limit": 5, "sort_by": "memory"}},
            ),
        ]
        analyzer = DiagnosticAnalyzer()
        report, _ = analyzer.analyze(results, "diagnose my computer")
        self.assertEqual(report.top_cpu_consumers[0]["name"], "cpu_hog")
        self.assertEqual(report.top_memory_consumers[0]["name"], "mem_hog")

    def test_confirm_forget_deletes_high_importance_memory(self):
        """confirm forget must delete importance >= 4 memories stored by remember this."""
        gw = AgentGateway()
        r1 = gw.process_user_request("remember this: my favorite shell is zsh")
        self.assertEqual(r1.route, "fast_path")
        self.assertIn("Memory Recorded", r1.response.answer)

        r2 = gw.process_user_request("forget this: favorite shell")
        self.assertIn("Confirmation Required", r2.response.answer)

        r3 = gw.process_user_request("confirm forget favorite shell")
        self.assertEqual(r3.route, "fast_path")
        self.assertIn("Memory Deleted", r3.response.answer)

        remaining = retrieve_memories(query="favorite shell", memory_type="USER_PROFILE")
        self.assertEqual(remaining, [])

    def test_gateway_persists_facts_on_information_route(self):
        """User fact statements routed to INFORMATION must still be saved to SQLite memory."""
        with patch("agent.information_path.ollama.chat", return_value={"message": {"content": "Noted.\nSUMMARY: Noted."}}):
            gw = AgentGateway()
            gw.process_user_request("My name is Ashish")
            facts = get_facts(limit=10)
            self.assertTrue(any("ashish" in f.lower() for f in facts))

    def test_github_default_owner_and_url_target_parsing(self):
        """GitHub default owner must match actual repo and full URLs must parse owner/repo properly."""
        self.assertEqual(DEFAULT_OWNER, "officalshiva-01")
        self.assertEqual(DEFAULT_REPO, "CyberJarvis")
        core = AgentCore()
        owner, repo = core._parse_github_target("check https://github.com/officalshiva-01/CyberJarvis")
        self.assertEqual((owner, repo), ("officalshiva-01", "CyberJarvis"))

    def test_model_flag_propagates_through_gateway_and_core(self):
        """Custom model passed to AgentGateway must reach InformationPath, AgentCore, Planner, and Evaluator."""
        gw = AgentGateway(model="qwen2.5:3b")
        self.assertEqual(gw.model, "qwen2.5:3b")
        self.assertEqual(gw.information_path.model, "qwen2.5:3b")
        self.assertEqual(gw.agent_core.model, "qwen2.5:3b")
        self.assertEqual(gw.agent_core.planner.model, "qwen2.5:3b")
        self.assertEqual(gw.agent_core.evaluator.model, "qwen2.5:3b")

    def test_get_disk_usage_accepts_path_parameter(self):
        """get_disk_usage must allow explicit path parameter through ToolRegistry validation."""
        res = registry.execute("get_disk_usage", parameters={"path": "/"})
        self.assertTrue(res.success)
        self.assertIn("percent", res.output)

    def test_security_policy_allow_auto_read_false_requires_confirmation(self):
        """When allow_auto_read=False, read-only tools must require explicit confirmation."""
        policy = SecurityPolicy(allow_auto_read=False)
        decision = policy.evaluate("get_cpu_usage", PermissionLevel.READ_ONLY, RiskLevel.LOW, is_read_only=True)
        self.assertTrue(decision.allowed)
        self.assertTrue(decision.requires_confirmation)

        reject_handler = ConfirmationHandler(voice_prompt_fn=lambda p: False)
        res = registry.execute("get_time", policy=policy, confirmation_handler=reject_handler)
        self.assertFalse(res.success)
        self.assertIn("rejected by user", res.error)

    def test_fast_path_respects_permission_policy_when_auto_read_disabled(self):
        """FastPathHandler must enforce SecurityPolicy and ConfirmationHandler rather than bypassing them."""
        prompts = []

        def deny_all(prompt: str) -> bool:
            prompts.append(prompt)
            return False

        gw = AgentGateway(
            policy=SecurityPolicy(allow_auto_read=False),
            confirmation_handler=ConfirmationHandler(voice_prompt_fn=deny_all),
        )
        res = gw.process_user_request("check cpu")
        self.assertEqual(res.route, "fast_path")
        self.assertEqual(len(prompts), 1)
        self.assertIn("Permission Required", res.response.answer)

    def test_voice_confirm_rejects_negative_words_with_y_or_ha(self):
        """Voice confirmation must not false-confirm on 'nah', 'not okay', 'deny', or 'why'."""
        mock_stt = MagicMock()
        mock_tts = MagicMock()
        with patch("voice.voice_loop.SpeechToText", return_value=mock_stt), patch("voice.voice_loop.TextToSpeech", return_value=mock_tts):
            loop = VoiceAssistantLoop()

        conf_fn = loop.gateway.agent_core.executor.confirmation_handler.voice_prompt_fn
        for neg in ["no", "nah", "not okay", "no way", "deny", "why"]:
            mock_stt.listen_and_transcribe.return_value = neg
            self.assertFalse(conf_fn("Proceed? [y/N]"), f"'{neg}' should have been rejected")

        for pos in ["yes", "y", "proceed", "ok", "haan"]:
            mock_stt.listen_and_transcribe.return_value = pos
            self.assertTrue(conf_fn("Proceed? [y/N]"), f"'{pos}' should have been confirmed")


if __name__ == "__main__":
    unittest.main()
