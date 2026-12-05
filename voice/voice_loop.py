import re
import time
from typing import Optional
from voice.speech_to_text import SpeechToText
from voice.text_to_speech import TextToSpeech
from agent.gateway import AgentGateway
from ui.dashboard import TerminalDashboard
from config import DEFAULT_MODEL
from observability.logging import get_logger

logger = get_logger("CyberJarvis.VoiceLoop")

VOICE_EXIT_COMMANDS = {"exit", "quit", "goodbye", "bye", "stop", "terminate", "band karo"}


class VoiceAssistantLoop:
    """Production voice-driven conversation loop."""

    def __init__(
        self,
        gateway: Optional[AgentGateway] = None,
        model: str = DEFAULT_MODEL,
        policy=None,
    ):
        self.stt = SpeechToText()
        self.tts = TextToSpeech()
        self.model = model

        def on_agent_status(status_msg: str):
            print(f"  ⏳ {status_msg}")

        negative_words = {"no", "nope", "nah", "cancel", "stop", "reject", "deny", "don't", "dont", "never", "abort", "not"}
        affirmative_words = {"yes", "yeah", "yep", "proceed", "confirm", "confirmed", "sure", "ok", "okay", "affirmative", "ha", "haan"}

        def voice_confirm(prompt_text: str) -> bool:
            clean_prompt = prompt_text.replace("[y/N]", "").strip()
            print(f"\n🔊 [Confirmation Request]: {clean_prompt}")
            self.tts.speak(clean_prompt, blocking=True)
            print("🎤 Listening for authorization (say 'yes' to confirm or 'no' to cancel)...")
            ans = self.stt.listen_and_transcribe()
            if not ans:
                return False
            clean_ans = ans.lower().strip()
            tokens = set(re.findall(r"[a-z']+", clean_ans))
            if tokens.intersection(negative_words):
                authorized = False
            else:
                authorized = (clean_ans == "y") or bool(tokens.intersection(affirmative_words))
            print(f"Voice confirmation response: '{clean_ans}' -> {'CONFIRMED' if authorized else 'REJECTED'}")
            return authorized

        if gateway is None:
            from security.confirmation import ConfirmationHandler
            from agent.agent_core import AgentCore
            from agent.diagnostic_path import DiagnosticPathHandler
            from agent.executor import PlanExecutor
            from agent.fast_path import FastPathHandler
            from security.policy import SecurityPolicy

            sec_policy = policy or SecurityPolicy()
            conf_handler = ConfirmationHandler(voice_prompt_fn=voice_confirm)
            executor = PlanExecutor(
                policy=sec_policy,
                confirmation_handler=conf_handler,
                step_callback=lambda s: print(f"  🔧 {s}"),
            )
            agent_core = AgentCore(executor=executor, model=model, on_status_change=on_agent_status)
            fast_path = FastPathHandler(policy=sec_policy, confirmation_handler=conf_handler)
            diagnostic_path = DiagnosticPathHandler(
                policy=sec_policy,
                confirmation_handler=conf_handler,
                on_status_change=on_agent_status,
            )
            self.gateway = AgentGateway(
                agent_core=agent_core,
                fast_path=fast_path,
                diagnostic_path=diagnostic_path,
                model=model,
                on_status_change=on_agent_status,
            )
        else:
            self.gateway = gateway

    def run(self):
        mic_info = self.stt.get_microphone_info()
        audio_details = self.stt.get_audio_device_details()
        stt_info = self.stt.get_stt_backend_info()
        TerminalDashboard.print_banner(
            mode="VOICE INTERACTIVE",
            model=self.model,
            mic_info=mic_info,
            audio_details=audio_details,
            stt_info=stt_info,
        )

        welcome_phrase = "CyberJarvis is online and ready for voice commands."
        print(f"🔊 [Spoken]: {welcome_phrase}\n")
        self.tts.speak(welcome_phrase, blocking=False)

        consecutive_failures = 0

        while True:
            try:
                listen_start = time.perf_counter()
                user_command = self.stt.listen_and_transcribe()
                stt_duration_ms = getattr(self.stt, "last_total_stt_ms", 0.0) or ((time.perf_counter() - listen_start) * 1000)

                if not user_command:
                    consecutive_failures += 1
                    if consecutive_failures >= 3:
                        print("\nCyberJarvis: Stopping voice loop after repeated input failures.")
                        break
                    continue

                consecutive_failures = 0
                clean_cmd = user_command.lower().strip()
                clean_tokens = set(re.sub(r"[^\w\s]", "", clean_cmd).split())

                # Rule 10: Clear voice exit command: exit / quit / bye / goodbye
                if clean_cmd in VOICE_EXIT_COMMANDS or bool(clean_tokens.intersection(VOICE_EXIT_COMMANDS)):
                    farewell = "Goodbye! Shutting down CyberJarvis."
                    print(f"\n🤖 CyberJarvis: {farewell}")
                    self.tts.speak(farewell, blocking=True)
                    break

                # Process command through Agent Gateway with latency measurement
                gateway_result = self.gateway.process_user_request(
                    user_input=user_command,
                    source="voice",
                    stt_latency_ms=stt_duration_ms,
                    mic_capture_ms=getattr(self.stt, "last_mic_ms", 0.0),
                    vad_ms=getattr(self.stt, "last_vad_ms", 0.0),
                )

                # Speak natural summary and measure TTS latency
                spoken_text = gateway_result.response.spoken_summary or gateway_result.response.answer
                if spoken_text:
                    tts_start = time.perf_counter()
                    self.tts.speak(spoken_text, blocking=True)
                    tts_duration_ms = (time.perf_counter() - tts_start) * 1000
                    gateway_result.latency.tts_ms = round(tts_duration_ms, 2)
                    gateway_result.latency.total_ms = round(gateway_result.latency.total_ms + tts_duration_ms, 2)

                # Render turn in Terminal Dashboard (including full timing report)
                TerminalDashboard.render_agent_turn(user_command, gateway_result)

            except (KeyboardInterrupt, EOFError):
                print("\nShutting down CyberJarvis voice loop...")
                break
            except Exception as ex:
                logger.error(f"Voice loop exception: {ex}", exc_info=True)
                print(f"\n❌ Error in voice processing: {ex}\n")
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    break
