import os
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent.resolve()
DB_PATH = Path(os.getenv("CYBERJARVIS_DB_PATH", str(PROJECT_ROOT / "cyberjarvis.db"))).resolve()
LOG_DIR = PROJECT_ROOT / "logs"

# Ollama Model Configuration
DEFAULT_MODEL = os.getenv("CYBERJARVIS_MODEL", "phi3:mini")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# External APIs
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "")

# Security Policy
AUTO_APPROVE_READ_ONLY = os.getenv("CYBERJARVIS_AUTO_APPROVE_READ_ONLY", "true").lower() in ("true", "1", "yes")
REQUIRE_CONFIRMATION_FOR_MUTATING = os.getenv("CYBERJARVIS_REQUIRE_CONFIRMATION", "true").lower() in ("true", "1", "yes")

# Voice Engine Settings
TTS_ENGINE = os.getenv("CYBERJARVIS_TTS", "spd-say")  # Options: spd-say, pyttsx3, none
STT_ENGINE = os.getenv("CYBERJARVIS_STT", "speech_recognition") # Options: speech_recognition, text
STT_BACKEND = os.getenv("CYBERJARVIS_STT_BACKEND", os.getenv("STT_BACKEND", "local")).lower()  # Options: local, network
STT_MODEL = os.getenv("CYBERJARVIS_STT_MODEL", os.getenv("STT_MODEL", "base"))  # Options: tiny, base, small, medium
STT_LANGUAGE = os.getenv("CYBERJARVIS_STT_LANGUAGE", os.getenv("STT_LANGUAGE", "en"))
STT_NETWORK_FALLBACK = os.getenv("CYBERJARVIS_STT_NETWORK_FALLBACK", "false").lower() in ("true", "1", "yes")
AUDIO_DEVICE = os.getenv("CYBERJARVIS_AUDIO_DEVICE", None)
if AUDIO_DEVICE is not None:
    try:
        AUDIO_DEVICE = int(AUDIO_DEVICE)
    except ValueError:
        AUDIO_DEVICE = None


# Timeout & Limit settings
HTTP_TIMEOUT_SECONDS = 10.0
COMMAND_TIMEOUT_SECONDS = 15.0
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("CYBERJARVIS_OLLAMA_TIMEOUT", "15.0"))
MAX_TOOL_ITERATIONS = 8
MAX_FILE_READ_CHARS = 12000
