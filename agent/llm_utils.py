"""
Bounded LLM execution utilities for CyberJarvis.
Prevents local Ollama calls from hanging indefinitely or saturating all CPU cores.
"""
import os
import threading
from typing import Callable, TypeVar, Dict, Any

T = TypeVar("T")


def get_bounded_ollama_options(base_options: Dict[str, Any]) -> Dict[str, Any]:
    """Merge conservative CPU-thread and context bounds into Ollama options."""
    default_threads = max(1, min(4, os.cpu_count() or 2))
    try:
        num_thread = int(os.getenv("CYBERJARVIS_OLLAMA_THREADS", str(default_threads)))
    except ValueError:
        num_thread = default_threads

    opts = dict(base_options)
    opts.setdefault("num_ctx", 2048)
    opts.setdefault("num_thread", max(1, num_thread))
    return opts


def call_with_timeout(fn: Callable[[], T], timeout_seconds: float, label: str = "Ollama") -> T:
    """Execute a blocking callable with a strict wall-clock timeout using a daemon thread."""
    result_box: list[Any] = [None]
    exc_box: list[BaseException | None] = [None]
    done_event = threading.Event()

    def _worker():
        try:
            result_box[0] = fn()
        except BaseException as exc:
            exc_box[0] = exc
        finally:
            done_event.set()

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    if not done_event.wait(timeout=timeout_seconds):
        raise TimeoutError(f"{label} timed out after {timeout_seconds}s")
    if exc_box[0] is not None:
        raise exc_box[0]
    return result_box[0]
