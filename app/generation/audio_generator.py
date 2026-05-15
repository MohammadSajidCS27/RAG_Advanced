from app.core.interfaces import OutputGenerator
from app.core.types import ReasoningResult
from app.models.schemas import OutputType


class AudioGenerator(OutputGenerator):
    """Returns the answer text so the caller (chat.py) speaks it directly via pyttsx3.

    Why not speak here:
    - pyttsx3 must run on the main thread; the generator has no thread context guarantee.
    - Returning text keeps this generator testable and decoupled from I/O.
    - TODO(async): swap in a higher-quality async TTS service later.
    """

    def supports(self) -> OutputType:
        return OutputType.audio

    def generate(self, result: ReasoningResult, request_metadata: dict) -> str:
        return result.answer_text
