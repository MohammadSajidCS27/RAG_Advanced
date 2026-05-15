from app.core.interfaces import OutputGenerator
from app.core.types import ReasoningResult
from app.models.schemas import OutputType
from app.utils.answer_formatting import format_answer_text


class TextGenerator(OutputGenerator):
    def supports(self) -> OutputType:
        return OutputType.text

    def generate(self, result: ReasoningResult, request_metadata: dict) -> str:
        return format_answer_text(result.answer_text)
