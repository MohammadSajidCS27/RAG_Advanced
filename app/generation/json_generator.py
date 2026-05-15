from app.core.interfaces import OutputGenerator
from app.core.types import ReasoningResult
from app.models.schemas import OutputType


class JsonGenerator(OutputGenerator):
    def supports(self) -> OutputType:
        return OutputType.json

    def generate(self, result: ReasoningResult, request_metadata: dict) -> dict:
        return result.structured
