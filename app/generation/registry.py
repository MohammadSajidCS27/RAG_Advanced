from app.generation.audio_generator import AudioGenerator
from app.generation.image_generator import ImageGenerator
from app.generation.json_generator import JsonGenerator
from app.generation.pdf_generator import PdfGenerator
from app.generation.text_generator import TextGenerator
from app.generation.video_generator import VideoGenerator
from app.models.schemas import OutputType


def build_output_generators() -> dict[OutputType, object]:
    """Output registry ensures any input can target any output uniformly."""
    generators = [
        TextGenerator(),
        JsonGenerator(),
        PdfGenerator(),
        ImageGenerator(),
        AudioGenerator(),
        VideoGenerator(),
    ]
    return {generator.supports(): generator for generator in generators}
