import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.core.interfaces import OutputGenerator
from app.core.types import ReasoningResult
from app.models.schemas import OutputType


class ImageGenerator(OutputGenerator):
    """Creative visual summary generator that highlights user intent and answer."""

    def supports(self) -> OutputType:
        return OutputType.image

    def generate(self, result: ReasoningResult, request_metadata: dict) -> str:
        output_path = request_metadata.get("output_path", "outputs/visual.png")
        query_text = request_metadata.get("query", "User Question")
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        width, height = 1400, 900
        image = Image.new("RGB", (width, height), color=(22, 28, 46))
        draw = ImageDraw.Draw(image)

        self._draw_gradient_background(draw, width, height)

        title_font = self._load_font(58, bold=True)
        query_font = self._load_font(34, bold=True)
        body_font = self._load_font(32, bold=False)
        caption_font = self._load_font(24, bold=False)

        draw.rounded_rectangle((36, 28, width - 36, height - 28), radius=32, fill=(30, 39, 62), outline=(122, 178, 255), width=4)
        draw.text((74, 56), "Creative Document-Based Visual", fill=(242, 247, 255), font=title_font)

        draw.rounded_rectangle((70, 138, width - 70, 252), radius=20, fill=(56, 77, 120), outline=(157, 206, 255), width=3)
        query_lines = self._wrap_text(draw, f"User asked: {query_text}", query_font, width - 170)
        query_y = 166
        for line in query_lines[:2]:
            draw.text((92, query_y), line, fill=(240, 248, 255), font=query_font)
            query_y += 42

        left_panel = (70, 286, 936, height - 78)
        right_panel = (962, 286, width - 70, height - 78)
        draw.rounded_rectangle(left_panel, radius=24, fill=(245, 248, 255), outline=(120, 170, 245), width=3)
        draw.rounded_rectangle(right_panel, radius=24, fill=(236, 245, 255), outline=(120, 170, 245), width=3)

        draw.text((96, 312), "Answer Highlights", fill=(26, 40, 78), font=query_font)

        answer_blocks = self._segment_answer(result.answer_text)
        y = 370
        for index, block in enumerate(answer_blocks[:5], start=1):
            bullet = f"{index}. {block}"
            wrapped = self._wrap_text(draw, bullet, body_font, 790)
            for line in wrapped:
                draw.text((104, y), line, fill=(30, 37, 58), font=body_font)
                y += 40
            y += 8
            if y > left_panel[3] - 70:
                break

        draw.text((990, 312), "Source Trace", fill=(26, 40, 78), font=query_font)
        citations = result.citations or []
        if not citations:
            draw.text((990, 370), "No citations available", fill=(58, 76, 109), font=caption_font)
        else:
            chip_y = 362
            for citation in citations[:7]:
                source_id = str(citation.get("source_id", "unknown"))
                score = float(citation.get("score", 0.0))
                page = citation.get("page")
                page_text = f"  p.{page}" if page else ""
                chip_text = f"{source_id}  score {score:.2f}{page_text}"
                chip_h = 58
                draw.rounded_rectangle((984, chip_y, width - 94, chip_y + chip_h), radius=14, fill=(255, 255, 255), outline=(150, 180, 224), width=2)
                text_lines = self._wrap_text(draw, chip_text, caption_font, 300)
                text_y = chip_y + 14
                for line in text_lines[:2]:
                    draw.text((998, text_y), line, fill=(41, 54, 87), font=caption_font)
                    text_y += 24
                chip_y += chip_h + 14
                if chip_y > right_panel[3] - 30:
                    break

        self._draw_decorative_icons(draw, width, height)
        image.save(output_path)
        return output_path

    def _draw_gradient_background(self, draw: ImageDraw.ImageDraw, width: int, height: int) -> None:
        for y in range(height):
            ratio = y / max(height - 1, 1)
            red = int(18 + (38 - 18) * ratio)
            green = int(26 + (60 - 26) * ratio)
            blue = int(42 + (92 - 42) * ratio)
            draw.line((0, y, width, y), fill=(red, green, blue))

        draw.ellipse((-220, -180, 460, 520), fill=(74, 157, 255))
        draw.ellipse((1060, 580, 1700, 1200), fill=(99, 216, 184))

    def _draw_decorative_icons(self, draw: ImageDraw.ImageDraw, width: int, height: int) -> None:
        center_x = width - 170
        base_y = height - 126

        draw.ellipse((center_x - 92, base_y - 64, center_x + 8, base_y + 36), fill=(255, 217, 116), outline=(38, 47, 74), width=4)
        draw.rectangle((center_x - 60, base_y + 18, center_x - 22, base_y + 54), fill=(101, 114, 148), outline=(38, 47, 74), width=3)
        draw.line((center_x - 64, base_y - 6, center_x - 32, base_y - 20), fill=(38, 47, 74), width=4)
        draw.line((center_x - 24, base_y - 6, center_x - 56, base_y - 20), fill=(38, 47, 74), width=4)

        spark_center = (center_x + 58, base_y - 8)
        for angle in range(0, 360, 45):
            rad = math.radians(angle)
            x1 = spark_center[0] + int(10 * math.cos(rad))
            y1 = spark_center[1] + int(10 * math.sin(rad))
            x2 = spark_center[0] + int(28 * math.cos(rad))
            y2 = spark_center[1] + int(28 * math.sin(rad))
            draw.line((x1, y1, x2, y2), fill=(255, 255, 255), width=3)

    def _segment_answer(self, answer_text: str) -> list[str]:
        cleaned = " ".join(answer_text.split())
        if not cleaned:
            return ["No answer text was generated."]

        sentences = [s.strip() for s in cleaned.split(".") if s.strip()]
        if not sentences:
            return [cleaned[:360]]
        return [sentence[:260] for sentence in sentences[:8]]

    def _wrap_text(self, draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
        words = text.split()
        if not words:
            return [""]
        lines: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if self._text_width(draw, candidate, font) <= max_width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines

    def _text_width(self, draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> int:
        bbox = draw.textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0]

    def _load_font(self, size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        candidates = [
            r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibrib.ttf" if bold else r"C:\Windows\Fonts\calibri.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        ]
        for candidate in candidates:
            path = Path(candidate)
            if path.exists():
                try:
                    return ImageFont.truetype(str(path), size=size)
                except OSError:
                    continue
        return ImageFont.load_default()
