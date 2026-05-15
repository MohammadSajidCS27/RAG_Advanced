from io import BytesIO
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from app.core.interfaces import OutputGenerator
from app.core.types import ReasoningResult
from app.models.schemas import OutputType
from app.utils.answer_formatting import format_answer_text


class PdfGenerator(OutputGenerator):
    """PDF output is useful for audits and report-style downstream workflows."""

    def __init__(self) -> None:
        self.body_font = self._register_font(
            "RagBody",
            [
                r"C:\Windows\Fonts\arial.ttf",
                r"C:\Windows\Fonts\calibri.ttf",
                r"C:\Windows\Fonts\segoeui.ttf",
            ],
            fallback="Helvetica",
        )
        self.bold_font = self._register_font(
            "RagBodyBold",
            [
                r"C:\Windows\Fonts\arialbd.ttf",
                r"C:\Windows\Fonts\calibrib.ttf",
                r"C:\Windows\Fonts\segoeuib.ttf",
            ],
            fallback="Helvetica-Bold",
        )

    def supports(self) -> OutputType:
        return OutputType.pdf

    def generate(self, result: ReasoningResult, request_metadata: dict) -> str:
        buffer = BytesIO()
        c = canvas.Canvas(buffer, pagesize=A4)
        width, height = A4
        answer_text = format_answer_text(result.answer_text)

        y = height - 50
        c.setFont(self.bold_font, 14)
        c.drawString(40, y, "RAG Generated Report")
        y -= 30

        y = self._draw_structured_text(c, answer_text, width, height, y)

        c.showPage()
        c.save()

        output_path = request_metadata.get("output_path", "outputs/report.pdf")
        with open(output_path, "wb") as f:
            f.write(buffer.getvalue())
        return output_path

    def _draw_structured_text(self, c: canvas.Canvas, answer_text: str, width: float, height: float, y: float) -> float:
        paragraphs = [block.strip() for block in answer_text.split("\n\n") if block.strip()]
        for paragraph in paragraphs:
            lines = paragraph.splitlines()
            first_line = lines[0].strip()

            if self._is_heading(first_line):
                y = self._ensure_space(c, height, y, 24, self.bold_font, 12)
                c.drawString(40, y, first_line.lstrip("#").strip())
                y -= 18
                body_lines = lines[1:]
            else:
                body_lines = lines

            for raw_line in body_lines:
                stripped = raw_line.strip()
                if not stripped:
                    y -= 6
                    continue

                indent = 40
                font_name = self.body_font
                font_size = 10
                if stripped.startswith(("- ", "* ")):
                    stripped = f"• {stripped[2:].strip()}"
                    indent = 52
                elif self._is_numbered_item(stripped):
                    indent = 52

                y = self._ensure_space(c, height, y, 16, font_name, font_size)
                max_width = width - indent - 40
                wrapped_lines = self._wrap_text(c, stripped, font_name, font_size, max_width)
                for wrapped_line in wrapped_lines:
                    c.drawString(indent, y, wrapped_line)
                    y -= 14
                    if y < 80:
                        c.showPage()
                        y = height - 50
                        c.setFont(font_name, font_size)
                if not wrapped_lines:
                    y -= 14

            y -= 8
        return y

    def _ensure_space(
        self,
        c: canvas.Canvas,
        height: float,
        y: float,
        required_space: float,
        font_name: str,
        font_size: int,
    ) -> float:
        if y < 80 + required_space:
            c.showPage()
            y = height - 50
        c.setFont(font_name, font_size)
        return y

    def _is_heading(self, text: str) -> bool:
        if text.startswith("#"):
            return True
        if text.endswith(":") and len(text) < 80:
            return True
        return text.isupper() and len(text.split()) <= 8

    def _is_numbered_item(self, text: str) -> bool:
        prefix = text.split(" ", 1)[0]
        return prefix[:-1].replace(".", "").isdigit() and prefix.endswith(".")

    def _wrap_text(self, c: canvas.Canvas, text: str, font_name: str, font_size: int, max_width: float) -> list[str]:
        """Word-wrap using canvas.stringWidth which correctly measures TTFont Unicode text."""
        words = text.split(" ")
        lines: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip() if current else word
            if c.stringWidth(candidate, font_name, font_size) <= max_width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                # If a single word is wider than max_width, force it on its own line
                if c.stringWidth(word, font_name, font_size) > max_width:
                    lines.append(word)
                    current = ""
                else:
                    current = word
        if current:
            lines.append(current)
        return lines

    def _register_font(self, font_name: str, candidates: list[str], fallback: str) -> str:
        try:
            pdfmetrics.getFont(font_name)
            return font_name
        except KeyError:
            pass

        for candidate in candidates:
            if Path(candidate).exists():
                pdfmetrics.registerFont(TTFont(font_name, candidate))
                return font_name
        return fallback
