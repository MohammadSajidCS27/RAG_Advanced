import math
import subprocess
from pathlib import Path

import imageio_ffmpeg
import pyttsx3
from PIL import Image, ImageDraw, ImageFont

from app.core.interfaces import OutputGenerator
from app.core.types import ReasoningResult
from app.models.schemas import OutputType


class VideoGenerator(OutputGenerator):
    """Build an animated storyboard MP4 with narration from answer text."""

    def supports(self) -> OutputType:
        return OutputType.video

    def generate(self, result: ReasoningResult, request_metadata: dict) -> str:
        output_path = request_metadata.get("output_path", "outputs/answer_video.mp4")
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        segments = self._build_segments(result.answer_text)
        narration_text = self._build_narration_text(segments)
        narration_path = output.parent / "_video_narration.wav"
        self._render_narration_audio(narration_path, narration_text)

        frame_paths = self._render_storyboard_frames(output.parent, segments)

        duration_seconds = max(
            int(request_metadata.get("duration_seconds", 12)),
            self._estimate_duration_seconds(narration_text),
            len(frame_paths) * 2,
        )
        seconds_per_frame = max(duration_seconds / len(frame_paths), 1.5)
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        inputs: list[str] = []
        for frame_path in frame_paths:
            inputs.extend(["-loop", "1", "-t", f"{seconds_per_frame:.2f}", "-i", str(frame_path)])
        inputs.extend(["-i", str(narration_path)])

        filter_parts = []
        for index in range(len(frame_paths)):
            filter_parts.append(f"[{index}:v]scale=1280:720,format=yuv420p,setsar=1[v{index}]")
        concat_inputs = "".join(f"[v{index}]" for index in range(len(frame_paths)))
        filter_parts.append(f"{concat_inputs}concat=n={len(frame_paths)}:v=1:a=0,format=yuv420p[vout]")

        cmd = [
            ffmpeg_exe,
            "-y",
            *inputs,
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vout]",
            "-map",
            f"{len(frame_paths)}:a",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-pix_fmt",
            "yuv420p",
            "-shortest",
            "-movflags",
            "+faststart",
            str(output),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except Exception as exc:
            raise RuntimeError(f"Video generation failed: {exc}") from exc
        finally:
            for frame_path in frame_paths:
                if frame_path.exists():
                    frame_path.unlink(missing_ok=True)
            if narration_path.exists():
                narration_path.unlink(missing_ok=True)

        return str(output)

    def _render_storyboard_frames(self, output_dir: Path, segments: list[str]) -> list[Path]:
        frame_paths: list[Path] = []
        frames_per_scene = 6
        for index, segment in enumerate(segments):
            for step in range(frames_per_scene):
                progress = step / max(frames_per_scene - 1, 1)
                frame_path = output_dir / f"_video_frame_{index}_{step}.png"
                self._render_frame(str(frame_path), segment, index, len(segments), progress)
                frame_paths.append(frame_path)
        return frame_paths

    def _build_segments(self, answer_text: str) -> list[str]:
        cleaned = " ".join(answer_text.split())
        if not cleaned:
            return ["No answer text was provided."]

        sentences = [sentence.strip() for sentence in cleaned.replace("\n", " ").split(".") if sentence.strip()]
        if len(sentences) <= 1:
            chunks = self._chunk_text(cleaned, 220)
            return chunks[:4] if chunks else [cleaned[:220]]

        headline = sentences[0]
        supporting = ". ".join(sentences[1:3])
        middle = ". ".join(sentences[3:-1])
        takeaway = sentences[-1]

        segments = [headline]
        if supporting:
            segments.append(supporting)
        if middle:
            segments.append(middle)
        if takeaway:
            segments.append(takeaway)
        return [segment[:500] for segment in segments if segment.strip()]

    def _build_narration_text(self, segments: list[str]) -> str:
        narration_parts = ["Here is a creative visual explanation of the answer."]
        for index, segment in enumerate(segments, start=1):
            narration_parts.append(f"Scene {index}: {segment}")
        narration_parts.append("The same content is shown with motion, color, and simple cartoon-style visuals.")
        return " ".join(narration_parts)

    def _estimate_duration_seconds(self, text: str) -> int:
        word_count = max(len(text.split()), 1)
        return max(12, int(math.ceil(word_count / 2.8)))

    def _render_narration_audio(self, narration_path: Path, narration_text: str) -> None:
        engine = pyttsx3.init()
        engine.setProperty("rate", 168)
        engine.setProperty("volume", 1.0)
        engine.save_to_file(narration_text, str(narration_path))
        engine.runAndWait()

    def _chunk_text(self, text: str, max_chars: int) -> list[str]:
        words = text.split()
        chunks: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = word
        if current:
            chunks.append(current)
        return chunks

    def _render_frame(self, frame_path: str, segment_text: str, frame_index: int, frame_count: int, progress: float) -> None:
        width, height = 1280, 720
        image = Image.new("RGB", (width, height), color=(18, 24, 38))
        draw = ImageDraw.Draw(image)

        accent_colors = [(80, 180, 255), (120, 220, 175), (255, 183, 77), (255, 120, 150)]
        accent = accent_colors[frame_index % len(accent_colors)]
        self._draw_background(draw, width, height, accent, frame_index, progress)
        self._draw_panel(draw, (42, 42, width - 42, height - 42), accent)

        title_font = self._load_font(58, bold=True)
        subtitle_font = self._load_font(30, bold=False)
        body_font = self._load_font(40, bold=False)
        footer_font = self._load_font(26, bold=False)

        draw.text((82, 74), "RAG Storyboard", fill=(245, 247, 252), font=title_font)
        draw.text((82, 132), f"Scene {frame_index + 1} of {frame_count}", fill=(185, 196, 214), font=subtitle_font)

        headline = self._compact_text(segment_text, 620)
        wrapped_lines = self._wrap_text(draw, headline, body_font, 610)

        y = 200
        for wrapped in wrapped_lines[:10]:
            draw.text((86, y), wrapped, fill=(240, 243, 248), font=body_font)
            y += 54

        footer = "Same answer, shown with motion, color, and narration."
        draw.text((82, 626), footer, fill=(185, 196, 214), font=footer_font)

        self._draw_cartoon(draw, segment_text, frame_index, progress)

        image.save(frame_path)

    def _draw_background(self, draw: ImageDraw.ImageDraw, width: int, height: int, accent: tuple[int, int, int], frame_index: int, progress: float) -> None:
        for y in range(height):
            ratio = y / max(height - 1, 1)
            red = int(18 + (36 - 18) * ratio)
            green = int(24 + (58 - 24) * ratio)
            blue = int(38 + (78 - 38) * ratio)
            draw.line((0, y, width, y), fill=(red, green, blue))

        wobble = int(28 * math.sin(progress * math.pi * 2))
        draw.ellipse((-180 + wobble, -120, 420 + wobble, 480), fill=accent)
        draw.ellipse((880 - wobble, 448, 1400 - wobble, 980), fill=(255, 255, 255))

        for index in range(4):
            offset = (frame_index * 80 + index * 150 + int(progress * 120)) % width
            draw.rounded_rectangle((offset, 24 + index * 18, offset + 70, 42 + index * 18), radius=10, fill=(255, 255, 255))

    def _draw_panel(self, draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], accent: tuple[int, int, int]) -> None:
        left, top, right, bottom = box
        draw.rounded_rectangle(box, radius=28, fill=(28, 36, 54), outline=accent, width=4)
        draw.rounded_rectangle((left + 12, top + 12, right - 12, bottom - 12), radius=22, outline=(255, 255, 255), width=1)

    def _draw_cartoon(self, draw: ImageDraw.ImageDraw, segment_text: str, frame_index: int, progress: float) -> None:
        lower_text = segment_text.lower()
        pulse = 0.85 + 0.15 * math.sin(progress * math.pi * 2)

        if any(keyword in lower_text for keyword in ["idea", "important", "creative", "design", "build"]):
            self._draw_lightbulb(draw, 880, 170, pulse)
        elif any(keyword in lower_text for keyword in ["search", "retrieve", "find", "query", "look"]):
            self._draw_magnifier(draw, 835, 190, pulse)
        elif any(keyword in lower_text for keyword in ["step", "process", "flow", "pipeline", "sequence"]):
            self._draw_flow(draw, 790, 170, pulse)
        else:
            self._draw_speech_cartoon(draw, 860, 185, pulse, frame_index)

    def _draw_lightbulb(self, draw: ImageDraw.ImageDraw, x: int, y: int, pulse: float) -> None:
        glow = int(42 * pulse)
        draw.ellipse((x - 36 - glow, y - 18 - glow, x + 136 + glow, y + 154 + glow), fill=(255, 212, 92))
        draw.ellipse((x - 10, y - 8, x + 110, y + 112), fill=(250, 241, 160), outline=(33, 33, 33), width=4)
        draw.rectangle((x + 28, y + 102, x + 72, y + 140), fill=(96, 104, 120), outline=(33, 33, 33), width=4)
        draw.line((x + 34, y + 58, x + 46, y + 76), fill=(33, 33, 33), width=4)
        draw.line((x + 70, y + 58, x + 58, y + 76), fill=(33, 33, 33), width=4)
        draw.line((x + 36, y + 28, x + 80, y + 28), fill=(33, 33, 33), width=4)
        self._draw_sparkles(draw, x - 50, y - 35, pulse)

    def _draw_magnifier(self, draw: ImageDraw.ImageDraw, x: int, y: int, pulse: float) -> None:
        size = int(96 * pulse)
        draw.ellipse((x, y, x + size, y + size), fill=(214, 234, 255), outline=(33, 33, 33), width=5)
        draw.line((x + size - 8, y + size - 8, x + size + 72, y + size + 72), fill=(33, 33, 33), width=10)
        draw.line((x + size - 8, y + size - 8, x + size + 68, y + size + 68), fill=(155, 168, 186), width=4)
        draw.ellipse((x + 22, y + 22, x + size - 22, y + size - 22), fill=(130, 180, 255))
        self._draw_sparkles(draw, x - 30, y - 18, pulse)

    def _draw_flow(self, draw: ImageDraw.ImageDraw, x: int, y: int, pulse: float) -> None:
        box_w = int(92 * pulse)
        box_h = int(56 * pulse)
        spacing = int(36 * pulse)
        colors = [(255, 183, 77), (120, 220, 175), (80, 180, 255)]
        for index in range(3):
            box_x = x + index * (box_w + spacing)
            draw.rounded_rectangle((box_x, y, box_x + box_w, y + box_h), radius=16, fill=colors[index], outline=(33, 33, 33), width=4)
            if index < 2:
                arrow_x = box_x + box_w + 8
                draw.line((arrow_x, y + box_h // 2, arrow_x + spacing - 10, y + box_h // 2), fill=(245, 247, 252), width=6)
                draw.polygon([
                    (arrow_x + spacing - 10, y + box_h // 2),
                    (arrow_x + spacing - 28, y + box_h // 2 - 10),
                    (arrow_x + spacing - 28, y + box_h // 2 + 10),
                ], fill=(245, 247, 252))

    def _draw_speech_cartoon(self, draw: ImageDraw.ImageDraw, x: int, y: int, pulse: float, frame_index: int) -> None:
        bob = int(12 * math.sin((frame_index + 1) * 0.75))
        bubble = (x - 20, y - 10 + bob, x + 250, y + 140 + bob)
        draw.rounded_rectangle(bubble, radius=30, fill=(240, 245, 252), outline=(33, 33, 33), width=5)
        draw.polygon([(x + 38, y + 126 + bob), (x + 78, y + 126 + bob), (x + 20, y + 170 + bob)], fill=(240, 245, 252), outline=(33, 33, 33))
        self._draw_sparkles(draw, x + 32, y + 12 + bob, pulse)
        draw.ellipse((x + 34, y + 26 + bob, x + 64, y + 56 + bob), fill=(80, 180, 255), outline=(33, 33, 33), width=3)
        draw.ellipse((x + 92, y + 26 + bob, x + 122, y + 56 + bob), fill=(120, 220, 175), outline=(33, 33, 33), width=3)
        draw.arc((x + 48, y + 48 + bob, x + 128, y + 108 + bob), start=0, end=180, fill=(33, 33, 33), width=4)

    def _draw_sparkles(self, draw: ImageDraw.ImageDraw, x: int, y: int, pulse: float) -> None:
        size = int(10 + 6 * pulse)
        for dx, dy in [(-20, 8), (18, -12), (48, 22)]:
            draw.line((x + dx - size, y + dy, x + dx + size, y + dy), fill=(255, 255, 255), width=3)
            draw.line((x + dx, y + dy - size, x + dx, y + dy + size), fill=(255, 255, 255), width=3)

    def _load_font(self, size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        candidates = [
            r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibrib.ttf" if bold else r"C:\Windows\Fonts\calibri.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\DejaVuSans-Bold.ttf" if bold else r"C:\Windows\Fonts\DejaVuSans.ttf",
        ]
        for candidate in candidates:
            path = Path(candidate)
            if path.exists():
                try:
                    return ImageFont.truetype(str(path), size=size)
                except OSError:
                    continue
        return ImageFont.load_default()

    def _compact_text(self, text: str, limit: int) -> str:
        cleaned = " ".join(text.split())
        return cleaned[:limit].rstrip() + ("..." if len(cleaned) > limit else "")

    def _wrap_text(self, draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
        words = text.split()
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
        box = draw.textbbox((0, 0), text, font=font)
        return box[2] - box[0]
