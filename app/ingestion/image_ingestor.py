import base64
import os
import re
import shutil
from pathlib import Path

from PIL import Image
from PIL import ImageFilter
from PIL import ImageOps
import pytesseract
from openai import OpenAI

from app.config import settings
from app.core.interfaces import Ingestor
from app.core.types import NormalizedPayload
from app.utils.chunking import split_text


class ImageOcrIngestor(Ingestor):
    """OCR converts visual text into retrievable chunks for multimodal RAG."""

    def __init__(self) -> None:
        self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url or None)
        self.vision_provider = self._infer_vision_provider()
        self.vision_base_url = self._resolve_vision_base_url()

        if settings.vision_api_key:
            self.vision_client = OpenAI(
                api_key=settings.vision_api_key,
                base_url=self.vision_base_url or None,
            )
            preferred = self._resolve_preferred_vision_model()
            fallbacks = [preferred, *self._vision_model_fallbacks()]
            # Keep order while de-duplicating.
            self.vision_models = list(dict.fromkeys([m for m in fallbacks if m]))
        else:
            self.vision_client = self.client
            self.vision_models = [settings.chat_model]

    def _infer_vision_provider(self) -> str:
        base_url = (settings.vision_base_url or "").lower()
        api_key = (settings.vision_api_key or "").strip()
        if "groq.com" in base_url or api_key.startswith("gsk_"):
            return "groq"
        if "generativelanguage.googleapis.com" in base_url or api_key.startswith("AIza"):
            return "gemini"
        return "openai"

    def _resolve_vision_base_url(self) -> str:
        if self.vision_provider == "groq":
            return "https://api.groq.com/openai/v1"
        return settings.vision_base_url

    def _resolve_preferred_vision_model(self) -> str:
        explicit = (settings.vision_model or "").strip()
        if self.vision_provider == "groq":
            if explicit and any(token in explicit.lower() for token in ["llama", "meta-"]):
                return explicit
            return self._default_vision_model()
        if explicit:
            return explicit
        return self._default_vision_model()

    def _default_vision_model(self) -> str:
        if self.vision_provider == "groq":
            return "meta-llama/llama-4-scout-17b-16e-instruct"
        if self.vision_provider == "gemini":
            return "gemini-2.5-flash"
        return settings.chat_model or "gpt-4o-mini"

    def _vision_model_fallbacks(self) -> list[str]:
        if self.vision_provider == "groq":
            return [
                "meta-llama/llama-4-scout-17b-16e-instruct",
            ]
        if self.vision_provider == "gemini":
            return [
                "gemini-2.5-flash",
                "gemini-2.0-flash",
                "gemini-1.5-flash",
            ]
        return ["gpt-4o-mini", "gpt-4o"]

    def _resolve_tesseract_cmd(self) -> str | None:
        env_cmd = os.getenv("TESSERACT_CMD", "").strip()
        if env_cmd and Path(env_cmd).exists():
            return env_cmd

        path_cmd = shutil.which("tesseract")
        if path_cmd:
            return path_cmd

        candidates = [
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
            Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe",
        ]
        for candidate in candidates:
            if candidate.exists():
                return str(candidate)
        return None

    def _mime_type_for(self, file_path: str) -> str:
        ext = Path(file_path).suffix.lower()
        if ext in {".jpg", ".jpeg"}:
            return "image/jpeg"
        if ext == ".webp":
            return "image/webp"
        if ext == ".bmp":
            return "image/bmp"
        if ext == ".gif":
            return "image/gif"
        return "image/png"

    def _vision_call(self, file_path: str, prompt: str) -> str:
        """Send an image to the vision LLM with a given text prompt."""
        mime_type = self._mime_type_for(file_path)
        image_b64 = base64.b64encode(Path(file_path).read_bytes()).decode("ascii")
        data_url = f"data:{mime_type};base64,{image_b64}"

        last_exc: Exception | None = None
        for model_name in self.vision_models:
            try:
                completion = self.vision_client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": data_url}},
                            ],
                        }
                    ],
                    temperature=0,
                    timeout=settings.request_timeout_seconds,
                )
                return (completion.choices[0].message.content or "").strip()
            except Exception as exc:
                last_exc = exc
                # Try next candidate when model is unavailable.
                if "not found" in str(exc).lower() or "not supported" in str(exc).lower():
                    continue
                raise

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No vision model candidates configured.")

    def _extract_with_vision_llm(self, file_path: str) -> str:
        return self._vision_call(
            file_path,
            "Transcribe every visible printed line from this image exactly as seen, in reading order. "
            "Do not solve, explain, summarize, or add any step-by-step reasoning. "
            "Return plain text only, preserving the original line breaks as closely as possible.",
        )

    def _describe_diagrams_with_vision(self, file_path: str) -> str:
        """Ask the vision LLM to describe any diagrams, figures, graphs, or circuits in the image."""
        return self._vision_call(
            file_path,
            "Look at this image and detect visual elements (diagram/figure/graph/circuit/table). "
            "Return EXACTLY in this format:\n"
            "HAS_DIAGRAM: YES or NO\n"
            "DIAGRAM_DESCRIPTION: <concise description of the visual elements, labels, axes, components, arrows, table structure>\n"
            "If none are present, set HAS_DIAGRAM: NO and keep DIAGRAM_DESCRIPTION empty.",
        )

    def _parse_diagram_description(self, raw: str) -> str:
        if not raw:
            return ""
        text = raw.strip()
        has_match = re.search(r"HAS_DIAGRAM\s*:\s*(YES|NO)", text, re.IGNORECASE)
        desc_match = re.search(r"DIAGRAM_DESCRIPTION\s*:\s*(.*)", text, re.IGNORECASE | re.DOTALL)

        if has_match and has_match.group(1).upper() == "NO":
            return ""

        if desc_match:
            desc = " ".join(desc_match.group(1).split())
            return desc

        # Fallback: support older prompt styles with [DIAGRAM: ...]
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        blocks = [line for line in lines if "[diagram:" in line.lower()]
        if blocks:
            merged = " ".join(blocks)
            merged = re.sub(r"\[/?diagram:?", "", merged, flags=re.IGNORECASE).strip(" ]")
            return " ".join(merged.split())
        return ""

    def _vision_supports_images(self, file_path: str) -> tuple[bool, str]:
        """Quick probe to check if the configured vision endpoint actually accepts images."""
        try:
            result = self._vision_call(file_path, "Reply with the single word YES if you can see this image.")
            # Endpoint works if it says YES or any affirmative, fails silently if it returns a refusal.
            lower = result.lower()
            refuses = any(phrase in lower for phrase in [
                "unable to view", "cannot view", "can't view",
                "no image", "don't see", "not able to",
            ])
            if refuses:
                return False, "Vision model responded but did not accept image content."
            return True, ""
        except Exception as exc:
            return False, self._classify_vision_error(exc)

    def _classify_vision_error(self, exc: Exception) -> str:
        msg = str(exc)
        lower = msg.lower()

        if "api key expired" in lower or "api_key_invalid" in lower or "invalid api key" in lower:
            return "Vision API key is invalid/expired. Update VISION_API_KEY in .env and restart the app."
        if "402" in lower:
            if self.vision_provider == "groq":
                return "Groq vision request failed with 402. Check Groq credits/billing and model access."
            return "Vision provider returned 402. Check billing/credits for the configured key."
        if "quota" in lower or "429" in lower:
            return "Vision quota exceeded on provider. Check billing/limits for your vision model key."
        if "not found" in lower or "not supported" in lower:
            return "Configured vision model is unavailable for this endpoint/version."
        if "401" in lower or "403" in lower:
            return "Vision API authentication failed (401/403). Verify key permissions/project access."
        return f"Vision endpoint error: {msg[:220]}"

    def validate_vision_key(self, file_path: str) -> tuple[bool, str]:
        """Validate whether vision API config is usable for this image path."""
        if not settings.vision_api_key:
            return False, "VISION_API_KEY is missing in .env."
        if not settings.vision_base_url:
            return False, "VISION_BASE_URL is missing in .env."
        return self._vision_supports_images(file_path)

    def _deskew(self, image: Image.Image) -> Image.Image:
        """Correct rotation using Tesseract OSD (helps with mobile camera shots)."""
        try:
            osd = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT)
            angle = int(osd.get("rotate", 0))
            if angle != 0:
                return image.rotate(-angle, expand=True)
        except Exception:
            pass
        return image

    def _build_ocr_variants(self, image: Image.Image) -> list[Image.Image]:
        """Create a small set of preprocessing variants for harder scans/photos."""
        # Correct rotation before OCR (critical for mobile camera shots).
        image = self._deskew(image)

        rgb = image.convert("RGB")
        gray = ImageOps.grayscale(rgb)
        boosted = ImageOps.autocontrast(gray)
        denoised = boosted.filter(ImageFilter.MedianFilter(size=3))
        binary = denoised.point(lambda p: 255 if p > 160 else 0)

        # Upscale to improve OCR of smaller fonts.
        w, h = rgb.size
        upscaled = rgb.resize((max(1, w * 2), max(1, h * 2)), Image.Resampling.LANCZOS)

        # Add explicit rotation candidates for upside-down / sideways captures.
        rotated_90 = rgb.rotate(90, expand=True)
        rotated_180 = rgb.rotate(180, expand=True)
        rotated_270 = rgb.rotate(270, expand=True)

        return [rgb, gray, boosted, binary, upscaled, rotated_90, rotated_180, rotated_270]

    def _extract_with_tesseract(self, image: Image.Image) -> str:
        variants = self._build_ocr_variants(image)
        configs = ["--oem 3 --psm 6", "--oem 3 --psm 11", "--oem 3 --psm 3"]
        best_text = ""
        best_score = -1.0

        for variant in variants:
            for cfg in configs:
                text = (pytesseract.image_to_string(variant, config=cfg) or "").strip()
                score = self._score_text_quality(text)
                if score > best_score:
                    best_score = score
                    best_text = text

        return best_text

    def _score_text_quality(self, text: str) -> float:
        """Heuristic quality score to prefer cleaner OCR output."""
        if not text:
            return 0.0

        normalized = text.strip()
        char_len = len(normalized)
        words = re.findall(r"[A-Za-z0-9]+", normalized)
        word_count = len(words)

        # Longer text is usually better, but cap this to avoid runaway weighting.
        length_score = min(char_len, 1200) / 1200.0
        word_score = min(word_count, 220) / 220.0

        # Penalize suspiciously long merged tokens and repeated gibberish patterns.
        long_tokens = sum(1 for w in words if len(w) >= 16)
        repeated_patterns = len(re.findall(r"([a-zA-Z]{2,4})\1{1,}", normalized.lower()))
        # Penalize noisy OCR outputs with too many non-word symbols.
        non_word_chars = sum(1 for ch in normalized if not ch.isalnum() and not ch.isspace())
        noise_ratio = non_word_chars / max(char_len, 1)

        # Reward structure commonly seen in exam text/options.
        option_markers = len(re.findall(r"\([A-D]\)", normalized))
        symbol_markers = len(re.findall(r"[=><()\[\]/^]", normalized))

        penalty = (long_tokens * 0.03) + (repeated_patterns * 0.08) + (noise_ratio * 0.35)
        reward = (option_markers * 0.04) + min(symbol_markers, 40) * 0.003

        return max(0.0, (0.45 * length_score) + (0.35 * word_score) + reward - penalty)

    def ingest(
        self,
        *,
        file_path: str,
        source_id: str,
        metadata: dict | None = None,
        **kwargs,
    ) -> NormalizedPayload:
        ocr_strategy = str(kwargs.get("ocr_strategy", "auto")).strip().lower()
        include_diagrams = bool(kwargs.get("include_diagrams", False))
        if ocr_strategy not in {"auto", "tesseract", "vision"}:
            ocr_strategy = "auto"

        tesseract_cmd = self._resolve_tesseract_cmd()
        image = Image.open(file_path)
        extracted_text = ""
        ocr_engine = "tesseract"

        # ── Text extraction ────────────────────────────────────────────────
        tesseract_text = ""
        vision_text = ""
        vision_text_error = ""

        if ocr_strategy in {"auto", "tesseract"} and tesseract_cmd is not None:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
            tesseract_text = self._extract_with_tesseract(image)

        if ocr_strategy in {"auto", "vision"}:
            try:
                vision_text = self._extract_with_vision_llm(file_path)
            except Exception as exc:
                vision_text_error = str(exc)
                if ocr_strategy == "vision":
                    raise RuntimeError(f"Vision OCR failed: {exc}") from exc

        if ocr_strategy == "tesseract":
            extracted_text = tesseract_text
            ocr_engine = "tesseract"
        elif ocr_strategy == "vision":
            extracted_text = vision_text
            ocr_engine = "llm-vision"
        else:
            t_score = self._score_text_quality(tesseract_text)
            v_score = self._score_text_quality(vision_text)
            # In auto mode, prefer vision when available for difficult scans and mixed visual content.
            prefer_vision = vision_text and (
                v_score >= (t_score - 0.10)
                or t_score < 0.32
                or include_diagrams
            )
            if prefer_vision:
                extracted_text = vision_text
                ocr_engine = "llm-vision"
            else:
                extracted_text = tesseract_text or vision_text
                ocr_engine = "tesseract" if tesseract_text else "llm-vision"

        if not extracted_text and tesseract_cmd is None and not vision_text:
            raise RuntimeError(
                "Image OCR is unavailable: Tesseract is not installed and vision extraction did not return text. "
                "Install Tesseract OCR (or set TESSERACT_CMD) and ensure model endpoint supports image input."
            )

        # ── Diagram / visual description ───────────────────────────────────
        diagram_description = ""
        diagram_engine = ""
        diagram_warning = ""
        vision_ok = False
        vision_reason = ""

        if include_diagrams:
            # If text-vision call already worked, no need for a second probe.
            vision_ok = bool(vision_text)
            if not vision_ok:
                vision_ok, vision_reason = self._vision_supports_images(file_path)
            if vision_ok:
                try:
                    raw_vision = self._describe_diagrams_with_vision(file_path)
                    parsed_diagram = self._parse_diagram_description(raw_vision)
                    if parsed_diagram:
                        diagram_description = f"[DIAGRAM: {parsed_diagram}]"
                        diagram_engine = "llm-vision"
                except Exception as exc:
                    vision_ok = False
                    vision_reason = self._classify_vision_error(exc)

            if not vision_ok:
                if not vision_reason and vision_text_error:
                    vision_reason = vision_text_error[:220]
                diagram_warning = (
                    "Vision LLM is not available on this endpoint. "
                    f"{vision_reason} "
                    "Automatic diagram description is disabled; use [E] edit to add a manual diagram summary."
                )
                diagram_engine = "unavailable"

        # ── Assemble final content ─────────────────────────────────────────
        parts: list[str] = []
        if extracted_text.strip():
            parts.append(extracted_text.strip())
        elif not include_diagrams:
            raise RuntimeError(
                "No readable text could be extracted from the image. "
                "If the image contains only diagrams, re-run with diagram extraction enabled."
            )

        if diagram_description:
            parts.append(diagram_description)

        if not parts:
            raise RuntimeError("No content could be extracted from the image.")

        full_content = "\n\n".join(parts)
        chunks = split_text(full_content)

        return NormalizedPayload(
            source_type="image",
            source_id=source_id,
            chunks=chunks,
            metadata={
                "file_name": Path(file_path).name,
                "ocr_engine": ocr_engine,
                "ocr_strategy": ocr_strategy,
                "diagram_engine": diagram_engine,
                "has_diagram_description": bool(diagram_description),
                "diagram_warning": diagram_warning,
                **(metadata or {}),
            },
        )
