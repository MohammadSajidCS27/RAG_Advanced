import json
import os
from pathlib import Path

import numpy as np
import pyttsx3

try:
    import speech_recognition as sr
except ImportError:
    sr = None

try:
    import sounddevice as sd
except ImportError:
    sd = None

from app.core.pipeline import SyncPipeline
from app.ingestion.audio_ingestor import AudioIngestor
from app.ingestion.image_ingestor import ImageOcrIngestor
from app.ingestion.pdf_ingestor import PdfIngestor
from app.ingestion.text_ingestor import TextIngestor
from app.ingestion.video_ingestor import VideoIngestor
from app.models.schemas import OutputType
from app.source_store import maybe_auto_reindex_saved_sources, reindex_saved_sources, register_local_file
from app.utils.chunking import split_text


OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

_LOW_INFO_IMAGE_QUERIES = {
    "what is the answer",
    "what is the answer?",
    "what is the answer for that question",
    "what is answer",
    "what is answer?",
    "answer?",
    "answer",
    "solve",
    "solve it",
    "solve this",
}


def pick_mode(prompt: str, options: list[str]) -> str:
    for i, opt in enumerate(options, 1):
        print(f"  [{i}] {opt}")
    while True:
        choice = input(prompt).strip()
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return options[int(choice) - 1]
        print("Invalid choice, try again.")


def _is_low_information_query(query: str) -> bool:
    q = " ".join(query.lower().strip().split())
    if not q:
        return True
    if q in _LOW_INFO_IMAGE_QUERIES:
        return True
    alpha_terms = [t for t in q.replace("?", " ").split() if t.isalpha()]
    return len(alpha_terms) <= 5 and any(w in q for w in {"answer", "solve", "that question", "this question"})


def _enrich_image_query(query: str, extracted_text: str) -> str:
    if not _is_low_information_query(query):
        return query
    normalized = " ".join(extracted_text.split())
    question_candidates = []
    for part in normalized.split("."):
        sentence = part.strip()
        if not sentence:
            continue
        lower = sentence.lower()
        if any(k in lower for k in ("determine", "find", "calculate", "evaluate", "derive", "what is", "what are")):
            question_candidates.append(sentence)

    if question_candidates:
        best = max(question_candidates, key=len)
        return best

    context_hint = normalized[:380]
    if not context_hint:
        return query
    return context_hint


def listen_once_from_mic() -> str:
    if sr is None:
        print("speech_recognition is not installed. Falling back to typed input.")
        return input("Speak mode fallback - type your question: ").strip()

    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            print("Listening... (say 'exit' to quit voice chat)")
            recognizer.adjust_for_ambient_noise(source, duration=0.6)
            audio_data = recognizer.listen(source, timeout=8, phrase_time_limit=20)
    except Exception:
        audio_data = _capture_with_sounddevice(recognizer)
        if audio_data is None:
            print("Microphone is not available. Falling back to typed input.")
            return input("Type your question: ").strip()

    try:
        text = recognizer.recognize_google(audio_data)
        print(f"You said: {text}")
        return text.strip()
    except sr.UnknownValueError:
        print("Could not understand voice. Please try again.")
        return ""
    except sr.RequestError:
        print("Speech service unavailable. Falling back to typed input.")
        return input("Type your question: ").strip()


def _capture_with_sounddevice(recognizer):
    if sd is None:
        return None

    sample_rate = 16_000
    duration_seconds = 8
    try:
        print("Listening with fallback mic driver... speak now.")
        recording = sd.rec(
            int(duration_seconds * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            blocking=True,
        )
        pcm_bytes = np.asarray(recording).astype(np.int16).tobytes()
        return sr.AudioData(pcm_bytes, sample_rate, 2)
    except Exception:
        return None


def get_query_and_payload() -> tuple[str, object | None, str]:
    print("\nInput mode:")
    mode = pick_mode(
        "Choose input mode: ",
        [
            "pdf",
            "text",
            "audio",
            "audio-file",
            "video",
            "json",
            "image",
            "reindex",
        ],
    )

    if mode == "text":
        query = input("\nAsk a question about indexed sources: ").strip()
        return query, None, "single"

    if mode == "audio":
        print("Live one-to-one voice chat is enabled for audio mode.")
        print("No audio file is required. Speak your question directly.")
        query = listen_once_from_mic()
        return query, None, "voice-chat"

    if mode == "audio-file":
        file_path = input("Enter audio file path: ").strip().strip('"')
        if not os.path.exists(file_path):
            print("File not found. Falling back to text input.")
            query = input("Ask a question about indexed sources: ").strip()
            return query, None, "single"

        stored = register_local_file(file_path, "audio", Path(file_path).stem, Path(file_path).name)
        print("Transcribing and indexing audio...")
        ingestor = AudioIngestor()
        payload = ingestor.ingest(
            file_path=stored["stored_path"],
            source_id=Path(file_path).stem,
            metadata={"original_name": Path(file_path).name},
        )
        query = input("Ask question about this audio (blank = summarize): ").strip() or "Summarize this audio"
        return query, payload, "single"

    if mode == "pdf":
        file_path = input("Enter PDF file path: ").strip().strip('"')
        if not os.path.exists(file_path):
            print("File not found. Falling back to text input.")
            query = input("Ask a question about indexed sources: ").strip()
            return query, None, "single"

        stored = register_local_file(file_path, "pdf", Path(file_path).stem, Path(file_path).name)
        ingestor = PdfIngestor()
        payload = ingestor.ingest(
            file_path=stored["stored_path"],
            source_id=Path(file_path).stem,
            metadata={"original_name": Path(file_path).name},
        )
        query = input("Ask question about this PDF (blank = summarize): ").strip() or "Summarize this PDF"
        return query, payload, "single"

    if mode == "video":
        file_path = input("Enter video file path: ").strip().strip('"')
        if not os.path.exists(file_path):
            print("File not found. Falling back to text input.")
            query = input("Ask a question about indexed sources: ").strip()
            return query, None, "single"

        stored = register_local_file(file_path, "video", Path(file_path).stem, Path(file_path).name)
        print("Extracting audio, transcribing, and indexing video...")
        ingestor = VideoIngestor()
        payload = ingestor.ingest(
            file_path=stored["stored_path"],
            source_id=Path(file_path).stem,
            metadata={"original_name": Path(file_path).name},
        )
        query = input("Ask question about this video (blank = summarize): ").strip() or "Summarize this video"
        return query, payload, "single"

    if mode == "image":
        file_path = input("Enter image file path: ").strip().strip('"')
        if not os.path.exists(file_path):
            print("File not found. Falling back to text input.")
            query = input("Ask a question about indexed sources: ").strip()
            return query, None, "single"

        print("Running OCR and indexing image...")
        ingestor = ImageOcrIngestor()
        strategy = "auto"
        include_diagrams = True
        print("Auto image understanding enabled (text + diagrams/tables/figures when available).")
        vision_ok, vision_msg = ingestor.validate_vision_key(file_path)
        if vision_ok:
            print("Vision key check: PASS")
        else:
            print(f"Vision key check: FAIL - {vision_msg}")
        try:
            payload = ingestor.ingest(
                file_path=file_path,
                source_id=Path(file_path).stem,
                metadata={"original_name": Path(file_path).name},
                ocr_strategy=strategy,
                include_diagrams=include_diagrams,
            )
            register_local_file(file_path, "image", Path(file_path).stem, Path(file_path).name)
        except Exception as exc:
            print(f"Image ingestion failed: {exc}")
            print("Falling back to text input mode.")
            query = input("Ask a question about indexed sources: ").strip()
            return query, None, "single"

        while True:
            extracted_text = "\n".join(chunk for chunk in payload.chunks if chunk).strip()
            engine = str(payload.metadata.get("ocr_engine", "unknown")) if payload.metadata else "unknown"
            diagram_engine = str(payload.metadata.get("diagram_engine", "")) if payload.metadata else ""
            has_diagrams = bool(payload.metadata.get("has_diagram_description")) if payload.metadata else False
            diagram_warning = str(payload.metadata.get("diagram_warning", "")) if payload.metadata else ""

            print("\n--- Image Extraction Preview ---")
            diag_label = f" | diagrams: {diagram_engine}" if has_diagrams else " | diagrams: not extracted"
            print(f"OCR engine: {engine}{diag_label} | chunks: {len(payload.chunks)} | total chars: {len(extracted_text)}")
            if diagram_warning:
                print(f"Note: {diagram_warning}")
            print(extracted_text[:500] + ("..." if len(extracted_text) > 500 else ""))
            print("--- End Preview ---\n")
            print("Options: [Y] proceed  [N] skip  [S] show full  [E] edit  [D] add diagram description  [V] retry vision  [T] retry tesseract  [A] retry auto")

            preview_ok = input("Proceed? [Y/n/s/e/d/v/t/a]: ").strip().lower()
            if preview_ok in {"", "y", "yes"}:
                break
            if preview_ok in {"n", "no"}:
                print("Skipping this image. Falling back to text input.")
                query = input("Ask a question about indexed sources: ").strip()
                return query, None, "single"
            if preview_ok in {"s", "show"}:
                print("\n--- Full OCR Text ---")
                print(extracted_text)
                print("--- End Full OCR Text ---\n")
                continue
            if preview_ok in {"e", "edit"}:
                print("Paste corrected OCR text. Type a single line with END to finish:")
                edited_lines: list[str] = []
                while True:
                    line = input()
                    if line.strip() == "END":
                        break
                    edited_lines.append(line)

                edited_text = "\n".join(edited_lines).strip()
                if edited_text:
                    payload.chunks = split_text(edited_text)
                    payload.metadata["ocr_engine"] = "manual-edit"
                    payload.metadata["ocr_strategy"] = "manual-edit"
                    print("Updated OCR text saved for this query.")
                else:
                    print("No text entered. Keeping previous OCR output.")
                continue
            if preview_ok in {"d", "diagram", "diagrams"}:
                print("Re-running with diagram description enabled...")
                include_diagrams = True
                try:
                    payload = ingestor.ingest(
                        file_path=file_path,
                        source_id=Path(file_path).stem,
                        metadata={"original_name": Path(file_path).name},
                        ocr_strategy=strategy,
                        include_diagrams=True,
                    )
                except Exception as exc:
                    print(f"Diagram extraction failed: {exc}")
                continue
            if preview_ok in {"v", "vision", "t", "tesseract", "a", "auto"}:
                strategy = (
                    "vision" if preview_ok in {"v", "vision"}
                    else "tesseract" if preview_ok in {"t", "tesseract"}
                    else "auto"
                )
                print(f"Re-running OCR using {strategy}...")
                try:
                    payload = ingestor.ingest(
                        file_path=file_path,
                        source_id=Path(file_path).stem,
                        metadata={"original_name": Path(file_path).name},
                        ocr_strategy=strategy,
                        include_diagrams=include_diagrams,
                    )
                except Exception as exc:
                    print(f"OCR retry failed: {exc}")
                continue

            print("Invalid option. Please choose Y, N, S, E, D, V, T, or A.")

        query = input("Ask question about this image (blank = explain image text): ").strip() or "Explain this image content"
        query = _enrich_image_query(query, extracted_text)
        return query, payload, "single"

    if mode == "reindex":
        query = input("Ask a question after rebuilding saved sources: ").strip()
        return query, None, "reindex"

    if mode == "json":
        source_mode = pick_mode("JSON source: ", ["file", "inline"])
        if source_mode == "file":
            file_path = input("Enter JSON file path: ").strip().strip('"')
            if not os.path.exists(file_path):
                print("File not found. Falling back to text input.")
                query = input("Ask a question about indexed sources: ").strip()
                return query, None, "single"
            with open(file_path, "r", encoding="utf-8") as f:
                raw_json = f.read()
            source_id = Path(file_path).stem
        else:
            raw_json = input("Paste JSON: ").strip()
            source_id = "inline-json"

        try:
            parsed = json.loads(raw_json)
            normalized = json.dumps(parsed, indent=2)
        except json.JSONDecodeError:
            print("Invalid JSON. Falling back to raw text indexing.")
            normalized = raw_json

        ingestor = TextIngestor()
        payload = ingestor.ingest(text=normalized, source_id=source_id, metadata={"source_type": "json"})
        query = input("Ask question about this JSON (blank = summarize): ").strip() or "Summarize this JSON"
        return query, payload, "single"

    query = input("\nAsk a question about indexed sources: ").strip()
    return query, None, "single"


def speak(text: str) -> None:
    engine = pyttsx3.init()
    engine.setProperty("rate", 170)
    engine.setProperty("volume", 1.0)
    engine.say(text)
    engine.runAndWait()


if __name__ == "__main__":
    pipeline = SyncPipeline()
    auto_reindex = maybe_auto_reindex_saved_sources(pipeline)
    if auto_reindex:
        print(
            f"Auto-reindexed saved sources: {auto_reindex['indexed_sources']} sources, "
            f"{auto_reindex['indexed_chunks']} chunks."
        )
        failed_sources = int(auto_reindex.get("failed_sources", 0))
        if failed_sources > 0:
            print(f"Auto-reindex failures: {failed_sources}")
            first_error = (auto_reindex.get("failures") or [{}])[0]
            if first_error.get("error"):
                print(f"First failure: {first_error.get('error')}")

    def run_and_render(current_query: str, output_type: OutputType, request_metadata: dict) -> None:
        response = pipeline.run(
            query=current_query,
            output_type=output_type,
            top_k=20,
            request_metadata=request_metadata,
        )

        print("\nAnswer:\n")
        if output_type == OutputType.audio:
            print(response.output)
            print("\n[Speaking answer aloud...]")
            speak(str(response.output))
        elif output_type in {OutputType.pdf, OutputType.image, OutputType.video}:
            print(f"Output saved to: {response.output}")
        else:
            print(response.output)

        print("\nCitations:\n")
        for citation in response.citations:
            source_label = citation.get("source_name") or citation.get("source_id")
            page = citation.get("page")
            page_info = f"  page {page}" if page else ""
            print(f"  source: {source_label}  score: {citation.get('score', 0):.4f}{page_info}")

    while True:
        print("\nOutput mode:")
        out_mode = pick_mode("Choose output mode: ", ["text", "audio", "json", "pdf", "image", "video"])
        output_type = OutputType(out_mode)

        print("\nReasoning mode:")
        reasoning_mode = pick_mode("Choose reasoning mode: ", ["auto", "strict", "guided"])

        request_metadata: dict = {}
        request_metadata["reasoning_mode"] = reasoning_mode
        if output_type == OutputType.pdf:
            request_metadata["output_path"] = str(OUTPUT_DIR / "answer_report.pdf")
        elif output_type == OutputType.image:
            request_metadata["output_path"] = str(OUTPUT_DIR / "answer_visual.png")
        elif output_type == OutputType.video:
            request_metadata["output_path"] = str(OUTPUT_DIR / "answer_video.mp4")
            request_metadata["duration_seconds"] = 12

        query, ingest_payload, interaction_mode = get_query_and_payload()
        if not query:
            print("Empty query. Please try again.")
            continue

        if interaction_mode == "reindex":
            rebuild_result = reindex_saved_sources(pipeline, rebuild=True)
            print(
                f"Rebuilt saved sources: {rebuild_result['indexed_sources']} sources, "
                f"{rebuild_result['indexed_chunks']} chunks, skipped {rebuild_result['skipped_sources']}, "
                f"failed {rebuild_result.get('failed_sources', 0)}."
            )
            failures = rebuild_result.get("failures") or []
            if failures:
                print(f"First failure: {failures[0].get('error', 'unknown error')}")

        if ingest_payload is not None:
            index_result = pipeline.index_payload(ingest_payload)
            print(f"Indexed input chunks: {index_result.get('indexed_chunks', 0)}")
            request_metadata["source_id_filter"] = ingest_payload.source_id
            request_metadata["allow_global_fallback"] = True
            print(f"Scoped retrieval to source: {ingest_payload.source_id}")
            print("Guided/auto modes may expand to all indexed sources if local evidence is weak.")

        run_and_render(query, output_type, request_metadata)

        if interaction_mode == "voice-chat":
            while True:
                next_query = listen_once_from_mic()
                if not next_query:
                    continue
                if next_query.lower() in {"exit", "quit", "stop", "bye"}:
                    print("Voice chat ended.")
                    break
                run_and_render(next_query, output_type, request_metadata)

        again = input("\nStart a new request with fresh modes? [Y/n]: ").strip().lower()
        if again in {"n", "no", "exit", "quit"}:
            print("Chat ended.")
            break

