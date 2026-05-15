from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class NormalizedPayload:
    """Canonical text-first representation used across all modalities."""

    source_type: str
    source_id: str
    chunks: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)
    chunk_metadata: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ReasoningResult:
    """Model output before final modality-specific rendering."""

    answer_text: str
    structured: Dict[str, Any]
    citations: List[Dict[str, Any]]


@dataclass
class PipelineTrace:
    """Execution trace supports observability and future async migration."""

    cpu_heavy_steps: List[str] = field(default_factory=list)
    io_heavy_steps: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
