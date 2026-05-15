from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class InputType(str, Enum):
    text = "text"
    pdf = "pdf"
    image = "image"
    audio = "audio"
    video = "video"
    database = "database"
    api = "api"


class OutputType(str, Enum):
    text = "text"
    json = "json"
    pdf = "pdf"
    image = "image"
    audio = "audio"
    video = "video"


class ReasoningMode(str, Enum):
    auto = "auto"
    strict = "strict"
    guided = "guided"


class IngestedChunk(BaseModel):
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievalChunk(BaseModel):
    id: str
    content: str
    score: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ProcessRequest(BaseModel):
    input_type: InputType
    output_type: OutputType
    query: str = Field(description="User intent or question.")
    session_id: Optional[str] = None
    reasoning_mode: ReasoningMode = ReasoningMode.auto
    metadata: Dict[str, Any] = Field(default_factory=dict)
    top_k: int = 5


class ProcessResponse(BaseModel):
    output_type: OutputType
    output: Any
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    trace: Dict[str, Any] = Field(default_factory=dict)


class TextIngestRequest(BaseModel):
    text: str
    source_id: str = "text-inline"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DatabaseIngestRequest(BaseModel):
    source_name: str
    connection_uri: str
    query: str
    source_kind: str = Field(description="sql or nosql")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ApiIngestRequest(BaseModel):
    source_name: str
    url: str
    method: str = "GET"
    headers: Dict[str, str] = Field(default_factory=dict)
    payload: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
