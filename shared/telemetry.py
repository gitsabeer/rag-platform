import uuid
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

from pydantic import BaseModel, Field

# Ensure you have langchain-core installed: pip install langchain-core
try:
    from langchain_core.callbacks import BaseCallbackHandler
except ImportError:
    BaseCallbackHandler = object  # Fallback for compilation if not installed

def now_utc():
    return datetime.now(timezone.utc)

class StageLatency(BaseModel):
    stage_name: str
    duration_ms: float

class ModelUsage(BaseModel):
    stage: str
    model_name: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

class RAGLogEntry(BaseModel):
    """Data model that captures all request metrics across the app."""
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str | None = None
    user_id: str | None = None
    timestamp: datetime = Field(default_factory=now_utc)
    
    # Core RAG Data
    query: str = ""
    retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    final_answer: str | None = None
    
    # Telemetry
    latencies: list[StageLatency] = Field(default_factory=list)
    models_used: list[ModelUsage] = Field(default_factory=list)
    
    # Feedback
    user_feedback: int | None = None
    feedback_notes: str | None = None

    @property
    def total_prompt_tokens(self) -> int:
        return sum(m.prompt_tokens for m in self.models_used)

    @property
    def total_completion_tokens(self) -> int:
        return sum(m.completion_tokens for m in self.models_used)

    @property
    def total_tokens(self) -> int:
        return sum(
            (m.total_tokens or (m.prompt_tokens + m.completion_tokens))
            for m in self.models_used
        )


class RAGTelemetryHandler(BaseCallbackHandler):
    """
    LangChain Callback Handler that automatically listens to LangChain events
    and populates a RAGLogEntry without needing manual decorators or context variables.
    """
    def __init__(self, tenant_id: str | None = None, user_id: str | None = None):
        self.log_entry = RAGLogEntry(tenant_id=tenant_id, user_id=user_id)
        self._start_times: Dict[str, float] = {}

    def record_stage(self, stage_name: str, duration_ms: float) -> None:
        self.log_entry.latencies.append(
            StageLatency(stage_name=stage_name, duration_ms=round(float(duration_ms), 3))
        )

    def record_model(
        self,
        stage: str,
        model_name: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
    ) -> None:
        if model_name:
            resolved_total = total_tokens or (prompt_tokens + completion_tokens)
            self.log_entry.models_used.append(
                ModelUsage(
                    stage=stage,
                    model_name=model_name,
                    prompt_tokens=int(prompt_tokens or 0),
                    completion_tokens=int(completion_tokens or 0),
                    total_tokens=int(resolved_total or 0),
                )
            )

    def on_chain_start(self, serialized: Dict[str, Any], inputs: Dict[str, Any], run_id: uuid.UUID, **kwargs: Any) -> Any:
        self._start_times[str(run_id)] = time.perf_counter()
        
        # Attempt to extract the initial user query
        if isinstance(inputs, dict):
            for key in ["query", "question", "input", "messages"]:
                if key in inputs and not self.log_entry.query:
                    self.log_entry.query = str(inputs[key])
                    break

    def on_chain_end(self, outputs: Dict[str, Any], run_id: uuid.UUID, **kwargs: Any) -> Any:
        run_id_str = str(run_id)
        if run_id_str in self._start_times:
            duration = (time.perf_counter() - self._start_times.pop(run_id_str)) * 1000
            self.log_entry.latencies.append(StageLatency(stage_name="chain_execution", duration_ms=duration))
            
        # Attempt to extract the final generated answer
        if isinstance(outputs, dict):
            for key in ["answer", "result", "output", "content"]:
                if key in outputs:
                    self.log_entry.final_answer = str(outputs[key])
                    break
        elif isinstance(outputs, str):
            self.log_entry.final_answer = outputs

    def on_llm_start(self, serialized: Dict[str, Any], prompts: List[str], run_id: uuid.UUID, **kwargs: Any) -> Any:
        self._start_times[str(run_id)] = time.perf_counter()
        
        # Extract model name
        model_name = "unknown_model"
        if "invocation_params" in kwargs and "model_name" in kwargs["invocation_params"]:
            model_name = kwargs["invocation_params"]["model_name"]
        elif serialized and "kwargs" in serialized and "model" in serialized["kwargs"]:
            model_name = serialized["kwargs"]["model"]
            
        self.log_entry.models_used.append(ModelUsage(stage="generation", model_name=model_name))

    def on_llm_end(self, response: Any, run_id: uuid.UUID, **kwargs: Any) -> Any:
        run_id_str = str(run_id)
        if run_id_str in self._start_times:
            duration = (time.perf_counter() - self._start_times.pop(run_id_str)) * 1000
            self.log_entry.latencies.append(StageLatency(stage_name="llm_generation", duration_ms=duration))
            
        # Extract answer directly from LLM output if not caught by chain
        try:
            if not self.log_entry.final_answer and response.generations:
                self.log_entry.final_answer = response.generations[0][0].text
        except Exception:
            pass

    def on_retriever_start(self, serialized: Dict[str, Any], query: str, run_id: uuid.UUID, **kwargs: Any) -> Any:
        self._start_times[str(run_id)] = time.perf_counter()
        if not self.log_entry.query:
             self.log_entry.query = query

    def on_retriever_end(self, documents: List[Any], run_id: uuid.UUID, **kwargs: Any) -> Any:
        run_id_str = str(run_id)
        if run_id_str in self._start_times:
            duration = (time.perf_counter() - self._start_times.pop(run_id_str)) * 1000
            self.log_entry.latencies.append(StageLatency(stage_name="retrieval", duration_ms=duration))
            
        for doc in documents:
            self.log_entry.retrieved_chunks.append({
                "page_content": getattr(doc, "page_content", ""),
                "metadata": getattr(doc, "metadata", {})
            })
