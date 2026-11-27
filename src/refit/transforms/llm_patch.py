"""LLM-assisted patch generation (used only after deterministic codemods)."""

from pydantic import BaseModel, Field

from refit.llm import LLMProvider, LLMTelemetry
from refit.models import Evidence, Patch, Task
from refit.prompts import delimit_untrusted, load_prompt
from refit.rag import validate_citations


class TransformerOutput(BaseModel):
    """Structured output schema for the Transformer LLM call."""

    sufficient_evidence: bool = True
    diff: str = ""
    rationale: str = ""
    citations: list[str] = Field(default_factory=list)


def generate_llm_patch(
    *,
    provider: LLMProvider,
    task: Task,
    code_context: str,
    evidence: list[Evidence],
    failure_feedback: str = "",
) -> tuple[Patch | None, LLMTelemetry]:
    """Generate a candidate Patch using LLMProvider with delimited context and citation check."""
    version, system_prompt = load_prompt("transformer_v1")
    evidence_block = "\n\n".join(f"[{ev.locator} | v{ev.version}]\n{ev.text}" for ev in evidence)
    user_parts = [
        f"Task ID: {task.id}",
        f"Finding IDs: {', '.join(task.finding_ids)}",
        delimit_untrusted("target_code", code_context),
        delimit_untrusted("retrieved_evidence", evidence_block),
    ]
    if failure_feedback:
        user_parts.append(delimit_untrusted("previous_failure", failure_feedback))

    result = provider.complete_structured(
        system_prompt=system_prompt,
        user_prompt="\n\n".join(user_parts),
        prompt_version=version,
        response_model=TransformerOutput,
    )
    out = result.output
    if not out.sufficient_evidence or not out.diff.strip():
        return None, result.telemetry

    valid_citations = validate_citations(out.citations, evidence)
    patch = Patch(
        task_id=task.id,
        diff=out.diff,
        rationale=out.rationale,
        citations=valid_citations,
        generator=f"llm:{provider.model_name}",
    )
    return patch, result.telemetry
