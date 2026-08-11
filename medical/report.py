"""Presentation layer: StructuredFindings -> JSON string / human-readable text.

Pure functions, no I/O. The banner is always present because
`StructuredFindings.safety_banner` defaults to `SAFETY_BANNER`; these helpers
additionally guarantee it is the last line of the free-text report.
"""

from __future__ import annotations

from .schema import Finding, StructuredFindings, SAFETY_BANNER


def build(findings: StructuredFindings) -> str:
    """Return a pretty JSON string of the full findings object (banner included)."""
    return findings.model_dump_json(indent=2)


def free_text(findings: StructuredFindings) -> str:
    """Return a human-readable report that always ends with the safety banner."""
    lines: list[str] = []
    lines.append(f"Modality: {findings.modality}  (adapter: {findings.adapter})")
    if findings.parse_error:
        lines.append("NOTE: parsing failed; see findings and free_text_report.")
    for f in findings.findings:
        loc = f" at {f.location}" if f.location else ""
        lines.append(f"- {f.name}{loc}: {f.observation}  [{f.confidence_note}]")
    if findings.free_text_report:
        lines.append("")
        lines.append(findings.free_text_report)
    lines.append("")
    lines.append(SAFETY_BANNER)
    return "\n".join(lines)


def error_findings(
    adapter_name: str,
    error_name: str,
    observation: str,
    *,
    modality: str = "",
    free_text: str = "",
) -> StructuredFindings:
    """Construct a StructuredFindings that records a pipeline error, banner included."""
    return StructuredFindings(
        modality=modality or adapter_name,
        adapter=adapter_name,
        findings=[Finding(name=error_name, observation=observation)],
        free_text_report=free_text,
        parse_error=True,
    )