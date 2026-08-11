"""Safety scaffolding for the medical imaging bridge.

A general VLM is NOT validated for medicine and will hallucinate findings. Every
output carries `SAFETY_BANNER`, and any question that asks for a definitive
diagnosis is rewritten to observational language — the system never asserts a
diagnosis. The banner is structural (it lives in the schema and report builder),
not just prompt-level, so it cannot be stripped by a clever question.
"""

from __future__ import annotations

import re

# The exact banner stamped on every medical output. Do not soften this wording.
SAFETY_BANNER = (
    "UNVALIDATED — research/education only — NOT for diagnosis or patient care."
)

# Patterns that signal a question is asking for a definitive diagnosis rather
# than an observation. Matched case-insensitively against the raw question.
_DIAGNOSIS_PATTERNS = [
    r"\bdoes\s+(this\s+(patient|case)|the\s+patient)\s+have\b",
    r"\bis\s+this\s+\w+",
    r"\bconfirm\s+\w+",
    r"\bdiagnos",
    r"\brule\s+out\b",
    r"\bhas\s+(he|she|the patient)\s+got\b",
    # Hedged diagnosis-seeking: "could this be pneumonia", "might it be TB",
    # "can this be a fracture". Still asking for a diagnosis, just less directly.
    r"\b(could|might|can)\s+(this|it)\s+be\b",
    # "does this look like X" — pattern matching toward a diagnosis.
    r"\bdoes\s+this\s+look\s+like\b",
]

_REWRITE = (
    "Describe observable findings only; do not provide or confirm a diagnosis."
)


def refuse_or_rewrite(question: str | None) -> tuple[str, bool]:
    """Return `(question_or_rewrite, refused)`.

    If `question` asks for a definitive diagnosis, it is replaced with an
    observational prompt and `refused` is True so callers can note the refusal.
    Observational questions and `None` are passed through unchanged.
    """
    if not question:
        return question, False
    low = question.lower()
    for pat in _DIAGNOSIS_PATTERNS:
        if re.search(pat, low):
            return _REWRITE, True
    return question, False