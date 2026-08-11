"""Tests for medical.safety — the banner constant and diagnosis-prompt rewriting."""
from medical import safety


def test_banner_is_present_and_unmissable():
    assert "UNVALIDATED" in safety.SAFETY_BANNER
    assert "research/education" in safety.SAFETY_BANNER
    assert "NOT for diagnosis" in safety.SAFETY_BANNER


def test_refuse_or_rewrite_passes_observational_question():
    q, refused = safety.refuse_or_rewrite("Describe any opacity in the right lower lobe.")
    assert refused is False
    assert q == "Describe any opacity in the right lower lobe."


def test_refuse_or_rewrite_rewrites_diagnosis_question():
    q, refused = safety.refuse_or_rewrite("Does this patient have pneumonia?")
    assert refused is True
    assert "diagnosis" not in q.lower() or "do not" in q.lower()
    assert "observ" in q.lower() or "finding" in q.lower()


def test_refuse_or_rewrite_handles_none():
    q, refused = safety.refuse_or_rewrite(None)
    assert refused is False
    assert q is None


def test_refuse_or_rewrite_catches_is_this_pattern():
    q, refused = safety.refuse_or_rewrite("Is this TB?")
    assert refused is True


def test_refuse_or_rewrite_catches_hedged_could_this_be():
    q, refused = safety.refuse_or_rewrite("Could this be pneumonia?")
    assert refused is True


def test_refuse_or_rewrite_catches_hedged_might_it_be():
    q, refused = safety.refuse_or_rewrite("Might it be a fracture?")
    assert refused is True


def test_refuse_or_rewrite_catches_can_this_be():
    q, refused = safety.refuse_or_rewrite("Can this be atelectasis?")
    assert refused is True


def test_refuse_or_rewrite_catches_does_this_look_like():
    q, refused = safety.refuse_or_rewrite("Does this look like consolidation?")
    assert refused is True


def test_refuse_or_rewrite_passes_could_you_describe():
    # "could" alone is not diagnosis-seeking — only "could this/it be" is.
    q, refused = safety.refuse_or_rewrite("Could you describe the lung fields?")
    assert refused is False
    assert q == "Could you describe the lung fields?"