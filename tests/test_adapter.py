"""Tests for medical.adapter — the Protocol and the name→adapter registry."""
import pytest

from medical import adapter as adapter_mod
from medical.schema import ImageInput, StructuredFindings


class _FakeAdapter:
    name = "fake"

    def preprocess(self, image_bytes: bytes) -> list[ImageInput]:
        return [ImageInput(b64="AAAA", label="fake")]

    def prompt(self, question: str | None) -> str:
        return f"q={question}"

    def parse(self, vlm_text: str) -> StructuredFindings:
        return StructuredFindings(modality="fake", adapter="fake")


def test_register_and_get_adapter():
    adapter_mod.register("fake", _FakeAdapter())
    a = adapter_mod.get_adapter("fake")
    assert a.name == "fake"
    assert a.preprocess(b"x")[0].b64 == "AAAA"
    assert a.prompt("hi") == "q=hi"
    assert a.parse("t").adapter == "fake"


def test_get_adapter_unknown_raises():
    with pytest.raises(adapter_mod.UnknownModalityError):
        adapter_mod.get_adapter("definitely-not-a-modality")


def test_real_modalities_are_registered():
    """importing medical.adapters registers chest_xray, ct_slice, fundus."""
    from medical import adapters  # noqa: F401  (triggers registration side effects)
    for name in ("chest_xray", "ct_slice", "fundus"):
        a = adapter_mod.get_adapter(name)
        assert a.name == name