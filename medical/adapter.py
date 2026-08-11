"""The ModalityAdapter interface and the name→adapter registry.

The Protocol is the linchpin: the MCP tool and the batch runner select an adapter
by name and call preprocess → prompt → parse, with no knowledge of the modality.
New adapters (including future specialized validated models) register themselves
and need zero changes from any consumer.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .schema import ImageInput, StructuredFindings


class UnknownModalityError(KeyError):
    """Raised by get_adapter when no adapter is registered for a name."""


@runtime_checkable
class ModalityAdapter(Protocol):
    name: str

    def preprocess(self, image_bytes: bytes) -> list[ImageInput]:
        """bytes -> one or more VLM-ready image inputs (tile/slice/resize/normalize)."""
        ...

    def prompt(self, question: str | None) -> str:
        """Modality-specific prompt, with the safety preamble baked in."""
        ...

    def parse(self, vlm_text: str) -> StructuredFindings:
        """VLM free text -> validated StructuredFindings (or a parse_error object)."""
        ...


_REGISTRY: dict[str, ModalityAdapter] = {}


def register(name: str, adapter: ModalityAdapter) -> None:
    _REGISTRY[name] = adapter


def get_adapter(name: str) -> ModalityAdapter:
    try:
        return _REGISTRY[name]
    except KeyError as e:
        raise UnknownModalityError(
            f"no medical adapter registered for modality '{name}'. "
            f"Known: {sorted(_REGISTRY)}"
        ) from e