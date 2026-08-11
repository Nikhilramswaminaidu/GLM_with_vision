"""Medical imaging extension to the GLM vision bridge.

A modality-aware research/education assistant built on top of the existing
`vision_bridge` MCP server. See docs/superpowers/specs/ for the design.
"""

# Trigger adapter registration on package import.
from . import adapters  # noqa: F401