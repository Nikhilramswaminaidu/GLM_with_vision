"""GLM Vision Bridge — an MCP server that lets a text-only LLM (GLM 5.2)
delegate image understanding to a Qwen2.5-VL model served by Ollama.

Run with:  python -m vision_bridge
"""

from .server import describe_image, main, mcp

__all__ = ["mcp", "describe_image", "main"]