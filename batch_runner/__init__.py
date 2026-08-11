"""Dataset-scale runner for the medical imaging bridge.

Imports the SAME adapters the MCP tool uses (via medical.orchestrator) and runs
the flow over a dataset manifest. Per-image failures never crash the run.
"""