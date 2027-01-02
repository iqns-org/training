"""Shared FastMCP instance for mcp-trainer tool modules."""
from __future__ import annotations

from fastmcp import FastMCP

mcp = FastMCP(
    "trainer",
    instructions=(
        "Fine-tune LoRA/QLoRA/FFT models on the 3xGPU cluster (RunPod fallback). "
        "Flow: read trainer://laws and trainer://state, list_recipes, recipe_report, "
        "preflight_report, submit_training (pilot mini first), then poll "
        "job_status/run_progress. Use prompts for lifecycle guidance; bench_models "
        "scores endpoints; trainer://docs serves design docs."),
)
