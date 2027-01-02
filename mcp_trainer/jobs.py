"""Shared background-job runner for non-blocking MCP tools.

Replaces the copy-pasted holder/thread/event/sleep loops. A paid/async
tool registers a run id via callback; the helper waits up to `timeout_s`,
and on timeout sets the optional cancel event so the worker refuses to
launch after the caller has already been told the request failed.
"""
from __future__ import annotations

import asyncio
import threading
import time
from typing import Callable


async def run_registered(
    call: Callable[[Callable[[str], None]], object],
    *,
    timeout_s: float,
    cancel_event: threading.Event,
    thread_name: str,
) -> dict:
    """Run `call(on_run_id)` in a daemon thread and wait for registration.

    Returns:
      {"registered": True, "run_id": <id>, "result": <eventual result or None>}
      {"done": True, "result": <result>} or {"done": True, "error": <str>}
      {"error": "did not register within Ns", "state": "cancelled"}
    """
    holder: dict = {}

    def on_run_id(rid: str) -> None:
        if "run_id" not in holder:
            holder["run_id"] = rid
            holder["registered"] = True

    def _bg() -> None:
        try:
            holder["result"] = call(on_run_id)
        except Exception as e:                          # noqa: BLE001
            holder["error"] = f"{type(e).__name__}: {e}"
        finally:
            holder["done"] = True

    threading.Thread(target=_bg, daemon=True, name=thread_name).start()
    deadline = time.time() + max(0.0, timeout_s)
    while time.time() < deadline:
        if "run_id" in holder:
            return holder
        if holder.get("done"):
            return holder
        await asyncio.sleep(0.25)
    # The caller gets an error, so the worker must not launch later.
    cancel_event.set()
    return {"error": f"did not register within {int(timeout_s)}s",
            "state": "cancelled"}
