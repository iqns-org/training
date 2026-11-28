"""Deadman watchdog (SPEC 13an): pod-side cost guard against a dead watcher.

The failure mode this kills: the orchestrator (or its local watcher) dies
while training pays. The row stays OPEN by design — that is the
idempotent-reattach half — but nothing bounded the BILLING, because the
enforcer of max_runtime/max_price was the dead process itself. The
watcher-killed-by-`timeout 590` incident (dd0ae0/29ce66 era) is exactly
this hole: the run survived only because a human reattached, not because
the design protected the wallet.

Contract:
  * Orchestrator (_watch): every poll cycle rewrites `runs/<id>/ping`
    with a fresh token (content = timestamp; change = liveness).
  * Pod (here): reads that file beside its own status.json mirror.
    Liveness = CONTENT CHANGE, never wall clocks — host/pod clock skew
    and NFS writer-clock mtimes are exactly the class of silent lie this
    refuses to be built on.
  * Arms only after the FIRST successful read (boot handshake), but the
    KILL CLOCK starts only on the first content CHANGE (r2 law): a
    resurrected container finds the previous life's stale ping, so a
    never-changing first read fires after DEADMAN_BOOT_GRACE_S (default
    180s), not after the full grace. An orchestrator that dies pre-boot
    costs the estimate (recipe-capped), not a false fire mid-round.
  * Grace (DEADMAN_GRACE_S env, default 600s) of UNCHANGED content ->
    fire: SIGTERM the trainer group, stamp state.json `deadman: true`,
    let the runner's own completion path finalize (gate -> pack ->
    manifest LAST, exactly like a normal terminal), wait for the manifest
    to land on the lane, then POD-KILL (QTRAIN_POD_STOP_URL env —
    the provider restarts exited containers, so bare os._exit = zombie
    billing loop) and exit the agent.
  * Resume needs no new machinery: the row was left OPEN; the next boot
    `resume` reattaches (ping flows again -> watchdog un-fires on fresh
    content), or the pod is already gone and reconcile finds the manifest
    on the lane and closes the row honestly with partial artifacts.
  * Presign-lane pods (no mount) are NOT armed in v1 — the fleet default
    is the volume lane, and a second channel for a legacy lane is
    half-tested code waiting to fire wrong.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

DEFAULT_GRACE_S = 600.0
DEFAULT_BOOT_GRACE_S = 180.0      # r2 law: a resurrected container reads
DEFAULT_STALL_S = 1800.0          # F1 law (7a3551): abandoned-but-ALIVE
                                  # out-waits tokenize/pack preludes;
                                  # fire needs stall, not just silence
CHECK_INTERVAL_S = 15.0           # the PREVIOUS life's stale ping — never
                                  # trust a first READ, only a CHANGE

def grace_from_env(default: float = DEFAULT_GRACE_S) -> float:
    try:
        v = os.environ.get("DEADMAN_GRACE_S", "")
        return float(v) if v else default
    except ValueError:
        return default


def boot_grace_from_env(default: float = DEFAULT_BOOT_GRACE_S) -> float:
    try:
        v = os.environ.get("DEADMAN_BOOT_GRACE_S", "")
        return float(v) if v else default
    except ValueError:
        return default


def should_fire(last_change: float | None, now: float, grace: float) -> bool:
    """Pure decision: None == never armed (no handshake yet)."""
    return last_change is not None and (now - last_change) >= grace


def stall_from_env(default: float = DEFAULT_STALL_S) -> float:
    try:
        v = os.environ.get("DEADMAN_STALL_S", "")
        return float(v) if v else default
    except ValueError:
        return default


class Deadman:
    """Watchdog thread over the lane ping file. `path` is the dir that
    mirrors `runs/<id>/` on the pod mount (same dir as status.json).

    ABANDONED IS NOT STALLED (7a3551): a F1 run at 2.25 s/it was
    SIGTERM'd at 60% of leg 1 because the CONTROLLER died (routine
    harness restarts) while the job was perfectly alive. Fire now means
    a three-way read of the lane, all content-based, never cross-
    machine clocks:
      * ping quiet AND status.json's step/state tuple CHANGING  -> WAIT
        (abandoned-but-alive: let the epoch finish; its manifest will
        land and the janitor/early-heal closes it, as 7a3551 proved);
      * ping quiet AND a manifest already on the lane -> FIRE
        (done + abandoned: stop billing now, nothing to lose);
      * ping quiet AND step frozen for stall_s (default 1800s, long
        enough to outlast tokenize/pack prelude gaps) -> FIRE
        (the r2 shape: hung process, nobody watching, meter running).
    `on_fire` runs in the watchdog thread and must: stop training, let
    finalize publish, then terminate the process (os._exit). It is
    guarded so a raising handler never leaves the pod billing silently —
    but also never kills the pod before a save attempt."""

    def __init__(self, path: Path, *, grace: float | None = None,
                 boot_grace: float | None = None,
                 interval: float = CHECK_INTERVAL_S,
                 progress: "Path | None" = None,
                 stall: float | None = None,
                 log=lambda *a: None):
        self.path = Path(path)
        self.grace = grace_from_env() if grace is None else float(grace)
        self.boot_grace = (boot_grace_from_env() if boot_grace is None
                           else float(boot_grace))
        self.stall = stall_from_env() if stall is None else float(stall)
        self.progress = Path(progress) if progress else None
        self.interval = float(interval)
        self.log = log
        self.first_seen: float | None = None     # handshake time
        self.last_change: float | None = None    # our clock, last CHANGE
        self._last_content: bytes | None = None
        self._last_progress: "tuple | None" = None
        self._progress_change: float | None = None
        self._alive_logged = False
        self.fired = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def step(self, now: float) -> bool:
        """One watchdog beat; True == fire. BOOT LAW (r2): the first READ
        does not start the kill clock — only a content CHANGE does; a
        first-seen ping that never changes fires after boot_grace.
        F1 LAW (7a3551, abandoned != stalled): ping quietness alone no
        longer condemns — the fire decision reads the JOB'S OWN lane
        evidence, all content-based:
          manifest on lane            -> fire (done + abandoned: stop $)
          step/state tuple advancing  -> WAIT  (alive; let epoch finish;
                                   the janitor early-heal closes it)
          step frozen >= stall_s      -> fire (the r2 shape: hung + dead
                                   watcher, meter running)
          status unreadable / no lane evidence -> fire (legacy
                                   conservative: silence is death)"""
        try:
            content = self.path.read_bytes()
        except OSError:
            content = None
        if content is not None and content != self._last_content:
            if self.first_seen is None:            # handshake read
                self.first_seen = now
                self._last_content = content
                self.log(f"deadman armed (ping seen; boot "
                         f"{self.boot_grace:.0f}s -> grace "
                         f"{self.grace:.0f}s)")
                return False                       # read alone: NO clock
            self.last_change = now                 # CHANGE: the real clock
            self._last_content = content
        if self.first_seen is None:
            return False                           # never armed, never fires
        quiet = ((now - self.last_change >= self.grace)
                 if self.last_change is not None
                 else (now - self.first_seen) >= self.boot_grace)
        if not quiet:
            return False
        # ---- abandoned. what does the job itself say? ----
        if self.progress is None:
            return True                            # legacy: no evidence
        if (self.progress.parent / "manifest.json").is_file():
            return True                            # done + abandoned: bill-stop
        try:
            rec = json.loads(self.progress.read_text())
            cur = (rec.get("step"), rec.get("state"))
        except (OSError, ValueError):
            return self._progress_change is None   # unreadable only beats
            # once evidence existed, an unreadable status is NOT progress
        if self._progress_change is None:
            self._last_progress = cur
            self._progress_change = now
            return False
        if cur != self._last_progress:
            self._last_progress = cur
            self._progress_change = now
            if not self._alive_logged:
                self._alive_logged = True
                self.log("deadman: orchestrator quiet but job is "
                         "PROGRESSING — waiting (abandoned != stalled)")
            return False
        return (now - self._progress_change) >= self.stall

    def start(self, on_fire):
        def loop():
            while not self._stop.wait(self.interval):
                if self.step(time.time()):
                    if self.fired:
                        continue
                    self.fired = True
                    self.log("DEADMAN: orchestrator ping unchanged for "
                             f"{self.grace:.0f}s — saving artifacts and "
                             "exiting the pod")
                    try:
                        on_fire()
                    except Exception as e:                      # noqa: BLE001
                        self.log(f"deadman fire handler failed: {e!r}")
                    return
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
