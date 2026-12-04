"""Process-isolated cancellable runner distinguishing cooperative cancel vs native termination."""

from __future__ import annotations

from dataclasses import dataclass
import multiprocessing
from pathlib import Path
import queue
import shutil
import time
from typing import Any, Callable


@dataclass(frozen=True)
class CancellableRunResult:
    """Outcome of an isolated cancellable task execution."""

    status: str  # "completed" | "cancelled" | "failed" | "timeout"
    cancellation_mode: str  # "none" | "cooperative" | "isolated_process_terminated"
    elapsed_s: float
    payload: Any = None
    error: str = ""


def _child_entry(
    target_fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    cancel_evt: Any,
    result_q: Any,
    staging_dir_str: str | None,
) -> None:
    try:
        kw = dict(kwargs)
        kw["cancel_cb"] = cancel_evt.is_set
        res = target_fn(*args, **kw)
        result_q.put(("completed", "none", res, ""))
    except Exception as exc:
        msg = str(exc)
        if cancel_evt.is_set() or "annullat" in msg.lower() or "cancel" in msg.lower():
            if staging_dir_str:
                shutil.rmtree(staging_dir_str, ignore_errors=True)
            result_q.put(("cancelled", "cooperative", None, msg))
        else:
            result_q.put(("failed", "none", None, f"{type(exc).__name__}: {msg}"))


class IsolatedCancellableTask:
    """Run a heavy CPU/C++ callable in a spawned process with honest cooperative vs forced cancel."""

    def __init__(
        self,
        target_fn: Callable[..., Any],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        *,
        staging_dir: Path | str | None = None,
        cooperative_grace_s: float = 0.8,
    ) -> None:
        self._ctx = multiprocessing.get_context("spawn")
        self._cancel_evt = self._ctx.Event()
        self._result_q = self._ctx.Queue(maxsize=4)
        self._staging_dir = Path(staging_dir) if staging_dir is not None else None
        self._grace_s = max(0.05, float(cooperative_grace_s))
        self._t0 = 0.0
        self._cancel_requested_at: float | None = None
        self._forced_terminated = False
        self._proc = self._ctx.Process(
            target=_child_entry,
            args=(
                target_fn,
                tuple(args),
                dict(kwargs or {}),
                self._cancel_evt,
                self._result_q,
                str(self._staging_dir) if self._staging_dir is not None else None,
            ),
            daemon=True,
        )

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._proc.start()

    def request_cancel(self) -> None:
        if self._cancel_requested_at is None:
            self._cancel_requested_at = time.perf_counter()
        self._cancel_evt.set()

    def is_alive(self) -> bool:
        return bool(self._proc.is_alive())

    def cancel_and_wait(self, *, terminate_timeout_s: float = 3.0) -> CancellableRunResult:
        """Signal cooperative cancellation first; terminate child process if blocked in native C++."""
        self.request_cancel()
        deadline_coop = time.perf_counter() + self._grace_s
        while self._proc.is_alive() and time.perf_counter() < deadline_coop:
            time.sleep(0.02)

        if self._proc.is_alive():
            self._forced_terminated = True
            self._proc.terminate()
            self._proc.join(timeout=max(0.5, float(terminate_timeout_s)))
            if self._proc.is_alive() and hasattr(self._proc, "kill"):
                self._proc.kill()
                self._proc.join(timeout=1.0)
            if self._staging_dir is not None and self._staging_dir.exists():
                shutil.rmtree(self._staging_dir, ignore_errors=True)
            return CancellableRunResult(
                status="cancelled",
                cancellation_mode="isolated_process_terminated",
                elapsed_s=round(time.perf_counter() - self._t0, 4),
                error="Terminated isolated worker process while blocked inside native execution.",
            )

        self._proc.join(timeout=1.0)
        return self._drain_queue_result()

    def wait(self, timeout_s: float | None = None) -> CancellableRunResult:
        """Wait for completion, respecting timeout and prior cancellation requests."""
        self._proc.join(timeout=timeout_s)
        if self._proc.is_alive():
            if self._cancel_evt.is_set():
                return self.cancel_and_wait()
            self._forced_terminated = True
            self._proc.terminate()
            self._proc.join(timeout=2.0)
            if self._staging_dir is not None and self._staging_dir.exists():
                shutil.rmtree(self._staging_dir, ignore_errors=True)
            return CancellableRunResult(
                status="timeout",
                cancellation_mode="isolated_process_terminated",
                elapsed_s=round(time.perf_counter() - self._t0, 4),
                error=f"Exceeded isolated task timeout ({timeout_s}s).",
            )
        return self._drain_queue_result()

    def _drain_queue_result(self) -> CancellableRunResult:
        elapsed = round(time.perf_counter() - self._t0, 4)
        try:
            st, cmode, payload, err = self._result_q.get_nowait()
            return CancellableRunResult(
                status=str(st),
                cancellation_mode=str(cmode),
                elapsed_s=elapsed,
                payload=payload,
                error=str(err),
            )
        except queue.Empty:
            if self._cancel_evt.is_set():
                mode = "isolated_process_terminated" if self._forced_terminated else "cooperative"
                return CancellableRunResult(
                    status="cancelled",
                    cancellation_mode=mode,
                    elapsed_s=elapsed,
                    error="Worker exited after cancellation request.",
                )
            return CancellableRunResult(
                status="failed",
                cancellation_mode="none",
                elapsed_s=elapsed,
                error=f"Worker exited without result (exitcode={self._proc.exitcode}).",
            )
