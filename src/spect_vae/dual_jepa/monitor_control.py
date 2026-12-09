"""Execution-only coordination for rank-zero monitoring and checkpoint work.

All ranks must construct this object and enter ``rank_zero_work`` in the same
order.  The body is rank-zero-only (guard it with the yielded boolean).  Other
ranks wait on a dedicated CPU/Gloo group, never on the training NCCL group.
No model, optimizer, random generator or scientific configuration is touched.
"""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import threading
import time
import traceback

import torch.distributed as dist


class RankZeroWorkError(RuntimeError):
    """A peer failed during rank-zero-only work; includes its original trace."""


class MonitorControl:
    def __init__(self, output_dir, *, enabled=False, timeout_seconds=3600.,
                 heartbeat_seconds=60.):
        self.enabled = bool(enabled)
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.group = None
        self.directory = Path(output_dir) / "monitor_control"
        self.timeout_seconds = float(timeout_seconds)
        self.heartbeat_seconds = float(heartbeat_seconds)
        if self.timeout_seconds <= 0 or self.heartbeat_seconds <= 0:
            raise ValueError("Monitor control timeout and heartbeat must be positive")
        self._events = self._heartbeat_log = None
        self._lock = threading.RLock()
        self._phases = []
        self._thread = None
        self._stop = threading.Event()
        self._thread_error = None
        self._closed = False
        self._work_active = False
        if not self.enabled:
            return
        if self.world > 1:
            self.group = dist.new_group(backend="gloo", timeout=timedelta(seconds=self.timeout_seconds))
        error = None
        original = None
        if self.rank == 0:
            try:
                # Each execution uses a new run directory. Refuse reuse here as
                # well, so diagnostic evidence cannot be silently overwritten.
                self.directory.mkdir(parents=True, exist_ok=False)
                self._events = (self.directory / "events.jsonl").open("x", buffering=1)
                self._heartbeat_log = (self.directory / "heartbeat.log").open("x", buffering=1)
                self._event("control_created", timeout_seconds=self.timeout_seconds,
                            heartbeat_seconds=self.heartbeat_seconds, world_size=self.world,
                            diagnostics_version="heartbeat_only_v2", periodic_stack_dump=False)
            except BaseException as exc:
                original = (exc, exc.__traceback__)
                error = self._exception(exc)
        try:
            errors = self._exchange_errors(error)
            if errors:
                if original:
                    raise original[0].with_traceback(original[1])
                raise RankZeroWorkError(self._error_message("control_initialization", errors))
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _exception(exc):
        return {"type": f"{type(exc).__module__}.{type(exc).__qualname__}",
                "message": str(exc),
                "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))}

    def _exchange_errors(self, error):
        values = [None] * self.world
        if self.world > 1:
            dist.all_gather_object(values, error, group=self.group)
        else:
            values[0] = error
        return [{"rank": rank, **value} for rank, value in enumerate(values) if value is not None]

    @staticmethod
    def _error_message(label, errors):
        return f"Rank-zero work {label!r} failed:\n" + "\n".join(
            f"rank {error['rank']}: {error['traceback']}" for error in errors)

    def _event(self, event, **metadata):
        if not self.enabled or self.rank != 0:
            return
        with self._lock:
            record = {"event": event, "utc": datetime.now(timezone.utc).isoformat(),
                      "monotonic_seconds": time.monotonic(), "rank": 0,
                      "phase_path": [phase[0] for phase in self._phases], **metadata}
            self._events.write(json.dumps(record, allow_nan=False) + "\n")
            self._events.flush()

    def _heartbeat(self):
        try:
            while not self._stop.wait(self.heartbeat_seconds):
                self._event("heartbeat", active_seconds=time.monotonic() - self._work_started)
                with self._lock:
                    self._heartbeat_log.write(f"\nHeartbeat {datetime.now(timezone.utc).isoformat()} "
                                      f"phase_path={[phase[0] for phase in self._phases]!r}\n")
                    self._heartbeat_log.flush()
        except BaseException as exc:
            self._thread_error = exc

    def _start_heartbeat(self):
        self._stop.clear()
        self._thread_error = None
        self._work_started = time.monotonic()
        self._heartbeat_log.write(f"\nWork started {datetime.now(timezone.utc).isoformat()} "
                                  f"phase_path={[phase[0] for phase in self._phases]!r}\n")
        self._heartbeat_log.flush()
        # Plain event logging only. Do not asynchronously traverse Python frames:
        # a timed full-thread stack dump coincided with the continuation's
        # SIGSEGV. The independent Gloo group still owns the finite work deadline.
        self._thread = threading.Thread(target=self._heartbeat, name="jepa-monitor-heartbeat", daemon=True)
        try:
            self._thread.start()
        except BaseException:
            self._thread = None
            raise

    def _stop_heartbeat(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._thread_error is not None:
            raise RuntimeError("Monitor heartbeat logging failed") from self._thread_error

    @contextmanager
    def phase(self, label, **metadata):
        """Log a local substage; use only inside the rank-zero guarded body."""
        if not self.enabled or self.rank != 0:
            yield
            return
        start = time.monotonic()
        with self._lock:
            self._phases.append((str(label), start))
        try:
            self._event("phase_start", label=str(label), **metadata)
            yield
        except BaseException as exc:
            # Reporting must never replace the original workload exception.
            try:
                self._event("phase_error", label=str(label), elapsed_seconds=time.monotonic() - start,
                            error=self._exception(exc), **metadata)
            except BaseException:
                pass
            raise
        else:
            self._event("phase_end", label=str(label), elapsed_seconds=time.monotonic() - start, **metadata)
        finally:
            with self._lock:
                self._phases.pop()

    @contextmanager
    def rank_zero_work(self, label, **metadata):
        """Yield ``rank == 0``; propagate local errors over CPU after work ends.

        Rank zero retains the actual exception object and traceback. Peers raise
        ``RankZeroWorkError`` containing its complete formatted traceback. The
        control deadline is finite: a process crash or a permanently hung local
        workload still fails rather than waiting without a bound.
        """
        if self._closed:
            raise RuntimeError("Monitor control has already been closed")
        if not self.enabled:
            yield self.rank == 0
            return
        if self._work_active:
            raise RuntimeError("rank_zero_work cannot be nested; use phase for local substages")
        self._work_active = True
        original = error = None
        try:
            if self.rank == 0:
                with self.phase(label, **metadata):
                    self._start_heartbeat()
                    try:
                        yield True
                    except BaseException:
                        # Preserve the workload error if stopping diagnostics
                        # also fails; the original remains the primary failure.
                        try:
                            self._stop_heartbeat()
                        except BaseException:
                            pass
                        raise
                    else:
                        self._stop_heartbeat()
            else:
                yield False
        except BaseException as exc:
            original = (exc, exc.__traceback__)
            error = self._exception(exc)
        finally:
            self._work_active = False
        try:
            errors = self._exchange_errors(error)
        except BaseException:
            if original:
                raise original[0].with_traceback(original[1])
            raise
        if original:
            raise original[0].with_traceback(original[1])
        if errors:
            raise RankZeroWorkError(self._error_message(label, errors))

    def broadcast_object(self, value, *, src=0):
        """Broadcast a small decision on CPU when enabled; no tensor/RNG use."""
        if self._closed:
            raise RuntimeError("Monitor control has already been closed")
        values = [value]
        if self.world > 1:
            dist.broadcast_object_list(values, src=src, group=self.group)
        return values[0]

    def close(self):
        """Release local diagnostics and the owned CPU group; idempotent."""
        if self._closed:
            return
        self._closed = True
        if self.rank == 0 and self._thread is not None:
            # Do not raise here and hide an exception already in flight.
            try:
                self._stop_heartbeat()
            except BaseException:
                pass
        for handle in (self._events, self._heartbeat_log):
            if handle is not None:
                handle.close()
        if self.group is not None and dist.is_initialized():
            dist.destroy_process_group(self.group)
            self.group = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
