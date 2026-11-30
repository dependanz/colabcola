"""Bounded workload supervision, embedded in notebooks."""
import codecs
import os
import queue
import signal
import subprocess
import threading
import time

_COLABCOLA_DRAIN_EXIT_GRACE = 2.0
_COLABCOLA_DRAIN_STALL_SECONDS = 5.0
_COLABCOLA_TEARDOWN_SECONDS = 5.0
_COLABCOLA_DISPLAY_BLOCKS = 128
_COLABCOLA_DRAIN_BLOCK_BYTES = 64 * 1024

class _ColabcolaOutputChannel:
    def __init__(self, name, pipe, display, path, capture):
        self.name, self.pipe, self.display, self.path = name, pipe, display, path
        self.capture = capture
        self.queue = queue.Queue(maxsize=_COLABCOLA_DISPLAY_BLOCKS)
        self.stop = threading.Event()
        self.reader_done = threading.Event()
        self.display_done = threading.Event()
        self.reader_error = None
        self.display_error = None
        self.capture_busy_since = None
        self.display_busy_since = None
        self.bytes_read = 0
        self.bytes_captured = 0
        self.eof = False
        self.reader = threading.Thread(target=self._read, daemon=True,
                                       name="colabcola-" + name + "-drain")
        self.forwarder = threading.Thread(target=self._display, daemon=True,
                                          name="colabcola-" + name + "-display")
    def start(self):
        self.forwarder.start()
        self.reader.start()
    def _read(self):
        try:
            # Reader owns its raw handles.
            with self.pipe, self.path.open("wb", buffering=0) as destination:
                while not self.stop.is_set():
                    block = self.pipe.read(_COLABCOLA_DRAIN_BLOCK_BYTES)
                    if not block:
                        self.eof = True
                        break
                    if self.stop.is_set():
                        break
                    self.bytes_read += len(block)
                    if self.capture:
                        self.capture_busy_since = time.monotonic()
                        try:
                            view = memoryview(block)
                            while view and not self.stop.is_set():
                                written = destination.write(view)
                                if not written:
                                    raise OSError("short log write")
                                self.bytes_captured += written
                                view = view[written:]
                        finally:
                            self.capture_busy_since = None
                    if self.stop.is_set():
                        break
                    if self.display_error is None:
                        try:
                            self.queue.put_nowait(block)
                        except queue.Full:
                            # Never block capture on display.
                            self.display_error = "DisplayBackpressure"
        except BaseException as exc:
            self.reader_error = type(exc).__name__
        finally:
            self.reader_done.set()
    def _display(self):
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            binary = getattr(self.display, "buffer", None)
            while not self.stop.is_set():
                if self.reader_done.is_set() and self.queue.empty():
                    break
                try:
                    block = self.queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                self.display_busy_since = time.monotonic()
                try:
                    if binary is not None:
                        binary.write(block)
                        binary.flush()
                    else:
                        self.display.write(decoder.decode(block))
                        self.display.flush()
                finally:
                    self.display_busy_since = None
            if binary is None and not self.stop.is_set():
                self.display_busy_since = time.monotonic()
                try:
                    self.display.write(decoder.decode(b"", final=True))
                    self.display.flush()
                finally:
                    self.display_busy_since = None
        except BaseException as exc:
            self.display_error = self.display_error or type(exc).__name__
        finally:
            self.display_done.set()
    def fault(self, now):
        # Read each clock value once.
        capture_since, display_since = self.capture_busy_since, self.display_busy_since
        if (capture_since is not None
                and now - capture_since >= _COLABCOLA_DRAIN_STALL_SECONDS):
            self.reader_error = self.reader_error or "CaptureStalled"
        if (display_since is not None
                and now - display_since >= _COLABCOLA_DRAIN_STALL_SECONDS):
            self.display_error = self.display_error or "DisplayStalled"
        return self.reader_error or self.display_error
    def complete(self):
        return self.reader_done.is_set() and self.display_done.is_set()
    def facts(self):
        return {"reader": "failed" if self.reader_error else
                          "completed" if self.reader_done.is_set() and self.eof else "incomplete",
                "display": "failed" if self.display_error else
                           "completed" if self.display_done.is_set() and self.reader_done.is_set()
                           and self.eof and self.queue.empty() and not self.stop.is_set() else "incomplete",
                "reader_error": self.reader_error, "display_error": self.display_error,
                "eof": self.eof, "bytes_read": self.bytes_read,
                "bytes_captured": self.bytes_captured}

def _colabcola_kill_workload(process, facts, deadline):
    facts["kill_requested"] = True
    try:
        if os.name == "nt":
            if process.poll() is None:
                try:
                    result = subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                        timeout=max(0.01, min(1.0, deadline - time.monotonic())))
                    facts["taskkill_exit_code"] = result.returncode
                except (OSError, subprocess.TimeoutExpired) as exc:
                    facts["group_kill_error"] = type(exc).__name__
                if process.poll() is None:
                    process.kill()
                    facts["leader_kill_sent"] = True
            else:
                facts["group_kill_error"] = "LeaderAlreadyExited"
        else:
            # Signal even if the group leader exited.
            os.killpg(process.pid, signal.SIGKILL)
            facts["group_kill_sent"] = True
    except ProcessLookupError:
        facts["group_absent_at_signal"] = True
    except Exception as exc:
        facts["group_kill_error"] = type(exc).__name__

def _colabcola_run_workload(command, *, cwd, environment, deadline, timeout_seconds,
                           stdout_path, stderr_path, stdout_display, stderr_display,
                           capture_stdout, capture_stderr, checkpoint_thread=None,
                           checkpoint_stop=None, checkpoint_errors=None,
                           managed=False, deadline_reason="workload_timeout", journal=None):
    facts = {"timeout_seconds": timeout_seconds, "timeout_fired": False,
             "reason": None, "kill_requested": False, "leader_reaped": False,
             "checkpoint": "not_configured" if checkpoint_thread is None else "pending"}
    checkpoint_errors = checkpoint_errors if checkpoint_errors is not None else []
    if time.monotonic() >= deadline:
        facts.update(reason=deadline_reason, timeout_fired=deadline_reason == "workload_timeout",
                     checkpoint="not_started", elapsed_seconds=0.0)
        if journal:
            try:
                journal("teardown_complete", facts)
            except Exception as exc:
                facts["journal_error"] = type(exc).__name__
        return None, TimeoutError("execution deadline reached: " + deadline_reason), facts
    group = ({"process_group": 0} if managed and os.name == "posix"
             else {"start_new_session": os.name != "nt"})
    process = subprocess.Popen(command, cwd=cwd, env=environment, shell=False,
        **group, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    channels = [
        _ColabcolaOutputChannel("stdout", process.stdout, stdout_display, stdout_path, capture_stdout),
        _ColabcolaOutputChannel("stderr", process.stderr, stderr_display, stderr_path, capture_stderr),
    ]
    started = time.monotonic()
    error = None
    exited_at = None
    def notify(phase):
        if journal:
            try:
                journal(phase, {**facts, **{c.name: c.facts() for c in channels}})
            except Exception as exc:
                facts["journal_error"] = type(exc).__name__

    def fail(reason, exc):
        nonlocal error
        if error is None:
            facts["reason"] = reason
            error = exc
            notify("failure_observed")

    try:
        for channel in channels:
            channel.start()
        if checkpoint_thread is not None:
            checkpoint_thread.start()
        while True:
            now = time.monotonic()
            for channel in channels:
                fault = channel.fault(now)
                if fault:
                    fail("output_drain_failed", RuntimeError(
                        channel.name + " output drain failed: " + fault))
            if checkpoint_errors:
                fail("checkpoint_publication_failed", RuntimeError(
                    "durable checkpoint publication failed: " + type(checkpoint_errors[0]).__name__))
            if error is not None:
                break
            if process.poll() is not None:
                if all(channel.complete() for channel in channels):
                    break
                exited_at = now if exited_at is None else exited_at
                if now - exited_at >= _COLABCOLA_DRAIN_EXIT_GRACE:
                    fail("output_drain_timeout", RuntimeError("workload exited with unfinished output drains"))
                    break
            if now >= deadline:
                facts["timeout_fired"] = deadline_reason == "workload_timeout"
                fail(deadline_reason, TimeoutError("execution deadline reached: " + deadline_reason))
                break
            time.sleep(min(0.05, max(0.0, deadline - now)))
    except BaseException as exc:
        fail("execution_interrupted", exc)
        if not isinstance(exc, Exception):
            raise
    finally:
        end = time.monotonic() + _COLABCOLA_TEARDOWN_SECONDS
        if error is not None or process.poll() is None:
            _colabcola_kill_workload(process, facts, end)
        if checkpoint_stop is not None:
            checkpoint_stop.set()
        try:
            process.wait(timeout=max(0.01, min(2.0, end - time.monotonic())))
            facts["leader_reaped"] = True
        except (OSError, subprocess.TimeoutExpired) as exc:
            facts["leader_wait_error"] = type(exc).__name__
            fail("process_termination_unconfirmed", RuntimeError("workload leader termination unconfirmed"))

        # One shared teardown deadline.
        for channel in channels:
            for thread in (channel.reader, channel.forwarder):
                if thread.ident is not None:
                    thread.join(timeout=max(0.0, end - time.monotonic()))
        for channel in channels:
            if not channel.complete():
                channel.stop.set()
                if channel.reader.ident is None:
                    channel.pipe.close()
                fail("output_drain_timeout", RuntimeError(channel.name + " output drain did not finish"))
            fault = channel.fault(time.monotonic())
            if fault:
                fail("output_drain_failed", RuntimeError(channel.name + " output drain failed: " + fault))
            facts[channel.name] = channel.facts()
        if checkpoint_thread is not None:
            if checkpoint_thread.ident is not None:
                checkpoint_thread.join(timeout=max(0.0, end - time.monotonic()))
            if checkpoint_thread.is_alive():
                facts["checkpoint"] = "incomplete"
                fail("checkpoint_teardown_timeout", RuntimeError("durable checkpoint worker did not stop"))
            elif checkpoint_errors:
                facts["checkpoint"] = "failed"
                fail("checkpoint_publication_failed", RuntimeError(
                    "durable checkpoint publication failed: " + type(checkpoint_errors[0]).__name__))
            else:
                facts["checkpoint"] = "completed" if checkpoint_thread.ident is not None else "not_started"
        facts["elapsed_seconds"] = max(0.0, time.monotonic() - started)
        if error is not None:
            notify("teardown_complete")
    return process.poll(), error, facts
