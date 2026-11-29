from __future__ import annotations

import shutil
import atexit
import os
import sys
import time

WIDTH = 24
_active: list["Ticker"] = []
_state = {"line": 0, "vectors": 0}

def enabled() -> bool:
    return os.environ.get("DOCSYNC_QUIET") != "1"

def interactive() -> bool:
    if os.environ.get("DOCSYNC_BAR") in ("0", "1"):
        return os.environ["DOCSYNC_BAR"] == "1"
    return sys.stderr.isatty()

def clock(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    h, rest = divmod(seconds, 3600)
    return f"{h}:{rest // 60:02d}:{rest % 60:02d}" if h else f"{rest // 60:02d}:{rest % 60:02d}"

def _write(text: str, final: bool) -> None:
    if interactive():
        width = shutil.get_terminal_size((100, 20)).columns - 1
        text = text[:width]
        pad = max(0, min(_state["line"], width) - len(text))
        sys.stderr.write("\r" + text + " " * pad + ("\n" if final else ""))
        sys.stderr.flush()
        _state["line"] = 0 if final else len(text)
    else:
        print(text, file=sys.stderr, flush=True)

def finish() -> None:
    if _state["line"]:
        sys.stderr.write("\n")
        sys.stderr.flush()
        _state["line"] = 0

atexit.register(finish)

def stage(text: str) -> None:
    if not enabled():
        return
    finish()
    print(f"[docsync] {text}", file=sys.stderr, flush=True)

class Ticker:
    def __init__(self, label: str, total: int | None = None, every: float | None = None,
                 vectors: bool = False, show_vectors: bool = True):
        self.label = label
        self.total = total
        self.every = every if every is not None else (0.2 if interactive() else 5.0)
        self.vectors = vectors
        self.show_vectors = show_vectors
        self.count = 0
        self.started: float | None = None
        self.last = 0.0
        self.vectors_at_start = _state["vectors"]
        _active.append(self)

    def tick(self, n: int = 1) -> None:
        now = time.perf_counter()

        if self.started is None:
            self.started = now
        self.count += n
        if self.vectors:
            _state["vectors"] += n
        target = _active[-1] if _active else self
        if now - target.last >= target.every:
            target.show(now)

    def text(self, now: float) -> str:
        elapsed = now - (self.started or now)
        rate = self.count / elapsed if elapsed > 0 else 0.0
        if self.total:
            share = min(self.count / self.total, 1.0)
            filled = int(WIDTH * share)
            bar = "#" * filled + "-" * (WIDTH - filled)
            left = (self.total - self.count) / rate if rate > 0 else 0
            line = (f"[docsync] {self.label} [{bar}] {100 * share:3.0f}% {self.count}/{self.total} "
                    f"{rate:.1f}/s {clock(elapsed)}<{clock(left)}")
        else:
            line = f"[docsync] {self.label}: {self.count}, {rate:.1f}/s, {clock(elapsed)}"
        encoded = _state["vectors"] - self.vectors_at_start
        if not self.vectors and self.show_vectors and encoded:
            line += f" | new vectors {encoded}"
        return line

    def show(self, now: float, final: bool = False) -> None:
        if not enabled() or not self.count:
            return
        self.last = now
        _write(self.text(now) + (" - done" if final else ""), final)


    def done(self) -> None:
        self.show(time.perf_counter(), final=True)
        if self in _active:
            _active.remove(self)