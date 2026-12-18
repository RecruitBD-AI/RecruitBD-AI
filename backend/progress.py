"""Lightweight terminal progress reporting with no external dependencies."""

import sys
import time


def _format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


class ProgressReporter:
    """Prints inline progress on TTYs and periodic line updates otherwise."""

    def __init__(self, label: str, total: int, stream=None) -> None:
        self.label = label
        self.total = max(0, total)
        self.stream = stream or sys.stdout
        self.is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.start_time = time.monotonic()
        self.last_update = 0.0
        self.last_width = 0
        self.last_current = -1
        self._finished = False

    def update(self, current: int, detail: str = "") -> None:
        if self._finished:
            return
        now = time.monotonic()
        min_interval = 0.2 if self.is_tty else 2.0
        is_done = self.total > 0 and current >= self.total
        if current == self.last_current and not is_done:
            return
        if not is_done and self.last_update > 0 and (now - self.last_update) < min_interval:
            return

        self.last_update = now
        self.last_current = current
        elapsed = now - self.start_time

        if self.total > 0:
            pct = min(100, int(current * 100 / self.total))
            parts = [f"{self.label}: {current}/{self.total} ({pct}%)"]
            if 0 < current < self.total and elapsed >= 1.0:
                eta = elapsed * (self.total - current) / current
                parts.append(f"{_format_duration(elapsed)} elapsed, ~{_format_duration(eta)} left")
            elif elapsed >= 1.0:
                parts.append(f"{_format_duration(elapsed)} elapsed")
        else:
            parts = [f"{self.label}: {current}"]

        if detail:
            parts.append(detail)
        line = " - ".join(parts)

        if self.is_tty:
            padded = line.ljust(self.last_width)
            self.last_width = len(line)
            self.stream.write(f"\r{padded}")
        else:
            self.stream.write(f"{line}\n")
        self.stream.flush()

    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        if self.is_tty and self.last_width > 0:
            self.stream.write("\n")
            self.stream.flush()
