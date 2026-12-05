"""Measured current-operation progress; no Qt dependency."""
import re
import time


def make_nup_progress(log, clock=time.monotonic):
    """The extractor counts uncompressed bytes verified, including non-copied entries."""
    started = clock()
    last_time = None
    last_done = None

    def progress(done, total):
        nonlocal last_time, last_done
        now = clock()
        if done == last_done:
            return
        if last_time is not None and done < total and now - last_time < 1:
            return
        last_time, last_done = now, done
        elapsed = max(0.0, now - started)
        rate = done / elapsed if elapsed > 0 else 0
        eta = (total - done) / rate if rate > 0 else None
        remaining = f"~{max(0, int(eta))}s left" if eta is not None else "estimating speed"
        log(f"[detail] {done}/{total} NUP extraction & verification: "
            f"{done / 2**30:.2f}/{total / 2**30:.2f} GiB processed | "
            f"{rate / 2**20:.1f} MiB/s | {remaining}")
    return progress


def detail_from_message(message):
    """Return (completed, total, human description), or None for ordinary log lines.
    A zero total is indeterminate: never turn dynamic discovery into a fake percent.
    """
    msg = message.strip()
    match = re.search(r"(?:^|\s)\[detail\] (\d+)/(\d+) (.+)$", msg)
    if match:
        done, total = map(int, match.group(1, 2))
        return min(done, total) if total else 0, total, match.group(3)
    patterns = (
        (r"^\[cc\]\s+(\d+)/(\d+)(?:\s|$)", "Cross-compilation"),
        (r"^C generated:\s*(\d+)/(\d+) chunks", "C code generation"),
        (r"^\[shaders\]\s+([\d,]+)/([\d,]+) processed", "Shader translation"),
    )
    for pattern, label in patterns:
        match = re.search(pattern, msg)
        if match:
            done, total = (int(value.replace(",", "")) for value in match.groups())
            if total > 0:
                return min(done, total), total, f"{label}: {msg}"
    match = re.match(r"^\[([1-7])/7\]\s*(.*)$", msg)
    if match:
        return 0, 0, f"Stage {match.group(1)}/7: {match.group(2)}"
    match = re.search(r"(Writing cylinder groups|Adding files to image)\.\.\.\s*(\d{1,3})%", msg)
    if match and int(match.group(2)) <= 100:
        return int(match.group(2)), 100, f"FFPKG: {msg}"
    if msg.startswith("[ar] Archiving"):
        return 0, 0, "Archiving compiled objects"
    if msg.startswith("[ffpkg] Verifying"):
        return 0, 0, "Verifying UFS2 filesystem integrity"
    if msg.startswith("[pack] Packed"):
        return 0, 0, "Shader pack complete; preparing next operation"
    return None
