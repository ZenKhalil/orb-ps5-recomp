"""Linux-only supervisor. Cancel just this build's process group, not WSL."""
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import tempfile
from pathlib import Path
from builder.build_cancel import CANCELLED

MARKER = ".orbitals-build-session.json"
MAGIC = "orbitals-build-session-v1"
TITLE_FILES = {"PPSA99201/eboot.bin", "PPSA99201/Orbitals.ini",
               "PPSA99201/sce_sys/param.json", "PPSA99201/sce_sys/icon0.png",
               "PPSA99201/sce_sys/pic0.dds", "PPSA99201/sce_sys/pic1.dds",
               "PPSA99201/sce_module/libc.prx"}


def linux_path(path):
    return Path(subprocess.check_output(["wslpath", "-u", str(path)], text=True).strip())


def write_state(path, data):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".orbitals-session-", delete=False) as f:
        tmp = Path(f.name)
        json.dump(data, f)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def prepare_workspace(title, shader):
    root = title.parent.resolve()
    if title.name != "PPSA99201":
        raise ValueError("Unexpected title output folder")
    root.mkdir(parents=True, exist_ok=True)
    marker = root / MARKER
    # Never follow a user-controlled symlink when recording ownership.
    if marker.is_symlink():
        raise RuntimeError("Build session marker is a symbolic link")
    allowed = {"_work", "PPSA99201", "PPSA99201/sce_sys", "PPSA99201/sce_module"} | TITLE_FILES
    if shader.resolve().is_relative_to(root) is False:
        raise ValueError("Shader output must be inside the selected build output folder")
    if shader == title.parent / "shader_cache":
        allowed.add("shader_cache")
    elif shader == title / "shader_cache":
        allowed.add("PPSA99201/shader_cache")
    owned = set()
    if marker.is_file():
        state = json.loads(marker.read_text(encoding="utf-8"))
        if state.get("magic") != MAGIC or state.get("root") != str(root):
            raise RuntimeError("Unexpected build session marker; inspect the output folder")
        owned = set(state.get("owned", [])) & allowed
    for name in allowed:
        p = root / name
        if not p.exists() and not p.is_symlink():
            owned.add(name)
    # Never claim ownership of a prior published package or arbitrary output data.
    state = {"magic": MAGIC, "root": str(root), "owned": sorted(owned)}
    write_state(marker, state)
    stage_dirs = {p.name for p in root.glob(".ffpkg-*")}
    shader_stages = {p.name for p in shader.glob(".shader-pack-*")}
    return root, marker, state, stage_dirs, shader_stages


def remove_tree(root, path, *, allow_file=False):
    # Reject symlinks and paths escaping the selected output directory.
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise RuntimeError(f"Refusing to delete linked or external directory: {path}")
    if allow_file:
        if path.is_file():
            path.unlink()
        elif path.exists():
            raise RuntimeError(f"Refusing to delete an unexpected directory: {path}")
    elif path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        raise RuntimeError(f"Refusing to delete a non-directory: {path}")


def cleanup(workspace, shader, mode):
    root, marker, state, stage_dirs, shader_stages = workspace
    errors = []
    targets = [p for p in root.glob(".ffpkg-*") if p.name not in stage_dirs]
    targets += [p for p in shader.glob(".shader-pack-*") if p.name not in shader_stages]
    if mode == "discard":
        targets += [root / name for name in sorted(state["owned"], key=lambda s: s.count("/"), reverse=True)]
    for path in targets:
        try:
            remove_tree(root, path, allow_file=path.relative_to(root).as_posix() in TITLE_FILES)
        except Exception as exc:
            errors.append(str(exc))
    if mode == "discard" and not errors:
        state["owned"] = []
        write_state(marker, state)
    return errors


def stop_group(proc, grace=2):
    """Terminate inherited process group, including compiler grandchildren."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        proc.poll()
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    # Even if the leader exited, children can still be in the group.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=15)
    # Reap the leader and wait until no live group members remain before cleanup.
    deadline = time.monotonic() + 15
    while True:
        live = []
        for p in Path("/proc").glob("[0-9]*/stat"):
            try:
                fields = p.read_text().rsplit(")", 1)[1].split()
                if int(fields[2]) == proc.pid and fields[0] not in ("Z", "X"):
                    live.append(p)
            except (OSError, ValueError, IndexError):
                pass
        if not live:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("Could not confirm all compiler processes stopped; no files deleted")
        time.sleep(0.1)


def supervise(options, cancel_file, child_command=None, convert=linux_path):
    title = convert(options["title_dir"])
    shader = convert(options["shader_cache_dir"])
    # Normalize parent path but keep final components visible to symlink checks.
    title = title.parent.resolve() / title.name
    shader = shader.parent.resolve() / shader.name
    cancel_file = convert(cancel_file)
    def requested():
        try:
            mode = cancel_file.read_text(encoding="ascii").strip()
        except FileNotFoundError:
            return None
        return mode if mode in ("keep", "discard") else None
    # Serialize builds within this private distro (including cleanup).
    lock_path = Path.home() / ".orbitals-build.lock"
    with lock_path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another Orbitals build is already active")
        if requested():
            print(CANCELLED + json.dumps("Cancelled before compilation began; no output changed."), flush=True)
            return 0
        workspace = prepare_workspace(title, shader)
        proc = subprocess.Popen(child_command or [sys.executable, "-u", "-m", "builder.wsl_entry", "build"],
                                stdin=subprocess.PIPE, start_new_session=True)
        try:
            try:
                proc.stdin.write((json.dumps(options) + "\n").encode("utf-8"))
                proc.stdin.close()
            except BrokenPipeError:
                pass
            while True:
                rc = proc.poll()
                if rc is not None:
                    if rc == 0:
                        workspace[1].unlink(missing_ok=True)
                    return rc
                mode = requested()
                if mode:
                    print("[cancel] Stopping active Linux build processes...", flush=True)
                    stop_group(proc)
                    errors = cleanup(workspace, shader, mode)
                    if errors:
                        msg = "Build stopped, but some files could not be removed: " + "; ".join(errors)
                    elif mode == "discard":
                        msg = "Build cancelled. Builder-owned incomplete output discarded; pre-existing files and final packages preserved."
                    else:
                        msg = "Build interrupted. Reusable progress kept. Use Build PS5 with the same inputs and output folder to resume."
                    print(CANCELLED + json.dumps(msg), flush=True)
                    return 0
                time.sleep(0.2)
        finally:
            if proc.poll() is None:
                stop_group(proc)


if __name__ == "__main__":
    try:
        data = json.loads(sys.stdin.readline())
        sys.exit(supervise(data["options"], data["cancel_file"]))
    except Exception as exc:
        print(f"[err] {exc}", flush=True)
        sys.exit(1)
