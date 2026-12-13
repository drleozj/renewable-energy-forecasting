"""Windows process locks for resumable workers; no scientific state is changed."""
import errno
import msvcrt
from pathlib import Path
import time


def acquire_lock(path, wait=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as init:
            init.write(b"0")
    except FileExistsError:
        pass
    # Do not write the existing byte: another process may already lock it.
    handle = path.open("r+b")
    announced = False
    while True:
        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            return handle
        except OSError as exc:
            if not wait or exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                handle.close()
                raise RuntimeError(f"Worker lock unavailable: {path}") from exc
            if not announced:
                print(f"WAIT existing writer: {path.name}; completed artifacts will be reused", flush=True)
                announced = True
            time.sleep(5)
