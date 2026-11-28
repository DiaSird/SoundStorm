"""Resumable, verified downloads and archive extraction (standard library only).

Layout under the destination folder:

    <dest>/_archives/<name>.part       bytes received so far (resumed on the next run)
    <dest>/_archives/<name>            complete archive, size and MD5 verified
    <dest>/_archives/<name>.ok         marker: the archive above passed verification
    <dest>/_archives/<name>.extracted  marker: the archive was fully unpacked into <dest>
    <dest>/_archives/<name>.corrupt    a file that failed verification (kept for inspection)

Corruption safety:
    - A download continues from the end of `.part` with an HTTP Range request.
      If the server ignores the range (answers 200), the file restarts from 0.
    - The MD5 of the whole file is updated while bytes are written; on resume
      the existing `.part` is hashed first. A size or checksum mismatch never
      becomes the final file: it is renamed to `.corrupt` and an error is raised.
    - The final name appears only after verification (atomic rename), and the
      `.extracted` marker only after every member was unpacked, so an
      interruption at any point is detected and redone on the next run.
"""

from __future__ import annotations

import hashlib
import os
import tarfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

CHUNK = 1 << 20  # 1 MiB per read
USER_AGENT = "SoundStorm-downloader"
TIMEOUT_S = 60
MAX_RETRIES = 8  # network errors in a row before giving up

# on_progress(phase, done_bytes, total_bytes). Phases: "checking" (hashing
# an existing file), "downloading", "extracting".
ProgressFn = Callable[[str, int, int], None]


class Cancelled(Exception):
    """Raised when the cancel event is set. Partial files are kept for resuming."""


class DownloadError(Exception):
    """Size or checksum mismatch, or the server failed repeatedly."""


def archive_dir(dest: Path) -> Path:
    return dest / "_archives"


def _check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled()


def _hash_file(
    path: Path,
    hasher,
    on_progress: ProgressFn,
    total: int,
    cancel: threading.Event | None,
) -> int:
    """Feed an existing file into `hasher`. Returns the number of bytes read."""
    done = 0
    with path.open("rb") as f:
        while chunk := f.read(CHUNK * 8):
            _check_cancel(cancel)
            hasher.update(chunk)
            done += len(chunk)
            on_progress("checking", done, total)
    return done


def _set_aside(path: Path) -> Path:
    """Rename a bad file to <name>.corrupt (replacing an older one)."""
    bad = path.with_name(path.name.removesuffix(".part") + ".corrupt")
    path.replace(bad)
    return bad


def _open(url: str, offset: int):
    headers = {"User-Agent": USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    return urllib.request.urlopen(
        urllib.request.Request(url, headers=headers), timeout=TIMEOUT_S
    )


def download_file(
    url: str,
    path: Path,
    size: int,
    md5: str | None,
    on_progress: ProgressFn,
    cancel: threading.Event | None = None,
    algo: str = "md5",
) -> bool:
    """Download `url` to `path`, resuming `<path>.part`. Returns False if it was
    already complete and verified (nothing downloaded).

    `md5` is the expected hex digest of hash `algo` ("md5" or e.g. "sha256")."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    ok_marker = path.with_name(path.name + ".ok")
    expected = md5 or f"size:{size}"
    new_hasher = lambda: hashlib.new(algo)  # noqa: E731

    # Already downloaded: trust the marker, otherwise verify once.
    if path.is_file():
        if (
            ok_marker.is_file()
            and ok_marker.read_text().strip() == expected
            and path.stat().st_size == size
        ):
            return False
        hasher = new_hasher()
        good = path.stat().st_size == size and (
            _hash_file(path, hasher, on_progress, size, cancel) == size
            and (md5 is None or hasher.hexdigest() == md5)
        )
        if good:
            ok_marker.write_text(expected)
            return False
        _set_aside(path)

    hasher = new_hasher()
    offset = part.stat().st_size if part.is_file() else 0
    if offset > size:  # cannot be ours: start over
        _set_aside(part)
        offset = 0
    if offset:
        _hash_file(part, hasher, on_progress, size, cancel)

    retries = 0
    while offset < size:
        _check_cancel(cancel)
        try:
            response = _open(url, offset)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and offset == size:
                break
            raise DownloadError(f"HTTP {exc.code} for {url}") from exc
        except OSError as exc:  # DNS, refused, timeout
            retries += 1
            if retries > MAX_RETRIES:
                raise DownloadError(f"{url}: {exc}") from exc
            time.sleep(min(30, 2**retries))
            continue

        with response:
            if offset and response.status == 200:
                # The server ignored the Range header: restart from zero.
                offset, hasher = 0, new_hasher()
                part.unlink(missing_ok=True)
            elif response.status == 206:
                content_range = response.headers.get(
                    "Content-Range", ""
                )  # bytes a-b/total
                start = content_range.split(" ")[-1].split("-")[0]
                if not start.isdigit() or int(start) != offset:
                    raise DownloadError(
                        f"unexpected Content-Range {content_range!r} for {url}"
                    )
            with part.open("ab") as f:
                try:
                    while chunk := response.read(CHUNK):
                        _check_cancel(cancel)
                        f.write(chunk)
                        hasher.update(chunk)
                        offset += len(chunk)
                        retries = 0
                        on_progress("downloading", offset, size)
                        if offset > size:
                            break
                except (
                    OSError,
                    urllib.error.URLError,
                ) as exc:  # connection dropped: resume
                    retries += 1
                    if retries > MAX_RETRIES:
                        raise DownloadError(f"{url}: {exc}") from exc
                    time.sleep(min(30, 2**retries))
                finally:
                    f.flush()
                    os.fsync(f.fileno())
        if offset > size:
            break

    if offset != size:
        bad = _set_aside(part)
        raise DownloadError(
            f"{path.name}: got {offset} bytes, expected {size} (kept as {bad.name})"
        )
    if md5 is not None and hasher.hexdigest() != md5:
        bad = _set_aside(part)
        raise DownloadError(
            f"{path.name}: {algo.upper()} mismatch (kept as {bad.name})"
        )
    part.replace(path)
    ok_marker.write_text(expected)
    return True


class _CountingReader:
    """File wrapper that reports how many compressed bytes were read."""

    def __init__(self, f, on_read: Callable[[int], None]) -> None:
        self.f, self.on_read, self.done = f, on_read, 0

    def read(self, n: int = -1) -> bytes:
        data = self.f.read(n)
        self.done += len(data)
        self.on_read(self.done)
        return data


def extract_archive(
    path: Path,
    dest: Path,
    on_progress: ProgressFn,
    cancel: threading.Event | None = None,
) -> None:
    """Unpack a .tar / .tar.gz into `dest`, then write the `.extracted` marker.

    Interrupted extractions are simply redone (members are overwritten).
    """
    if not path.name.endswith((".tar", ".tar.gz", ".tgz")):
        raise DownloadError(f"unsupported archive type: {path.name}")
    total = path.stat().st_size
    with path.open("rb") as raw:
        reader = _CountingReader(
            raw, lambda done: on_progress("extracting", done, total)
        )
        # "r|*" streams the archive once (no seeking), which suits large files.
        with tarfile.open(fileobj=reader, mode="r|*") as tar:
            for member in tar:
                _check_cancel(cancel)
                # filter="data" rejects absolute paths, ".." and special files.
                tar.extract(member, dest, filter="data")
    path.with_name(path.name + ".extracted").write_text("ok")


def local_state(dest: Path, name: str, size: int) -> dict:
    """What is already on disk for one archive (for display before downloading)."""
    folder = archive_dir(dest)
    final, part = folder / name, folder / (name + ".part")
    if (folder / (name + ".extracted")).is_file():
        return {"state": "extracted", "bytes": size}
    if final.is_file() and (folder / (name + ".ok")).is_file():
        return {"state": "downloaded", "bytes": size}
    if part.is_file():
        return {"state": "partial", "bytes": min(part.stat().st_size, size)}
    return {"state": "missing", "bytes": 0}
