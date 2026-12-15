"""Writing files the SDK makes: never through a link or a file someone else put in the folder, never half-written."""
from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


@contextmanager
def replaced(path: str | os.PathLike[str], mode: str = "wb", **kwargs: object) -> Iterator[IO]:  # type: ignore[type-arg]
    """A new private file (0600) in `path`'s folder that becomes `path` when the block ends without an error. Whatever
    `path` was (a file, a link) is replaced, not written through; on an error it is left as it was."""
    path = Path(path)
    fd, staged = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, mode, **kwargs) as f:  # type: ignore[call-overload]
            yield f
        os.replace(staged, path)
    except BaseException:
        Path(staged).unlink(missing_ok=True)
        raise


def open_private(path: str | os.PathLike[str], flags: int) -> int:
    """os.open of a file this SDK owns (0600 when made), refusing a link in its place."""
    return os.open(path, flags | NOFOLLOW | getattr(os, "O_BINARY", 0), 0o600)
