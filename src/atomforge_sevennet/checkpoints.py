"""Where each pretrained checkpoint comes from, and getting it (worker side).

sevenn 0.13.0 bundles some checkpoints in its package and downloads the
others from its GitHub releases (sevenn._const). The plugin pins each file
by its sha256. A bundled file is taken from the installed sevenn; a
downloaded one is fetched once into sevenn's own cache directory,
~/.cache/sevennet, where sevenn would also look for it.
"""

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

from atomforge_sevennet.definitions import CHECKPOINTS

CACHE = Path("~/.cache/sevennet").expanduser()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(path: Path, sha256: str, model: str) -> Path:
    found = _sha256(path)
    if found != sha256:
        raise RuntimeError(
            f"the {model} checkpoint at {path} has sha256 {found}, not the "
            f"pinned {sha256}"
        )
    return path


def _download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    # Into a temporary file beside the target and renamed, so that a broken
    # or concurrent download never leaves a partial file under the name.
    fd, partial = tempfile.mkstemp(dir=target.parent, suffix=".partial")
    try:
        with os.fdopen(fd, "wb") as f, urllib.request.urlopen(url) as response:
            while block := response.read(1 << 20):
                f.write(block)
        os.replace(partial, target)
    finally:
        if os.path.exists(partial):
            os.remove(partial)


def checkpoint_path(model: str) -> Path:
    """The checked checkpoint file of a pretrained model."""
    checkpoint = CHECKPOINTS[model]
    if checkpoint.url is None:
        from sevenn import _const

        path = Path(_const._prefix) / checkpoint.directory / checkpoint.file
        if not path.exists():
            raise RuntimeError(
                f"the installed sevenn does not bundle the {model} checkpoint "
                f"({checkpoint.directory}/{checkpoint.file})"
            )
        return _check(path, checkpoint.sha256, model)
    path = CACHE / checkpoint.directory / checkpoint.file
    if not path.exists():
        _download(checkpoint.url, path)
    return _check(path, checkpoint.sha256, model)
