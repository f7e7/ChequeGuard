"""Fail closed before model libraries interpret files from a local HF snapshot."""

from hashlib import file_digest
from pathlib import Path


class CheckpointIntegrityError(ValueError):
    """The snapshot does not match the pinned contents."""


def verify_checkpoint(root: Path, digests: tuple[tuple[str, str], ...]) -> None:
    """Accept only the expected files; HF cache blob symlinks are normal."""
    expected = dict(digests)
    directories = {p.as_posix() for name in expected for p in Path(name).parents if p != Path('.')}
    try:
        for entry in root.rglob('*'):
            name = entry.relative_to(root).as_posix()
            if name in directories and entry.is_dir() and not entry.is_symlink():
                continue
            if name not in expected or not entry.is_file():
                raise CheckpointIntegrityError("Unexpected checkpoint entry; use the documented minimal snapshot")
        for name, digest in digests:
            path = root / name
            if not path.is_file():
                raise CheckpointIntegrityError("Checkpoint is incomplete")
            with path.open('rb') as stream:
                if file_digest(stream, 'sha256').hexdigest() != digest:
                    raise CheckpointIntegrityError("Checkpoint failed SHA-256 verification")
    except OSError as exc:
        raise CheckpointIntegrityError("Checkpoint cannot be read") from exc
