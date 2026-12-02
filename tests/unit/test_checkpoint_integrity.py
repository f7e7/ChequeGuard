"""Checkpoint validation covers inputs the framework might open implicitly."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from chequeguard.multimodal.checkpoint_integrity import CheckpointIntegrityError, verify_checkpoint


class CheckpointIntegrityTests(TestCase):
    def test_hashes_blob_symlinks_and_rejects_unexpected_or_modified_files(self):
        with TemporaryDirectory() as work:
            root = Path(work) / "snapshot"
            root.mkdir()
            config = b'{"model_type":"clip"}'
            blob = Path(work) / "blob"
            blob.write_bytes(config)
            (root / "0_CLIPModel").mkdir()
            (root / "0_CLIPModel/config.json").symlink_to(blob)
            expected = (("0_CLIPModel/config.json", sha256(config).hexdigest()),)
            verify_checkpoint(root, expected)
            extra = root / "0_CLIPModel/generation_config.json"
            extra.write_text('{}')
            with self.assertRaises(CheckpointIntegrityError):
                verify_checkpoint(root, expected)
            extra.unlink()
            blob.write_bytes(config + b' ')
            with self.assertRaises(CheckpointIntegrityError):
                verify_checkpoint(root, expected)
