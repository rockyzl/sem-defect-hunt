"""Audit numerical dependencies and exercise the optional preview row decoder."""

import io
import json
import unittest
import zipfile

import numpy as np

from practice.live_controls import REFERENCE
from sprint import q9
from sprint.checks import DATA, model
from sprint.demo import Synthetic


class Resources(unittest.TestCase):
    def test_archives_match_manifest_and_contain_only_numeric_arrays(self):
        manifest = json.loads((DATA / "sha256.json").read_text(encoding="utf-8"))
        self.assertEqual(
            set(manifest), {p.relative_to(DATA).as_posix() for p in DATA.rglob("*.npz")}
        )
        for path in manifest:
            with self.subTest(path=path), zipfile.ZipFile(DATA / path) as archive:
                arrays = model(path)
                self.assertFalse(archive.comment)
                self.assertEqual(len(arrays), len(archive.infolist()))
                for member in archive.infolist():
                    self.assertRegex(member.filename, r"^[A-Za-z0-9_]+\.npy$")
                    self.assertFalse(member.extra or member.comment)
                    with io.BytesIO(archive.read(member)) as stream:
                        a = np.load(stream, allow_pickle=False)
                        self.assertIn(a.dtype.kind, "iuf")
                        self.assertFalse(a.dtype.metadata)
                        self.assertEqual(stream.read(), b"")


class Preview(unittest.TestCase):
    def setUp(self):
        self.command = dict(
            REFERENCE,
            mag=31000,
            stageX=0.0,
            stageY=0.0,
            focus=0.029918,
            detector="inlens",
            reduced=True,
            rsize=25,
            dwell=1.3e-6,
        )
        state = Synthetic().panel(self.command)
        state["readouts"].update(
            t=1.0, frameTime=1.0, scan={"progress": 0.0, "frame": 2, "frozen": False}
        )
        self.box = q9.Box(self.command, 0.0, state)
        self.header = {
            "row0": 288,
            "rows": 96,
            "col0": 384,
            "width": 256,
            "frame": 1,
            "depth": 8,
            "t": 0.5,
            "settings": self.command,
        }
        self.data = np.arange(192 * 256, dtype=np.uint8).reshape(192, 256)

    def test_two_complete_chunks(self):
        self.box.put(self.header, self.data[:96].tobytes())
        with self.assertRaises(ValueError):
            self.box.finish()
        self.box.put(dict(self.header, t=1.0, row0=384), self.data[96:].tobytes())
        np.testing.assert_array_equal(self.box.finish(), self.data)

    def test_incorrect_rows_and_stale_settings_are_rejected(self):
        for changes in [
            {"t": 0},
            {"col0": 0},
            {"depth": 16},
            {"settings": dict(self.command, focus=0.03)},
        ]:
            with self.assertRaises(ValueError):
                self.box.put(dict(self.header, **changes), self.data[:96].tobytes())

    def test_duplicate_chunk_is_rejected(self):
        self.box.put(self.header, self.data[:96].tobytes())
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.box.put(self.header, self.data[:96].tobytes())
