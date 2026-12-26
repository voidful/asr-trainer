import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from module.args import parse_args
from module.local_audio import local_splits, read_pairs
from train import main


class LocalPairTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "資料.csv"
        self.audio = self.root / "一,二.wav"
        sf.write(self.audio, np.zeros((16000, 2)), 8000)
        self.write([[self.audio.name, "00123"]])

    def write(self, rows, header="text"):
        with self.file.open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows([["path", header]] + rows)

    def test_diagnostics_point_to_the_affected_clip(self):
        import contextlib
        import io

        sf.write(self.root / "short.wav", np.ones(8000) * .1, 8000)
        self.write([[self.audio.name, "silent"], ["short.wav", "short"]])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            found = read_pairs(self.file, max_seconds=15, decode=True)
        self.assertEqual(len(found), 1)
        self.assertIn("資料.csv:2: 一,二.wav: silent recording", err.getvalue())
        self.assertIn("資料.csv:3: short.wav: excluded 1.0000s", err.getvalue())

    def test_preview_one_file(self):
        main(["--custom_set_train", str(self.file), "--check_data"])
        self.assertEqual(read_pairs(self.file)[0]["text"], "00123")
        with self.assertRaisesRegex(SystemExit, "two distinct"):
            main(["--custom_set_train", str(self.file)])

    def test_legacy_spelling(self):
        args, _ = parse_args(["--custom_set", str(self.file), "--eval_step", "10"])
        self.assertEqual(args["custom_set_train"], str(self.file))
        self.assertEqual(args["eval_steps"], 10)

    def test_automatic_split_groups_paths(self):
        sf.write(self.root / "b.wav", np.zeros(32000), 16000)
        self.write([[self.audio.name, "A"], [str(self.audio), "B"], ["b.wav", "C"]], "sentence")
        args = {"custom_set_train": self.file}
        train, test = local_splits(args)
        self.assertEqual((train, test), local_splits(args))
        self.assertEqual(len(train) + len(test), 3)
        self.assertFalse({r['path'] for r in train} & {r['path'] for r in test})
        with self.assertRaisesRegex(ValueError, "overlap"):
            local_splits(dict(args, custom_set_test=self.file))

    def test_errors_name_input(self):
        for name, text, why in [("no.wav", "x", "not found"), ("", "x", "missing"),
                                (self.audio.name, "  ", "missing")]:
            self.write([[name, text]])
            with self.assertRaisesRegex(ValueError, ":2: .*" + why):
                read_pairs(self.file)

    def test_signal_length_is_not_mel_bins(self):
        from transformers import WhisperFeatureExtractor, Wav2Vec2FeatureExtractor
        from module.data_processing import prepare_dataset_custom
        row = read_pairs(self.file)[0]
        for key, extractor, shape in [
            ("input_values", Wav2Vec2FeatureExtractor(), (32000,)),
            ("input_features", WhisperFeatureExtractor(chunk_length=3), (80, 300)),
        ]:
            batch = prepare_dataset_custom(dict(row), key, extractor)
            self.assertEqual(batch["lengths"], 32000)
            self.assertEqual(batch[key].shape, shape)
            self.assertEqual(batch["labels"], "00123")

    def test_duration_bound(self):
        with self.assertRaisesRegex(ValueError, "no usable"):
            read_pairs(self.file, max_seconds=2)
