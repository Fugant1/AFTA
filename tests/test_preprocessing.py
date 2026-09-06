import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

from src.preprocessing.preprocess_meld import (
    parse_dialogue_utterance,
    convert_and_save_audio,
    preprocess_meld,
)


class TestMeldPreprocessing(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.input_dir = Path(self.test_dir) / "data" / "meld" / "test"
        self.output_dir = Path(self.test_dir) / "data" / "meld" / "processed" / "test"
        self.output_csv = Path(self.test_dir) / "data" / "meld" / "test_preprocessed.csv"
        self.input_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_parse_dialogue_utterance(self):
        dia, utt = parse_dialogue_utterance("dia0_utt1.wav")
        self.assertEqual(dia, 0)
        self.assertEqual(utt, 1)

        dia, utt = parse_dialogue_utterance("dia142_utt8.mp4")
        self.assertEqual(dia, 142)
        self.assertEqual(utt, 8)

        dia, utt = parse_dialogue_utterance("non_standard_filename.wav")
        self.assertIsNone(dia)
        self.assertIsNone(utt)

    def test_convert_and_save_audio(self):
        sr = 44100
        duration = 1.5
        t = np.linspace(0, duration, int(sr * duration))
        stereo = np.stack([(np.sin(2 * np.pi * 440 * t) * 20000).astype(np.int16)] * 2, axis=1)

        source_file = self.input_dir / "stereo_44k.wav"
        dest_file = self.output_dir / "mono_16k.wav"
        wavfile.write(str(source_file), sr, stereo)

        dur_out = convert_and_save_audio(source_file, dest_file, target_sr=16000)
        self.assertAlmostEqual(dur_out, 1.5, places=2)
        self.assertTrue(dest_file.exists())

        read_sr, read_data = wavfile.read(str(dest_file))
        self.assertEqual(read_sr, 16000)
        self.assertEqual(read_data.ndim, 1)

    def test_preprocess_meld_pipeline(self):
        # Create 3 synthetic sample audio files out of order
        samples = [
            ("dia1_utt0.wav", 1.0),
            ("dia0_utt1.wav", 0.8),
            ("dia0_utt0.wav", 1.2),
        ]
        sr = 22050
        for name, dur in samples:
            t = np.linspace(0, dur, int(sr * dur))
            data = (np.sin(2 * np.pi * 440 * t) * 15000).astype(np.int16)
            wavfile.write(str(self.input_dir / name), sr, data)

        df = preprocess_meld(
            input_dir=self.input_dir,
            output_dir=self.output_dir,
            output_csv=self.output_csv,
            target_sr=16000,
        )

        self.assertTrue(self.output_csv.exists())
        self.assertEqual(list(df.columns), ["audio_path", "time", "utterance", "dialogue"])
        self.assertEqual(len(df), 3)

        # Check sorted order: dia0_utt0, dia0_utt1, dia1_utt0
        self.assertEqual(int(df.iloc[0]["dialogue"]), 0)
        self.assertEqual(int(df.iloc[0]["utterance"]), 0)
        self.assertAlmostEqual(float(df.iloc[0]["time"]), 1.2, places=1)

        self.assertEqual(int(df.iloc[1]["dialogue"]), 0)
        self.assertEqual(int(df.iloc[1]["utterance"]), 1)
        self.assertAlmostEqual(float(df.iloc[1]["time"]), 0.8, places=1)

        self.assertEqual(int(df.iloc[2]["dialogue"]), 1)
        self.assertEqual(int(df.iloc[2]["utterance"]), 0)
        self.assertAlmostEqual(float(df.iloc[2]["time"]), 1.0, places=1)

        # Verify generated audio files exist and are 16kHz mono
        for path_str in df["audio_path"]:
            self.assertTrue(os.path.exists(path_str))
            file_sr, file_data = wavfile.read(path_str)
            self.assertEqual(file_sr, 16000)
            self.assertEqual(file_data.ndim, 1)


if __name__ == "__main__":
    unittest.main()
