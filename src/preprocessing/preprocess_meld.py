import argparse
import math
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import wavfile
from tqdm import tqdm


SUPPORTED_EXTENSIONS = {".wav", ".mp4", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}


def parse_dialogue_utterance(filename: str) -> Tuple[Optional[int], Optional[int]]:
    """
    Extracts (dialogue_id, utterance_id) from standard MELD filenames
    e.g. 'dia0_utt1.wav', 'dia125_utt3.mp4'.
    """
    match = re.search(r"dia(?P<dia>\d+)_utt(?P<utt>\d+)", filename, re.IGNORECASE)
    if match:
        return int(match.group("dia")), int(match.group("utt"))
    return None, None


def read_audio_file(file_path: Path) -> Tuple[np.ndarray, int]:
    """
    Reads an audio or video file and returns (waveform_mono_float32, sample_rate).
    Supports WAV natively via scipy and MP4/other media containers via PyAV.
    """
    ext = file_path.suffix.lower()

    if ext == ".wav":
        try:
            sr, raw = wavfile.read(str(file_path))
            if raw.dtype == np.int16:
                wave = raw.astype(np.float32) / 32768.0
            elif raw.dtype == np.int32:
                wave = raw.astype(np.float32) / 2147483648.0
            elif raw.dtype == np.uint8:
                wave = (raw.astype(np.float32) - 128.0) / 128.0
            else:
                wave = raw.astype(np.float32)

            if wave.ndim > 1:
                wave = wave.mean(axis=-1)
            return wave, sr
        except Exception:
            pass

    # PyAV fallback (reads audio tracks from mp4, mp3, flac, etc.)
    try:
        import av

        container = av.open(str(file_path))
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            container.close()
            raise ValueError(f"No audio stream found in '{file_path}'")

        resampler = av.AudioResampler(format="flt", layout="mono")
        frames = []
        for frame in container.decode(audio_stream):
            for resampled in resampler.resample(frame):
                frames.append(resampled.to_ndarray())
        container.close()

        if frames:
            wave = np.concatenate(frames, axis=1).squeeze()
            return wave.astype(np.float32), audio_stream.rate
        raise ValueError(f"Decoded empty audio stream from '{file_path}'")
    except Exception as e:
        raise RuntimeError(f"Failed to read audio from '{file_path}': {e}") from e


def resample_waveform(wave: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resamples 1D float32 audio waveform to target_sr using polyphase filtering."""
    if orig_sr == target_sr:
        return wave
    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    resampled = signal.resample_poly(wave, up, down)
    return resampled.astype(np.float32)


def convert_and_save_audio(
    input_path: Path, output_path: Path, target_sr: int = 16000
) -> float:
    """
    Loads audio, downmixes to mono, resamples to target_sr, and saves as 16-bit PCM WAV.
    Returns duration in seconds.
    """
    wave, orig_sr = read_audio_file(input_path)
    resampled_wave = resample_waveform(wave, orig_sr, target_sr)

    # Convert to 16-bit PCM and write WAV
    pcm16 = (np.clip(resampled_wave, -1.0, 1.0) * 32767.0).astype(np.int16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(output_path), target_sr, pcm16)

    duration_sec = len(pcm16) / float(target_sr)
    return round(duration_sec, 3)


def load_metadata_map(metadata_csv_path: Optional[Path]) -> Dict[Tuple[int, int], str]:
    """Loads dialogue/utterance to transcript mapping if metadata CSV is available."""
    if not metadata_csv_path or not metadata_csv_path.exists():
        return {}

    try:
        df = pd.read_csv(metadata_csv_path)
        dia_col = next((c for c in ["Dialogue_ID", "dialogue_id", "dialogue"] if c in df.columns), None)
        utt_col = next((c for c in ["Utterance_ID", "utterance_id", "utterance"] if c in df.columns), None)
        text_col = next((c for c in ["Utterance", "transcript", "text"] if c in df.columns), None)

        if dia_col and utt_col and text_col:
            meta_map = {}
            for _, row in df.iterrows():
                try:
                    d_id = int(row[dia_col])
                    u_id = int(row[utt_col])
                    meta_map[(d_id, u_id)] = str(row[text_col]).strip()
                except (ValueError, TypeError):
                    continue
            return meta_map
    except Exception:
        pass
    return {}


def preprocess_meld(
    input_dir: Union[str, Path] = "data/meld/test",
    output_dir: Optional[Union[str, Path]] = "data/meld/processed/test",
    output_csv: Union[str, Path] = "data/meld/test_preprocessed.csv",
    target_sr: int = 16000,
    metadata_csv: Optional[Union[str, Path]] = None,
    use_transcript: bool = False,
) -> pd.DataFrame:
    """
    Preprocesses all audios in input_dir (e.g. data/meld/test) to target_sr mono WAVs.
    Generates a CSV with columns: audio_path, time, utterance, dialogue.

    Args:
        input_dir: Directory containing raw audio/video files.
        output_dir: Directory to save preprocessed 16kHz mono WAVs.
        output_csv: Path to output summary CSV file.
        target_sr: Target sampling rate (default: 16000).
        metadata_csv: Optional path to MELD metadata CSV (e.g. test_sent_emo.csv).
        use_transcript: If True and metadata_csv is provided, populates the 'utterance'
                        column with transcript text instead of utterance ID.

    Returns:
        pd.DataFrame containing the processed entries.
    """
    input_dir = Path(input_dir)
    out_dir = Path(output_dir) if output_dir else input_dir
    output_csv = Path(output_csv)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    # Discover candidate files
    audio_files = [
    p for p in input_dir.rglob("*")
    if (
        p.is_file()
        and not p.name.startswith("._")
        and not p.name.startswith(".")
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    ]

    metadata_path = Path(metadata_csv) if metadata_csv else input_dir.parent / "test_sent_emo.csv"
    meta_map = load_metadata_map(metadata_path if metadata_path.exists() else None)

    records: List[dict] = []
    for in_path in tqdm(audio_files, desc="Preprocessing MELD audios"):
        out_path = (out_dir / f"{in_path.stem}.wav").resolve()
        duration_sec = convert_and_save_audio(in_path, out_path, target_sr=target_sr)

        dia_id, utt_id = parse_dialogue_utterance(in_path.stem)
        dialogue = dia_id if dia_id is not None else -1
        utterance = utt_id if utt_id is not None else -1

        if use_transcript and (dia_id, utt_id) in meta_map:
            utterance = meta_map[(dia_id, utt_id)]

        records.append({
            "audio_path": str(out_path),
            "time": duration_sec,
            "utterance": utterance,
            "dialogue": dialogue,
        })

    # Sort sequentially: by dialogue, then by utterance
    def sort_key(rec):
        d = rec["dialogue"] if isinstance(rec["dialogue"], int) else 999999
        u = rec["utterance"] if isinstance(rec["utterance"], int) else 999999
        return (d, u)

    records.sort(key=sort_key)

    df = pd.DataFrame(records, columns=["audio_path", "time", "utterance", "dialogue"])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Preprocessed {len(records)} audios to {out_dir}. Summary saved to {output_csv}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Preprocess MELD test audios to 16kHz mono")
    parser.add_argument(
        "--input-dir",
        type=str,
        default="data/MELD/output_repeated_splits_test",
        help="Path to directory containing input audios/videos",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/MELD/preprocessed_output_repeated_splits_test",
        help="Directory to save preprocessed 16kHz mono WAVs",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="data/MELD/preprocessed_output_repeated_splits_test/test_preprocessed.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--target-sr",
        type=int,
        default=16000,
        help="Target sampling rate (default: 16000)",
    )
    parser.add_argument(
        "--metadata-csv",
        type=str,
        default=None,
        help="Optional path to MELD test_sent_emo.csv metadata file",
    )
    parser.add_argument(
        "--use-transcript",
        action="store_true",
        help="Populate utterance column with transcript text if metadata is provided",
    )
    args = parser.parse_args()

    preprocess_meld(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        output_csv=args.output_csv,
        target_sr=args.target_sr,
        metadata_csv=args.metadata_csv,
        use_transcript=args.use_transcript,
    )


if __name__ == "__main__":
    main()
