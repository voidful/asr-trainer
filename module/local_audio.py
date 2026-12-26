"""Read training CSVs without inferring transcript types or downloading models."""
import csv
import math
import random
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf


RATE = 16000


def load_audio(path):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"{path}: expected nonempty finite audio")
    samples = samples.mean(axis=1)
    if rate != RATE:
        factor = math.gcd(RATE, rate)
        samples = resample_poly(samples, RATE // factor, rate // factor)
    return samples


def read_pairs(source, max_seconds=None, decode=False):
    source = Path(source).resolve()
    records = []
    excluded = 0
    with source.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames or []
        key = "sentence" if "sentence" in fields else "text"
        if "path" not in fields or key not in fields or len(fields) != len(set(fields)):
            raise ValueError(f"{source}: expected a path,text or path,sentence header")
        for row in reader:
            location = f"{source}:{reader.line_num}"
            if None in row or not (row["path"] or "").strip() or not (row[key] or "").strip():
                raise ValueError(f"{location}: missing path or transcript, or unquoted comma")
            path = source.parent / row["path"]
            if not path.is_file() and Path(row["path"]).is_file():
                path = Path(row["path"])  # legacy paths relative to the working directory
            if not path.is_file():
                raise ValueError(f"{location}: audio not found: {path}")
            try:
                if decode:
                    audio = load_audio(path)
                    length = len(audio)
                    if not np.any(audio):
                        print(f"{location}: {path.name}: silent recording after mono mixdown "
                              "(all samples are zero)", file=sys.stderr)
                else:
                    info = sf.info(path)
                    length = math.ceil(RATE * info.frames / info.samplerate)
                if length <= 0:
                    raise ValueError("empty recording")
            except (OSError, ValueError, RuntimeError) as exc:
                raise ValueError(f"{location}: cannot read {path}: {exc}") from exc
            if max_seconds and not RATE < length < max_seconds * RATE:
                if decode:
                    print(f"{location}: {path.name}: excluded {length / RATE:.4f}s "
                          f"(expected 1s < duration < {max_seconds}s after resampling)", file=sys.stderr)
                excluded += 1
                continue
            records.append({"path": str(path.resolve()), "text": row[key]})
    if excluded:
        print(f"{source.name}: {excluded} rows outside duration limits")
    if not records:
        raise ValueError(f"{source}: no usable pairs")
    return records


def local_splits(args):
    """Resolve and validate paths before loading weights or writing output."""
    if "custom_set_train" not in args:
        raise ValueError("Provide --custom_set_train train.csv")
    check = args.get("check_data", False)
    options = {"max_seconds": args.get("max_input_length_in_sec"), "decode": check}
    train = read_pairs(args["custom_set_train"], **options)
    paths = sorted({item["path"] for item in train})
    if "custom_set_test" in args:
        test = read_pairs(args["custom_set_test"], **options)
        overlap = set(paths).intersection(item["path"] for item in test)
        if overlap:
            raise ValueError(f"Train/test path overlap ({len(overlap)}): {min(overlap)}")
    elif len(paths) == 1:
        if not check:
            raise ValueError("Use two distinct recordings or supply a separate --custom_set_test CSV")
        print("Preview only. A second recording is required for training.")
        test = []
    else:
        random.Random(42).shuffle(paths)
        reserved = set(paths[:math.ceil(len(paths) / 10)])
        test = [item for item in train if item["path"] in reserved]
        train = [item for item in train if item["path"] not in reserved]
    print(f"train={len(train)} test={len(test)} mono {RATE} Hz")
    return train, test
