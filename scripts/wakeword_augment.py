"""Write reproducible microphone, room and background variants of a split manifest."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import signal
import soundfile as sf

from wakeword_dataset import RATE, save_wave


def waveform(root, row):
    audio, rate = sf.read(root / row["path"], dtype="float32")
    if audio.ndim != 1 or rate != RATE or not len(audio):
        raise ValueError(f"Expected nonempty mono {RATE} Hz audio in {row['path']}")
    return audio


def render(row, audio, backgrounds, rng):
    speed = int(rng.integers(89, 113))
    speech = signal.resample_poly(audio, 100, speed)
    lead = int(rng.integers(0, RATE // 3))
    speech = np.pad(speech, (lead, RATE // 4))
    # Early reflections and a decaying diffuse tail with a direct path at sample zero.
    decay = float(rng.uniform(0.08, 0.4))
    t = np.arange(int(RATE * decay)) / RATE
    tail = rng.normal(size=len(t)) * np.exp(-6.91 * t / decay)
    tail[:int(0.008 * RATE)] = 0
    impulse = tail * rng.uniform(0.1, 0.6) / np.linalg.norm(tail)
    impulse[0] = 1
    speech = signal.fftconvolve(speech, impulse)[:len(speech)]
    if row["label"]:
        start = lead + int(row["phrase_onset_s"] * RATE * 100 / speed)
        end = lead + int(row["phrase_offset_s"] * RATE * 100 / speed)
        reference = speech[start:max(start+1, end)]
    else:
        reference = speech
    foreground_rms = max(0.004, float(np.sqrt(np.mean(reference**2))))
    background, bed = backgrounds[int(rng.integers(len(backgrounds)))]
    offset = int(rng.integers(len(bed)))
    bed = bed[(np.arange(len(speech)) + offset) % len(bed)]
    hiss = signal.lfilter([1], [1, -rng.uniform(0.1, 0.93)], rng.normal(size=len(bed)))
    bed = bed / max(1e-6, np.sqrt(np.mean(bed**2))) + 0.25 * hiss / np.std(hiss)
    snr = float(rng.uniform(5, 25))
    mix = speech + bed * (foreground_rms * 10 ** (-snr / 20) / np.sqrt(np.mean(bed**2)))
    low, high = int(rng.integers(50, 320)), int(rng.integers(2800, 7500))
    band = signal.butter(3, [low, high], btype="bandpass", fs=RATE, output="sos")
    gain = float(rng.uniform(0.5, 2.0))
    output = np.tanh(gain * signal.sosfilt(band, mix))
    effects = dict(speed=speed / 100, lead_samples=lead, room_rt60_s=decay, band_hz=[low, high],
                   background_id=background["id"], background_offset_samples=offset, snr_db=snr, gain=gain)
    return output, effects


def augment(manifest, output, seed, train_variants, eval_variants, human_train_variants=None, workers=4):
    root = manifest.parent
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf8").splitlines()]
    if manifest.resolve() == output.resolve():
        raise ValueError("The output manifest needs a separate path")
    pools = defaultdict(list)
    for row in rows:
        if row["category"] == "noise":
            pools[row["split"]].append((row, waveform(root, row)))
    output.parent.mkdir(exist_ok=True, parents=True)
    (output.parent / "effects").mkdir(exist_ok=True)
    temporary = output.with_suffix(".tmp")

    def variants(row):
        original = dict(row, path=Path(os.path.relpath(root / row["path"], output.parent)).as_posix())
        batch = [original]
        if row["category"] not in {"positive", "adversarial", "speech"}:
            return batch
        audio = waveform(root, row)
        count = eval_variants
        if row["split"] == "train":
            count = train_variants
            if row.get("human_recording") and human_train_variants is not None:
                count = human_train_variants
        for index in range(count):
            key = hashlib.sha256(f"room-mic-v1/{seed}/{row['id']}/{index}".encode()).hexdigest()[:24]
            rng = np.random.default_rng(int(key, 16))
            result, effects = render(row, audio, pools[row["split"]], rng)
            path = Path("effects", key + ".wav")
            save_wave(output.parent / path, result)
            variant = dict(row, id=key, parent_id=row["id"], path=path.as_posix(), effects=effects,
                           sha256=hashlib.sha256((output.parent / path).read_bytes()).hexdigest(),
                           duration_s=len(result) / RATE)
            variant.pop("pcm_sha256", None)
            if row["label"]:
                for bound in ("phrase_onset_s", "phrase_offset_s"):
                    variant[bound] = effects["lead_samples"] / RATE + row[bound] / effects["speed"]
            batch.append(variant)
        return batch

    with ThreadPoolExecutor(max_workers=workers) as pool, temporary.open("w", encoding="utf8", newline="\n") as stream:
        for batch in pool.map(variants, rows):
            for row in batch:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1071)
    parser.add_argument("--train-variants", type=int, default=2)
    parser.add_argument("--eval-variants", type=int, default=1)
    parser.add_argument("--human-train-variants", type=int,
                        help="Override the training count for utterances marked human_recording")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    augment(args.manifest, args.output, args.seed, args.train_variants, args.eval_variants,
            args.human_train_variants, args.workers)
