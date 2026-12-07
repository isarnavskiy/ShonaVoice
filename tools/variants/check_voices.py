"""Synthesize a sample with each Piper voice and recognize it back with GigaAM (report only).

    pip install sherpa-onnx==1.12.29 soundfile
    python tools/variants/check_voices.py packs/ samples/
"""
import sys
import time
from pathlib import Path

import sherpa_onnx
import soundfile

TEXT = "Здравствуйте! Как вас зовут? Встреча будет в пятницу в три часа дня."


def main():
    packs, samples = Path(sys.argv[1]), Path(sys.argv[2])
    samples.mkdir(parents=True, exist_ok=True)
    recognizer = None
    giga = packs / "gigaam-ru"
    if (giga / "model.onnx").is_file():
        recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(giga / "model.onnx"), tokens=str(giga / "tokens.txt"), num_threads=4, feature_dim=64)
    for voice in sorted(packs.glob("piper-ru-*")):
        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(voice / "model.onnx"), tokens=str(voice / "tokens.txt"),
                    data_dir=str(packs / "espeak-ng-data")),
                num_threads=4),
            max_num_sentences=1)
        tts = sherpa_onnx.OfflineTts(config)
        started = time.perf_counter()
        audio = tts.generate(TEXT, sid=0, speed=1.0)
        elapsed = time.perf_counter() - started
        seconds = len(audio.samples) / audio.sample_rate
        target = samples / f"{voice.name}.wav"
        soundfile.write(str(target), audio.samples, audio.sample_rate, subtype="PCM_16")
        line = f"{voice.name}: {seconds:.2f} s of audio in {elapsed:.2f} s, {audio.sample_rate} Hz"
        if recognizer is not None:
            import numpy as np
            from math import gcd
            samples16 = np.asarray(audio.samples, dtype=np.float32)
            if audio.sample_rate != 16000:
                from scipy.signal import resample_poly
                g = gcd(16000, audio.sample_rate)
                samples16 = resample_poly(samples16, 16000 // g, audio.sample_rate // g).astype(np.float32)
            stream = recognizer.create_stream()
            stream.accept_waveform(16000, samples16)
            recognizer.decode_stream(stream)
            line += f"\n    GigaAM heard: {stream.result.text}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
