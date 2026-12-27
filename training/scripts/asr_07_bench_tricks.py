"""Быстрая контрольная проверка инженерных трюков v1.18.0 (расклейка слов + ROVER + адаптивный ФВЧ).

Запускается в ~/venvs/train из ~/shona-mt (~1–2 минуты):
  python scripts/asr_07_bench_tricks.py --work-dir /mnt/e/shona-asr

Сравнивает на одних и тех же записях (12 сегментов автозаписи + опционально FLEURS-32/200 + WaxalNLP-200):
  1. База v1.17.0: OmniASR 1B v2 (HP100 + старый fixOmni) + NLLB-1.3B v5
  2. v1.18.0 Трюк #1 + #3: адаптивный ФВЧ + ShonaLexicon расклейщик + фонетические правки
  3. v1.18.0 Трюк #1 + #2 + #3: 3-проходный ROVER (raw + HP100 + 0.95× темп) + расклейщик + NLLB-1.3B v5
"""
import argparse
import gc
import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from asr_03_export_onnx import (  # noqa: E402
    SAMPLE_RATE,
    compute_wer_cer,
    fix_shona,
    highpass_100hz,
    load_audio_wav_or_any,
    rover_fuse,
    rumble_ratio,
)
from asr_06_eval_omniasr import ensure_omniasr_model, find_repo_root, load_jsonl  # noqa: E402
from common import RUS, SNA, progress_bar  # noqa: E402


def _load_bench10():
    spec = importlib.util.spec_from_file_location("_bench10_tricks", str(SCRIPT_DIR / "10_benchmark_asr.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stretch_audio(wav: np.ndarray, factor: float) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    if x.size < 64 or abs(factor - 1.0) < 1e-4:
        return x
    new_len = max(64, int(round(x.size * factor)))
    idx = np.linspace(0, x.size - 1, new_len, dtype=np.float32)
    return np.interp(idx, np.arange(x.size, dtype=np.float32), x).astype(np.float32)


def decode_omni(recognizer, wav: np.ndarray) -> str:
    st = recognizer.create_stream()
    st.accept_waveform(SAMPLE_RATE, wav.astype(np.float32, copy=False))
    recognizer.decode_stream(st)
    return (st.result.text or "").strip()


def main():
    if os.environ.get("TMPDIR", "").startswith("/mnt/"):
        os.environ.pop("TMPDIR", None)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("/mnt/e/shona-asr"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--nllb-dir", default=None, help="Путь к NLLB-1.3B v5 (по умолчанию models/merged-1.3b-v5-pruned)")
    parser.add_argument("--with-clean", action="store_true", help="Также проверить FLEURS-32 + 100 FLEURS + 100 WaxalNLP")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        import sherpa_onnx
    except ImportError as e:
        raise SystemExit("Установите sherpa-onnx: ~/venvs/train/bin/pip install -q sherpa-onnx") from e

    bench_mod = _load_bench10()
    work_dir = args.work_dir.expanduser().resolve()
    repo_root = find_repo_root()
    m_path, t_path, info = ensure_omniasr_model("1b")
    print(f"=== Проверка трюков v1.18.0 | OmniASR 1B v2 ({info['total_mb']} МБ, threads={args.threads}) ===", flush=True)

    recognizer = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
        model=str(m_path), tokens=str(t_path), num_threads=args.threads, provider="cpu"
    )

    # 1. Реальная автозапись WhatsApp (12 сегментов)
    ref_json = repo_root / "training" / "asr_benchmark_ref.json"
    car_audio_path = (
        (work_dir / "tmp" / "car_audio_16k.wav")
        if (work_dir / "tmp" / "car_audio_16k.wav").is_file()
        else (repo_root / "Примеры" / "WhatsApp Audio 2026-12-09 at 15.50.45.m4a")
    )
    car_segments = json.loads(ref_json.read_text(encoding="utf-8"))["segments"]
    car_refs_sn = [s["ref_sn"] for s in car_segments]
    car_refs_ru = [s["ref_ru"] for s in car_segments]
    car_raw_wav = bench_mod.load_audio_16k(car_audio_path)
    car_raw_chunks = bench_mod.slice_segments(car_raw_wav, car_segments)
    car_hp_chunks = [highpass_100hz(c, SAMPLE_RATE) for c in car_raw_chunks]

    raw_v17, hp_v17 = [], []
    raw_v18, hp_v18, adapt_v18, rover2_v18, rover3_v18 = [], [], [], [], []
    rumble_vals = []

    for ch_raw, ch_hp in zip(car_raw_chunks, car_hp_chunks):
        rr = rumble_ratio(ch_raw, SAMPLE_RATE)
        rumble_vals.append(round(rr, 3))
        t_raw = decode_omni(recognizer, ch_raw)
        t_hp = decode_omni(recognizer, ch_hp)
        ch_slow = stretch_audio(ch_raw, 1.05)
        t_slow = decode_omni(recognizer, highpass_100hz(ch_slow, SAMPLE_RATE) if rr >= 0.18 else ch_slow)

        raw_v17.append(fix_shona(t_raw, use_lexicon=False, use_v18_phonetic=False))
        hp_v17.append(fix_shona(t_hp, use_lexicon=False, use_v18_phonetic=False))

        c_raw = fix_shona(t_raw)
        c_hp = fix_shona(t_hp)
        c_slow = fix_shona(t_slow)
        raw_v18.append(c_raw)
        hp_v18.append(c_hp)
        adapt_v18.append(c_hp if rr >= 0.18 else c_raw)
        rover2_v18.append(rover_fuse([c_raw, c_hp]))
        rover3_v18.append(rover_fuse([c_raw, c_hp, c_slow]))

    print(f"Rumble ratios (<100 Гц) по 12 сегментам автозаписи: {rumble_vals}", flush=True)

    clean_lines = []
    if args.with_clean:
        manifests_dir = work_dir / "data" / "manifests"
        rng = random.Random(args.seed)
        for name, fname, lim in [("FLEURS", "test_fleurs.jsonl", 100), ("WaxalNLP", "test_waxal.jsonl", 100)]:
            rows = [r for r in load_jsonl(manifests_dir / fname) if Path(r["audio"]).is_file()]
            if len(rows) > lim:
                rows = rng.sample(rows, lim)
            refs_c, hyps_raw, hyps_v18 = [], [], []
            for i, r in enumerate(rows, 1):
                wav = load_audio_wav_or_any(Path(r["audio"]))
                rr = rumble_ratio(wav, SAMPLE_RATE)
                t = decode_omni(recognizer, highpass_100hz(wav, SAMPLE_RATE) if rr >= 0.18 else wav)
                refs_c.append(r.get("raw_text") or r["text"])
                hyps_raw.append(t)
                hyps_v18.append(fix_shona(t))
                if i % 50 == 0 or i == len(rows):
                    print(f"  {name}: {progress_bar(i, len(rows), 14)} ({i}/{len(rows)})", flush=True)
            m0 = compute_wer_cer(refs_c, hyps_raw)
            m1 = compute_wer_cer(refs_c, hyps_v18)
            clean_lines.append(
                f"| `{name} ({len(rows)})` | {m0['wer']:.2f}% / {m0['cer']:.2f}% | {m1['wer']:.2f}% / {m1['cer']:.2f}% | "
                f"{m1['wer']-m0['wer']:+.2f} / {m1['cer']-m0['cer']:+.2f} |"
            )

    del recognizer
    gc.collect()

    # 2. Сквозной перевод через NLLB-1.3B v5 (если есть) или v4
    nllb_dir = args.nllb_dir
    if not nllb_dir:
        for cand in ("models/merged-1.3b-v5-pruned", "models/merged-1.3b-pruned"):
            if Path(cand).is_dir():
                nllb_dir = cand
                break
    nllb_model, nllb_tok, nllb_used = bench_mod.load_nllb_v4(nllb_dir)

    configs = [
        ("v1.17: raw + fixOmni", raw_v17),
        ("v1.17: HP100 + fixOmni", hp_v17),
        ("v1.18: raw + Splitter + Phonetic", raw_v18),
        ("v1.18: HP100 + Splitter + Phonetic", hp_v18),
        ("v1.18: Adaptive HPF + Splitter", adapt_v18),
        ("v1.18: ROVER x2 (raw+HP100)", rover2_v18),
        ("v1.18: ROVER x3 (raw+HP100+0.95x)", rover3_v18),
    ]

    md = ["# Проверка инженерных трюков `v1.18.0` (`ShonaLexicon` + `AsrRover` + адаптивный ФВЧ)\n"]
    md.append(f"- **Переводчик NLLB:** `{nllb_used or 'не найден'}`")
    md.append(f"- **Rumble ratio автозаписи:** `{rumble_vals}`\n")
    if clean_lines:
        md.append("## Чистая речь (контроль отсутствия регрессий)\n")
        md.append("| Набор | Raw WER / CER ↓ | v1.18 WER / CER ↓ | Дельта |")
        md.append("| --- | ---: | ---: | ---: |")
        md.extend(clean_lines)
        md.append("")

    md.append("## Реальная автозапись WhatsApp (12 сегментов)\n")
    md.append("| Конфигурация | WER ↓ | CER ↓ | Ru `chrF++` ↑ | Doc `chrF++` ↑ | BLEU ↑ |")
    md.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for label, txts in configs:
        m_asr = compute_wer_cer(car_refs_sn, txts)
        if nllb_model is not None:
            ru = bench_mod.nllb_translate_list(nllb_model, nllb_tok, txts, SNA, RUS, beams=3)
            m_ru = bench_mod.score_ru(car_refs_ru, ru)
            md.append(
                f"| `{label}` | {m_asr['wer']:.2f}% | {m_asr['cer']:.2f}% | "
                f"**{m_ru['chrf']}** | **{m_ru['chrf_doc']}** | {m_ru['bleu']} |"
            )
        else:
            md.append(f"| `{label}` | {m_asr['wer']:.2f}% | {m_asr['cer']:.2f}% | — | — | — |")

    if nllb_model is not None:
        del nllb_model, nllb_tok
        bench_mod.cleanup_gpu()

    report = "\n".join(md) + "\n"
    print("\n" + report, flush=True)
    for dest in (work_dir / "out", repo_root / "training" / "out", Path("/mnt/f/Projects/02 Личное/08 Переводчик Шона/training/out")):
        if dest.parent.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "tricks-bench-report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
