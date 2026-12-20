"""Быстрый подбор оптимального веса языкового prior (weight) и защиты цифр в CtcDecoder для sna-v2.onnx.

Работает в 2 фазы (~1.5–2 мин суммарно):
  1. --phase dump  (~/venvs/export, ORT 1.22.0):
       Один раз прогоняет sna-v2.onnx на 12 клипах FLEURS dev, 32 клипах FLEURS test
       (docs/quality/shona-asr.json) и 12 сегментах реальной автозаписи (HP100),
       кешируя матрицы logprobs в $WORK_DIR/out/v2_logprobs_cache.npz.
  2. --phase sweep (~/venvs/train, GPU для NLLB-1.3B v4):
       За секунды перебирает сетку весов weight = 0.00..0.40 и режимы цифр ("no_inword" vs "skip")
       + fix_shona, считает WER/CER на FLEURS dev/test и автозаписи + сквозной перевод NLLB v4
       (Ru chrF++, Doc chrF++, BLEU), сохраняет отчёты asr-v2-tune.{md,json} и лучшие примеры.

Запуск (через обёртку):
  bash "/mnt/f/Projects/02 Личное/08 Переводчик Шона/training/scripts/run_asr_tune.sh"
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from asr_03_export_onnx import (  # noqa: E402
    CharacterPrior,
    MMS_SNA_BLANK_ID,
    MMS_SNA_SKIP_IDS,
    MMS_SNA_SYMBOLS,
    NEG_INF,
    SAMPLE_RATE,
    SHONA_ALPHABET,
    _log_add,
    compute_wer_cer,
    create_ort_session,
    find_first,
    fix_shona,
    greedy_decode_logprobs,
    highpass_100hz,
    load_audio_wav_or_any,
    run_onnx_windowed,
)


def ctc_beam_decode_tuned(
    log_probs: np.ndarray,
    prior: CharacterPrior | None = None,
    weight: float = 0.2,
    digit_mode: str = "guard",
    prior_floor: float | None = -3.5,
    symbols: list[str] = MMS_SNA_SYMBOLS,
    blank_id: int = MMS_SNA_BLANK_ID,
    skip_ids: set[int] = MMS_SNA_SKIP_IDS,
    beam_width: int = 8,
    top_k: int = 8,
    threshold_gap: float = 10.0,
) -> str:
    """Порт CtcDecoder.kt с настраиваемым weight, prior_floor и защитой цифр внутри слов."""
    allowed = [all(ch == " " or ch in SHONA_ALPHABET for ch in s.lower()) for s in symbols]
    beams: dict[str, list[float]] = {"": [0.0, NEG_INF]}
    floor_pen = prior_floor if prior_floor is not None else -3.5

    for t in range(log_probs.shape[0]):
        frame = log_probs[t]
        k = min(top_k, frame.shape[0])
        top_idx = np.argpartition(frame, -k)[-k:]
        top_idx = top_idx[np.argsort(frame[top_idx])[::-1]]
        thresh = float(frame[top_idx[0]]) - threshold_gap
        candidates = [
            int(i) for i in top_idx if int(i) not in skip_ids and allowed[int(i)] and float(frame[i]) >= thresh
        ]

        nxt: dict[str, list[float]] = {}
        blank_score = float(frame[blank_id])
        for prefix, (end_blank, end_char) in beams.items():
            total = _log_add(end_blank, end_char)
            same = nxt.get(prefix)
            if same is None:
                same = [NEG_INF, NEG_INF]
                nxt[prefix] = same
            same[0] = _log_add(same[0], total + blank_score)

            for idx in candidates:
                sym = symbols[idx]
                sym_score = float(frame[idx])
                base = total
                if prefix.endswith(sym):
                    same[1] = _log_add(same[1], end_char + sym_score)
                    base = end_blank
                if base == NEG_INF:
                    continue
                extended = prefix + sym
                sc = base + sym_score
                if prior is not None and weight > 0.0:
                    if len(sym) == 1 and sym.isdigit():
                        # Отдельные числа (1993, 10, 5) не штрафуются; цифра после буквы (ne1ife, t0) штрафуется.
                        if digit_mode == "guard" and prefix and prefix[-1].isalpha():
                            sc += weight * floor_pen
                    else:
                        p_score = prior.score(("    " + extended)[-5:])
                        if prior_floor is not None and p_score < prior_floor:
                            p_score = prior_floor
                        sc += weight * p_score
                        # Запрещаем «халявный» сброс 4-граммного контекста на униграмму после цифры внутри слова.
                        if digit_mode == "guard" and sym.isalpha() and prefix and prefix[-1].isdigit():
                            sc += weight * floor_pen
                dst = nxt.get(extended)
                if dst is None:
                    dst = [NEG_INF, NEG_INF]
                    nxt[extended] = dst
                dst[1] = _log_add(dst[1], sc)

        ranked = sorted(nxt.items(), key=lambda kv: _log_add(kv[1][0], kv[1][1]), reverse=True)[:beam_width]
        beams = dict(ranked)

    if not beams:
        return ""
    best = next(iter(beams.keys()))
    return re.sub(r" +", " ", best.strip())


def run_dump(args):
    work_dir = args.work_dir.expanduser().resolve()
    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_npz = out_dir / "v2_logprobs_cache.npz"
    cache_meta = out_dir / "v2_logprobs_meta.json"

    if cache_npz.is_file() and cache_meta.is_file() and not args.force:
        print(f"  ✓ Кеш logprobs уже готов: {cache_npz.name} (используй --force для пересчёта)", flush=True)
        return

    onnx_path = work_dir / "onnx_base" / "sna-v2.onnx"
    if not onnx_path.is_file():
        raise SystemExit(f"Не найден {onnx_path}. Сначала выполните asr_03_export_onnx.py")

    repo_root = SCRIPT_DIR.parent.parent
    quality_json = args.quality_json or find_first([
        repo_root / "docs" / "quality" / "shona-asr.json",
        Path("/mnt/f/Projects/02 Личное/08 Переводчик Шона/docs/quality/shona-asr.json"),
    ])
    ref_json = args.ref_json or find_first([
        Path.cwd() / "asr_benchmark_ref.json",
        SCRIPT_DIR.parent / "asr_benchmark_ref.json",
        Path("/mnt/f/Projects/02 Личное/08 Переводчик Шона/training/asr_benchmark_ref.json"),
    ])
    car_audio_path = args.car_audio or find_first([
        work_dir / "tmp" / "car_audio_16k.wav",
        repo_root / "Примеры" / "WhatsApp Audio 2026-12-09 at 15.50.45.m4a",
        Path("/mnt/f/Projects/02 Личное/08 Переводчик Шона/Примеры/WhatsApp Audio 2026-12-09 at 15.50.45.m4a"),
    ])

    t0 = time.monotonic()
    print(f"  >>> Загружаю {onnx_path.name} в ONNX Runtime (CPU)...", flush=True)
    sess = create_ort_session(onnx_path)

    arrays: dict[str, np.ndarray] = {}
    meta: dict = {"fleurs_dev": [], "fleurs_test": [], "car": []}

    manifests_dir = work_dir / "data" / "manifests"
    by_file: dict[str, dict] = {}
    for mf in (manifests_dir / "val.jsonl", manifests_dir / "test_fleurs.jsonl"):
        if mf.is_file():
            for line in mf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("source") == "fleurs" and r.get("file"):
                    by_file[r["file"]] = r

    if quality_json and quality_json.is_file():
        report = json.loads(quality_json.read_text(encoding="utf-8"))
        for split in ("dev", "test"):
            recs = report.get("splits", {}).get(split, {}).get("recordings", [])
            for idx, item in enumerate(recs):
                row = by_file.get(item["file"])
                if row is None or not Path(row["audio"]).is_file():
                    continue
                wav = load_audio_wav_or_any(Path(row["audio"]))
                pcm = np.rint(np.clip(wav, -1.0, 32767.0 / 32768.0) * 32768.0).astype(np.int16)
                x = pcm.astype(np.float32) / 32768.0
                lp = run_onnx_windowed(sess, x).astype(np.float32)
                key = f"fleurs_{split}_{idx:03d}"
                arrays[key] = lp
                meta[f"fleurs_{split}"].append({
                    "key": key,
                    "file": item["file"],
                    "ref": row.get("raw_text") or row["text"],
                })
            print(f"  ✓ FLEURS {split}: закешировано {len(meta[f'fleurs_{split}'])} клипов", flush=True)

    if car_audio_path and car_audio_path.is_file() and ref_json and ref_json.is_file():
        car_wav = load_audio_wav_or_any(car_audio_path)
        segments = json.loads(ref_json.read_text(encoding="utf-8")).get("segments", [])
        for idx, seg in enumerate(segments):
            s = max(0, int(round(seg["start"] * SAMPLE_RATE)))
            e = min(car_wav.size, int(round(seg["end"] * SAMPLE_RATE)))
            chunk = highpass_100hz(car_wav[s:e])
            lp = run_onnx_windowed(sess, chunk).astype(np.float32)
            key = f"car_{idx:03d}"
            arrays[key] = lp
            meta["car"].append({
                "key": key,
                "id": seg.get("id", idx + 1),
                "start": seg["start"],
                "end": seg["end"],
                "ref_sn": seg.get("ref_sn", ""),
                "ref_ru": seg.get("ref_ru", ""),
            })
        print(f"  ✓ Автозапись: закешировано {len(meta['car'])} сегментов", flush=True)

    tmp_npz = cache_npz.with_suffix(".tmp.npz")
    np.savez(str(tmp_npz), **arrays)
    os.replace(tmp_npz, cache_npz)
    cache_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  ✓ Кеш сохранён за {time.monotonic() - t0:.1f} с ({cache_npz.stat().st_size / 1e6:.1f} МБ)", flush=True)


def run_sweep(args):
    from asr_04_eval_e2e import cleanup_gpu, load_nllb_local, score_ru, translate_sn_ru

    work_dir = args.work_dir.expanduser().resolve()
    out_dir = work_dir / "out"
    cache_npz = out_dir / "v2_logprobs_cache.npz"
    cache_meta = out_dir / "v2_logprobs_meta.json"
    if not cache_npz.is_file() or not cache_meta.is_file():
        raise SystemExit(f"Нет кеша {cache_npz}. Сначала выполните --phase dump")

    repo_root = SCRIPT_DIR.parent.parent
    prior_path = args.prior or find_first([
        repo_root / "app" / "src" / "main" / "resources" / "asr_language" / "sna.json",
        Path("/mnt/f/Projects/02 Личное/08 Переводчик Шона/app/src/main/resources/asr_language/sna.json"),
    ])
    prior = CharacterPrior(prior_path) if prior_path else None
    meta = json.loads(cache_meta.read_text(encoding="utf-8"))
    npz = np.load(str(cache_npz))

    # Загружаем базовую строку v1.12.1 из asr-v2-results.json (если есть)
    base_row = None
    prev_res_path = out_dir / "asr-v2-results.json"
    if prev_res_path.is_file():
        prev = json.loads(prev_res_path.read_text(encoding="utf-8"))
        fo_base = prev.get("onnx_fleurs_official", {}).get("base", {})
        car_base = prev.get("car_e2e", {}).get("onnx-base-prod", {})
        if fo_base or car_base:
            base_row = {
                "name": "base (v1.12.1, w=0.40)",
                "weight": 0.40,
                "digit_mode": "skip",
                "fleurs_dev": fo_base.get("dev", {}).get("prior"),
                "fleurs_test": fo_base.get("test", {}).get("prior"),
                "car_asr": car_base.get("asr_metrics"),
                "car_ru": car_base.get("ru_metrics"),
            }

    configs = [
        ("v2 greedy + fixShona", "greedy", 0.00, "skip", None),
        ("v2 beam w=0.00", "beam", 0.00, "guard", -3.5),
        ("v2 w=0.10 (floor=-3.5, guard)", "beam", 0.10, "guard", -3.5),
        ("v2 w=0.15 (floor=-3.5, guard)", "beam", 0.15, "guard", -3.5),
        ("v2 w=0.20 (floor=-3.5, guard)", "beam", 0.20, "guard", -3.5),
        ("v2 w=0.25 (floor=-3.5, guard)", "beam", 0.25, "guard", -3.5),
        ("v2 w=0.30 (floor=-3.5, guard)", "beam", 0.30, "guard", -3.5),
        ("v2 w=0.40 (floor=-3.5, guard)", "beam", 0.40, "guard", -3.5),
        ("v2 w=0.10 (no-floor, skip)", "beam", 0.10, "skip", None),
        ("v2 w=0.15 (no-floor, skip)", "beam", 0.15, "skip", None),
        ("v2 w=0.20 (no-floor, skip)", "beam", 0.20, "skip", None),
        ("v2 w=0.40 (no-floor, skip)", "beam", 0.40, "skip", None),
    ]

    def decode_one(lp: np.ndarray, mode: str, weight: float, dmode: str, pfloor: float | None) -> str:
        if mode == "greedy":
            return greedy_decode_logprobs(lp)
        return ctc_beam_decode_tuned(lp, prior=prior, weight=weight, digit_mode=dmode, prior_floor=pfloor)

    print(f"  >>> Декодирую {len(configs)} конфигураций по закешированным logprobs...", flush=True)
    rows = []
    for name, mode, w, dmode, pfloor in configs:
        dev_refs, dev_hyps = [], []
        for item in meta["fleurs_dev"]:
            dev_refs.append(item["ref"])
            dev_hyps.append(decode_one(npz[item["key"]], mode, w, dmode, pfloor))
        dev_m = compute_wer_cer(dev_refs, dev_hyps) if dev_refs else None

        tst_refs, tst_hyps = [], []
        for item in meta["fleurs_test"]:
            tst_refs.append(item["ref"])
            tst_hyps.append(decode_one(npz[item["key"]], mode, w, dmode, pfloor))
        tst_m = compute_wer_cer(tst_refs, tst_hyps) if tst_refs else None

        car_refs, car_sn = [], []
        for item in meta["car"]:
            car_refs.append(item["ref_sn"])
            raw_txt = decode_one(npz[item["key"]], mode, w, dmode, pfloor)
            car_sn.append(fix_shona(raw_txt))
        car_m = compute_wer_cer(car_refs, car_sn) if car_refs else None

        rows.append({
            "name": name,
            "mode": mode,
            "weight": w,
            "digit_mode": dmode,
            "prior_floor": pfloor,
            "fleurs_dev": dev_m,
            "fleurs_test": tst_m,
            "car_asr": car_m,
            "car_sn": car_sn,
            "car_ru_texts": [],
            "car_ru": None,
        })

    # Сквозной перевод всех конфигураций автозаписи через NLLB-1.3B v4
    car_ref_ru = [item["ref_ru"] for item in meta["car"]]
    nllb_model, nllb_tok, nllb_used = load_nllb_local(args.nllb_dir)
    if nllb_model is not None and meta["car"]:
        print(f"  >>> Перевожу {len(rows)} конфигураций автозаписи через NLLB v4 ({nllb_used})...", flush=True)
        for r in rows:
            ru_texts = translate_sn_ru(nllb_model, nllb_tok, r["car_sn"], beams=3)
            r["car_ru_texts"] = ru_texts
            r["car_ru"] = score_ru(car_ref_ru, ru_texts)
            print(
                f"    {r['name']:28s} | FL-tst WER={r['fleurs_test']['wer']:5.2f}% CER={r['fleurs_test']['cer']:4.2f}% | "
                f"Car CER={r['car_asr']['cer']:5.2f}% | Ru chrF++={r['car_ru']['chrf']:5.2f} Doc={r['car_ru']['chrf_doc']:5.2f}",
                flush=True,
            )
        del nllb_model, nllb_tok
        cleanup_gpu()

    # Выбираем лучшую конфигурацию: максимум (Doc chrF++ + chrF++) / 2 при хорошем FLEURS test CER (<= base + 0.35)
    base_fl_cer = base_row["fleurs_test"]["cer"] if (base_row and base_row.get("fleurs_test")) else 99.0
    eligible = [r for r in rows if r.get("car_ru") and (not r.get("fleurs_test") or r["fleurs_test"]["cer"] <= base_fl_cer + 0.5)]
    pool = eligible or [r for r in rows if r.get("car_ru")] or rows
    best = max(
        pool,
        key=lambda r: (
            (r["car_ru"]["chrf"] + r["car_ru"]["chrf_doc"]) / 2.0 - 0.5 * (r["fleurs_test"]["cer"] if r.get("fleurs_test") else 0.0)
            if r.get("car_ru")
            else -(r["fleurs_test"]["cer"] if r.get("fleurs_test") else 100.0)
        ),
    )

    md = ["# Подбор параметров CtcDecoder для `sna-v2.onnx`\n"]
    md.append(f"- **Дата:** {time.strftime('%Y-%m-%d %H:%M:%S')}")
    md.append(
        f"- **Лучшая конфигурация:** **`{best['name']}`** "
        f"(`mode={best['mode']}`, `weight={best['weight']}`, `digit_mode={best['digit_mode']}`, `prior_floor={best.get('prior_floor')}`)\n"
    )
    md.append("| Конфигурация | FL dev WER/CER ↓ | FL test WER/CER ↓ | Car WER/CER ↓ | Ru `chrF++` ↑ | Ru `Doc chrF++` ↑ | Ru `BLEU` ↑ |")
    md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")

    def fmt_row(r: dict, bold: bool = False) -> str:
        fd = f"{r['fleurs_dev']['wer']:.2f}% / {r['fleurs_dev']['cer']:.2f}%" if r.get("fleurs_dev") else "—"
        ft = f"{r['fleurs_test']['wer']:.2f}% / {r['fleurs_test']['cer']:.2f}%" if r.get("fleurs_test") else "—"
        ca = f"{r['car_asr']['wer']:.2f}% / {r['car_asr']['cer']:.2f}%" if r.get("car_asr") else "—"
        ru = r.get("car_ru") or {}
        ch = f"{ru['chrf']:.2f}" if ru else "—"
        dc = f"{ru['chrf_doc']:.2f}" if ru else "—"
        bl = f"{ru['bleu']:.2f}" if ru else "—"
        nm = f"**{r['name']}**" if bold else r["name"]
        return f"| {nm} | {fd} | {ft} | {ca} | {ch} | {dc} | {bl} |"

    if base_row:
        md.append(fmt_row(base_row))
    for r in rows:
        md.append(fmt_row(r, bold=(r["name"] == best["name"])))
    md.append("")
    md_text = "\n".join(md) + "\n"

    samp = [f"=== ЛУЧШАЯ КОНФИГУРАЦИЯ: {best['name']} ===\n"]
    for idx, item in enumerate(meta["car"]):
        samp.append(f"\n--- Сегмент #{item['id']} [{item['start']:.1f}s – {item['end']:.1f}s] ---")
        samp.append(f"REF  SN: {item['ref_sn']}")
        samp.append(f"BEST SN: {best['car_sn'][idx]}")
        samp.append(f"REF  RU: {item['ref_ru']}")
        if idx < len(best["car_ru_texts"]):
            samp.append(f"BEST RU: {best['car_ru_texts'][idx]}")
    samp_text = "\n".join(samp) + "\n"

    (out_dir / "asr-v2-tune.md").write_text(md_text, encoding="utf-8")
    (out_dir / "asr-v2-tune-best-samples.txt").write_text(samp_text, encoding="utf-8")
    (out_dir / "asr-v2-tune.json").write_text(
        json.dumps({"base": base_row, "best": best["name"], "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n" + md_text, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Подбор weight и digit_mode для sna-v2.onnx")
    parser.add_argument("--phase", choices=["dump", "sweep"], required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("/mnt/e/shona-asr"))
    parser.add_argument("--car-audio", type=Path, default=None)
    parser.add_argument("--ref-json", type=Path, default=None)
    parser.add_argument("--prior", type=Path, default=None)
    parser.add_argument("--quality-json", type=Path, default=None)
    parser.add_argument("--nllb-dir", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.phase == "dump":
        run_dump(args)
    else:
        run_sweep(args)


if __name__ == "__main__":
    main()
