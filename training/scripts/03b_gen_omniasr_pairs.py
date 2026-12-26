"""Шаг 3б (v5). Генерация реальных шумных пар «выход OmniASR 1B v2 → чистый русский» для NLLB v5.

Запускается в ~/venvs/train из ~/shona-mt:
  python scripts/03b_gen_omniasr_pairs.py --max-clips 5000 --threads 8

Как работает:
  1. Читает манифест /mnt/e/shona-asr/data/manifests/train.jsonl и отбирает:
       - все клипы Kittech (живой шонглиш);
       - все клипы FLEURS train (чистая устная речь шона);
       - стратифицированную по дикторам выборку WaxalNLP train до --max-clips.
  2. Прогоняет каждый клип через Meta omniASR-CTC-1B-v2 INT8 (sherpa-onnx CPU, 8 потоков) +
     постобработку fix_shona (v1.16.0). На половине клипов добавляется лёгкая аугментация
     (гул салона/дороги, темп 0.92–1.08×, ФВЧ 100 Гц), чтобы имитировать запись в машине.
     Прогресс сохраняется каждые 100 клипов в --cache (полностью возобновляемо).
  3. Отсеивает пустые и битые расшифровки (CER > 45%).
  4. Переводит чистый эталонный шона (ref_sn) в чистый русский через локальную NLLB-1.3B v4
     маршрутом sn → en → ru (батчами на GPU, с кэшем --ru-cache), сохраняя пары
     (noisy_hyp_sn, clean_ru) в data/clean/omniasr_noise.sna-rus.tsv.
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
from collections import defaultdict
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
)
from asr_06_eval_omniasr import ensure_omniasr_model  # noqa: E402
from common import (  # noqa: E402
    CLEAN,
    ENG,
    OUT,
    RUS,
    SNA,
    good_pair,
    looks_like,
    normalize,
    progress_bar,
    silence_hf_warnings,
    translate_batch,
    write_tsv,
)


def _load_bench10():
    bench_path = SCRIPT_DIR / "10_benchmark_asr.py"
    spec = importlib.util.spec_from_file_location("_bench10_v5", str(bench_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _augment_audio(wav: np.ndarray, rng: random.Random, np_rng: np.random.Generator, do_aug: bool) -> np.ndarray:
    """Лёгкая реалистичная аугментация под телефон/салон авто + ФВЧ 100 Гц как в Android."""
    x = np.asarray(wav, dtype=np.float32)
    if x.size < 1600:
        return x
    if do_aug:
        # 1. Темп речи 0.92..1.08×
        if rng.random() < 0.6:
            rate = rng.uniform(0.92, 1.08)
            new_len = max(1600, int(round(x.size / rate)))
            idx = np.linspace(0, x.size - 1, new_len, dtype=np.float32)
            x = np.interp(idx, np.arange(x.size, dtype=np.float32), x).astype(np.float32)
        # 2. Гул дороги/салона (низкочастотный + розоватый шум, SNR 8..20 дБ)
        if rng.random() < 0.8:
            white = np_rng.standard_normal(x.size).astype(np.float32)
            # Простое экспоненциальное сглаживание (НЧ-гул) без тяжёлых зависимостей
            rumble = np.convolve(white, np.ones(45, dtype=np.float32) / 45.0, mode="same")
            noise = 0.75 * rumble + 0.25 * white
            sig_rms = float(np.sqrt(np.mean(x * x) + 1e-10))
            noi_rms = float(np.sqrt(np.mean(noise * noise) + 1e-10))
            snr_db = rng.uniform(8.0, 20.0)
            scale = sig_rms / (noi_rms * (10.0 ** (snr_db / 20.0)))
            x = np.clip(x + noise * scale, -0.99, 0.99).astype(np.float32)
        # 3. Боевой ФВЧ 100 Гц (в большинстве случаев, как в ShonaVoice)
        if rng.random() < 0.8:
            x = highpass_100hz(x, SAMPLE_RATE)
    else:
        # На чистых клипах — половина через ФВЧ 100 Гц, половина raw
        if rng.random() < 0.5:
            x = highpass_100hz(x, SAMPLE_RATE)
    return x


def select_clips(manifest_path: Path, max_clips: int, seed: int) -> list[dict]:
    """Отбирает все Kittech + все FLEURS train + стратифицированный WaxalNLP train."""
    if not manifest_path.is_file():
        raise SystemExit(
            f"Не найден манифест {manifest_path}. Сначала подготовьте аудио-датасет через asr_01_prepare_data.py."
        )
    by_source: dict[str, list[dict]] = defaultdict(list)
    with manifest_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            r = json.loads(line)
            audio = r.get("audio", "")
            ref = normalize(r.get("raw_text") or r.get("text") or "")
            dur = float(r.get("duration") or 0.0)
            if not audio or not Path(audio).is_file() or len(ref) < 4:
                continue
            if dur > 0 and (dur < 0.8 or dur > 25.0):
                continue
            src = (r.get("source") or "other").lower()
            r["_ref"] = ref
            r["_id"] = r.get("id") or Path(audio).stem
            by_source[src].append(r)

    rng = random.Random(seed)
    picked: list[dict] = []
    # Приоритет: весь Kittech (живой шонглиш) и весь FLEURS train
    for key in ("kittech", "fleurs"):
        rows = list(by_source.pop(key, []))
        rng.shuffle(rows)
        picked.extend(rows)

    rest_all: list[dict] = []
    for key in sorted(by_source.keys()):
        rest_all.extend(by_source[key])

    if max_clips <= 0:
        rng.shuffle(rest_all)
        picked.extend(rest_all)
    else:
        need = max(0, max_clips - len(picked))
        if need > 0 and rest_all:
            # Стратификация по speaker_id, чтобы покрыть максимум разных голосов WaxalNLP
            by_spk: dict[str, list[dict]] = defaultdict(list)
            for r in rest_all:
                by_spk[str(r.get("speaker_id") or "")].append(r)
            spks = list(by_spk.keys())
            rng.shuffle(spks)
            for s in spks:
                rng.shuffle(by_spk[s])
            waxal_picked: list[dict] = []
            idx = 0
            while len(waxal_picked) < need:
                added_round = False
                for s in spks:
                    bucket = by_spk[s]
                    if idx < len(bucket):
                        waxal_picked.append(bucket[idx])
                        added_round = True
                        if len(waxal_picked) >= need:
                            break
                if not added_round:
                    break
                idx += 1
            picked.extend(waxal_picked)
        elif len(picked) > max_clips:
            picked = picked[:max_clips]

    counts = defaultdict(int)
    for r in picked:
        counts[(r.get("source") or "other").lower()] += 1
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"Отобрано клипов: {len(picked)} ({summary})", flush=True)
    return picked


def load_jsonl_map(path: Path, key_field: str) -> dict[str, dict]:
    data: dict[str, dict] = {}
    if not path.is_file():
        return data
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                k = rec.get(key_field)
                if k:
                    data[k] = rec
            except json.JSONDecodeError:
                continue
    return data


def batched_translate(model, tok, texts: list[str], src_lang: str, tgt_lang: str, batch_size: int, beams: int, label: str) -> list[str]:
    if not texts:
        return []
    order = sorted((i for i in range(len(texts)) if (texts[i] or "").strip()), key=lambda i: len(texts[i]))
    result = [""] * len(texts)
    total = len(order)
    if total == 0:
        return result
    done = 0
    t0 = time.perf_counter()
    for b_idx, start in enumerate(range(0, total, batch_size)):
        ids = order[start : start + batch_size]
        batch = [texts[i] for i in ids]
        hyps = translate_batch(model, tok, batch, src_lang, tgt_lang, num_beams=beams, max_new_tokens=200)
        for i, h in zip(ids, hyps):
            result[i] = normalize(h)
        done += len(ids)
        if done == total or b_idx % 5 == 0:
            el = time.perf_counter() - t0
            rate = done / max(0.1, el)
            print(f"  {label:<24} {progress_bar(done, total, 18)} ({done}/{total}, {rate:.1f} фр/с)", flush=True)
    return result


def main():
    if os.environ.get("TMPDIR", "").startswith("/mnt/"):
        os.environ.pop("TMPDIR", None)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("/mnt/e/shona-asr/data/manifests/train.jsonl"))
    parser.add_argument("--max-clips", type=int, default=5000, help="Сколько клипов прогнать (0 = все)")
    parser.add_argument("--threads", type=int, default=8, help="Потоков CPU для omniASR INT8")
    parser.add_argument("--aug-prob", type=float, default=0.5, help="Доля клипов с шумовой/темповой аугментацией")
    parser.add_argument("--max-cer", type=float, default=45.0, help="Макс. допустимый CER клипа (%)")
    parser.add_argument("--nllb-dir", default=None, help="Путь к локальной NLLB-1.3B v4")
    parser.add_argument("--batch-size", type=int, default=16, help="Батч для GPU-перевода NLLB v4")
    parser.add_argument("--beams", type=int, default=3)
    parser.add_argument("--cache", type=Path, default=OUT / "omniasr_synth_cache.jsonl")
    parser.add_argument("--ru-cache", type=Path, default=OUT / "omniasr_ru_cache.jsonl")
    parser.add_argument("--out", type=Path, default=CLEAN / "omniasr_noise.sna-rus.tsv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        import sherpa_onnx
    except ImportError as e:
        raise SystemExit("Установите sherpa-onnx: ~/venvs/train/bin/pip install -q sherpa-onnx") from e

    clips = select_clips(args.manifest, args.max_clips, args.seed)
    if not clips:
        raise SystemExit("Нет подходящих клипов для прогона OmniASR.")

    # --- Этап 1: Распознавание через OmniASR 1B v2 INT8 (возобновляемо) ---
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    asr_cache = load_jsonl_map(args.cache, "id")
    todo = [r for r in clips if r["_id"] not in asr_cache]
    print(f"[1/2] Кэш OmniASR: уже готово {len(clips) - len(todo)} / {len(clips)}, осталось {len(todo)}", flush=True)

    if todo:
        m_path, t_path, info = ensure_omniasr_model("1b")
        print(f"  Загружаю omniASR-1B-v2 INT8 ({info['total_mb']} МБ, threads={args.threads})...", flush=True)
        recognizer = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
            model=str(m_path),
            tokens=str(t_path),
            num_threads=args.threads,
            provider="cpu",
        )
        rng = random.Random(args.seed + 101)
        np_rng = np.random.default_rng(args.seed + 101)
        buf: list[dict] = []
        total_audio_s = 0.0
        t0 = time.perf_counter()

        def flush_buf():
            if not buf:
                return
            with args.cache.open("a", encoding="utf-8") as fout:
                for rec in buf:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
            buf.clear()

        for i, r in enumerate(todo, 1):
            wav = load_audio_wav_or_any(Path(r["audio"]))
            total_audio_s += wav.size / float(SAMPLE_RATE)
            do_aug = rng.random() < args.aug_prob
            proc_wav = _augment_audio(wav, rng, np_rng, do_aug)
            stream = recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, proc_wav.astype(np.float32, copy=False))
            recognizer.decode_stream(stream)
            raw_hyp = normalize(stream.result.text or "")
            hyp = normalize(fix_shona(raw_hyp)) if raw_hyp else ""
            ref = r["_ref"]
            cer = compute_wer_cer([ref], [hyp])["cer"] if hyp else 100.0
            rec = {
                "id": r["_id"],
                "source": (r.get("source") or "other").lower(),
                "ref_sn": ref,
                "hyp_sn": hyp,
                "cer": round(cer, 2),
                "aug": do_aug,
            }
            asr_cache[rec["id"]] = rec
            buf.append(rec)
            if len(buf) >= 100 or i == len(todo):
                flush_buf()
                el = time.perf_counter() - t0
                rtf = el / max(0.1, total_audio_s)
                eta_m = ((el / i) * (len(todo) - i)) / 60.0
                print(
                    f"  OmniASR {progress_bar(i, len(todo), 18)} ({i}/{len(todo)}, RTF={rtf:.3f}, ETA ~{eta_m:.1f} мин)",
                    flush=True,
                )

        del recognizer
        gc.collect()

    # Фильтруем по CER и качеству
    kept_asr: list[dict] = []
    dropped_empty = 0
    dropped_cer = 0
    for r in clips:
        rec = asr_cache.get(r["_id"])
        if not rec or len(rec.get("hyp_sn", "")) < 3:
            dropped_empty += 1
            continue
        if float(rec.get("cer", 100.0)) > args.max_cer:
            dropped_cer += 1
            continue
        kept_asr.append(rec)

    print(
        f"  После фильтра CER <= {args.max_cer:.0f}%: оставлено {len(kept_asr)} "
        f"(пустых: {dropped_empty}, CER>{args.max_cer:.0f}%: {dropped_cer})",
        flush=True,
    )
    if not kept_asr:
        raise SystemExit("После фильтрации CER не осталось ни одного клипа.")

    # --- Этап 2: Перевод чистых ref_sn → чистый русский через NLLB-1.3B v4 (sn → en → ru) ---
    ru_cache = load_jsonl_map(args.ru_cache, "ref_sn")
    unique_refs = list(dict.fromkeys(rec["ref_sn"] for rec in kept_asr))
    missing_refs = [ref for ref in unique_refs if ref not in ru_cache]
    print(
        f"[2/2] Перевод эталонов NLLB v4 (sn→en→ru): готово {len(unique_refs) - len(missing_refs)} / {len(unique_refs)}, "
        f"осталось {len(missing_refs)}",
        flush=True,
    )

    if missing_refs:
        import torch

        bench_mod = _load_bench10()
        model, tok, used_path = bench_mod.load_nllb_v4(args.nllb_dir)
        if model is None:
            raise SystemExit("Не найдена локальная модель NLLB-1.3B v4 (укажите --nllb-dir).")
        print(f"  Учитель NLLB: {used_path}", flush=True)
        # Сохраняем кусками по 200 строк, чтобы этап был возобновляемым и не перегружал VRAM/WDDM
        chunk_sz = 200
        args.ru_cache.parent.mkdir(parents=True, exist_ok=True)
        for offset in range(0, len(missing_refs), chunk_sz):
            part = missing_refs[offset : offset + chunk_sz]
            en_list = batched_translate(
                model, tok, part, SNA, ENG, args.batch_size, args.beams, f"sn→en [{offset + len(part)}/{len(missing_refs)}]"
            )
            ru_list = batched_translate(
                model, tok, en_list, ENG, RUS, args.batch_size, args.beams, f"en→ru [{offset + len(part)}/{len(missing_refs)}]"
            )
            with args.ru_cache.open("a", encoding="utf-8") as fout:
                for ref, en, ru in zip(part, en_list, ru_list):
                    item = {"ref_sn": ref, "en": en, "ru": ru}
                    ru_cache[ref] = item
                    fout.write(json.dumps(item, ensure_ascii=False) + "\n")
                fout.flush()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        del model, tok
        bench_mod.cleanup_gpu()

    # Сборка итогового TSV
    out_rows: list[list[str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    avg_cer_sum = 0.0
    for rec in kept_asr:
        tr = ru_cache.get(rec["ref_sn"])
        if not tr:
            continue
        hyp = rec["hyp_sn"]
        ru = tr.get("ru", "")
        if not ru or not good_pair(hyp, ru) or not looks_like(RUS, ru):
            continue
        key = (hyp.lower(), ru.lower())
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        avg_cer_sum += float(rec["cer"])
        out_rows.append([hyp, ru, rec["ref_sn"], rec["source"], f"{rec['cer']:.2f}"])

    n_written = write_tsv(args.out, out_rows)
    avg_cer = avg_cer_sum / max(1, n_written)
    print(f"\n=== ГОТОВО: записано {n_written} пар OmniASR→Ru (средний CER={avg_cer:.2f}%) → {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
