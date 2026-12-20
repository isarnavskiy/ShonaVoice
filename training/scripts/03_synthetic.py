"""Шаг 3 (v4). Перевод en → ru учителем (NLLB-1.3B) и единое сито качества LaBSE.

Что делает в полном режиме v4:
  1) За одну загрузку локальной NLLB-200 1.3B переводит английскую сторону на русский (с возобновляемыми .part):
       * 100% gold.eng-sna.tsv          → gold.part.tsv
       * до --mt560-limit (150 000)     из mt560_general.eng-sna.tsv → mt560.part.tsv
       * до --ft-limit    (40 000)      из finetranslations.eng-sna.tsv → ft.part.tsv
       * до --nllb-limit  (40 000)      из nllb.eng-sna.tsv → nllb.part.tsv
       * до --cc-limit    (20 000)      из ccaligned.eng-sna.tsv → cc.part.tsv
  2) За одну загрузку локальной LaBSE оценивает ВСЕ слои с дифференцированными порогами:
       * phrasebook.sna-rus.tsv  → без отсева (tier=phrasebook, sim=1.000)
       * direct_human.sna-rus.tsv → sim_sn_ru >= 0.58 (tier=direct_human: Belebele Q&A, UDHR+)
       * custom.sna-rus.tsv      → sim_sn_ru >= 0.62 (tier=custom: YouTube и др.)
       * gold.eng-sna.tsv        → sim_sn_ru >= 0.62, sim_en_ru >= 0.78 (tier=textbook / gold)
       * mt560_general           → sim_sn_ru >= 0.66, sim_en_ru >= 0.80 (tier=mt560)
       * finetranslations/nllb/ccaligned → строгий sim_sn_ru >= 0.72, sim_en_ru >= 0.82 (tier=web)
       * bible.sna-rus.tsv       → sim_sn_ru >= 0.65 (tier=bible + bible.filtered.tsv)
  3) Сохраняет единый мастер-пул:
       data/clean/master_pool.scored.tsv   (sn, ru, en, source, tier, sim_sn_ru, sim_en_ru)
     и обратно совместимые synth.sna-rus.tsv / gold.synth.sna-rus.tsv / bible.filtered.tsv.

В режиме --smoke-test (или --skip-gold + --limit <= 5000): быстро переводит только NLLB до --limit.

Запуск:
  python scripts/03_synthetic.py
  python scripts/03_synthetic.py --limit 2000 --out data/clean/synth.smoke.tsv --part data/clean/synth.smoke.part.tsv --skip-gold
"""
import argparse
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common import (CLEAN, ENG, RUS, good_pair, looks_like, progress_bar,
                    read_tsv, resolve_model, silence_hf_warnings, write_tsv)

REPEAT = re.compile(r"(\b\w+\b)(?:\W+\1\b){3,}", re.IGNORECASE)


def load_done(path: Path) -> dict[int, str]:
    done = {}
    if path.exists():
        for cols in read_tsv(path):
            if len(cols) == 2 and cols[0].isdigit():
                done[int(cols[0])] = cols[1]
    return done


def load_en_sn(path: Path, limit: int = 0, seed: int = 1, default_source: str = ""):
    if not path.exists():
        return []
    rows = []
    for c in read_tsv(path):
        if len(c) >= 2 and c[0] and c[1]:
            src = c[2] if len(c) >= 3 and c[2] else default_source
            rows.append((c[0], c[1], src))
    if limit > 0 and len(rows) > limit:
        rnd = random.Random(seed)
        rnd.shuffle(rows)
        rows = rows[:limit]
    return rows


def load_sn_ru(path: Path, default_source: str = ""):
    if not path.exists():
        return []
    rows = []
    for c in read_tsv(path):
        if len(c) >= 2 and c[0] and c[1]:
            src = c[2] if len(c) >= 3 and c[2] else default_source
            rows.append((c[0], c[1], src))
    return rows


def translate_rows_with_model(model, tok, device, gen, rows, part: Path, batch_size: int, label: str):
    part.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(part)
    todo = [i for i in range(len(rows)) if i not in done]
    print(f"Перевод [{label}] английский → русский: всего {len(rows)}, уже готово {len(done)}, осталось {len(todo)}", flush=True)
    if not todo:
        return done
    todo.sort(key=lambda i: len(rows[i][0]))
    started, finished = time.time(), 0
    with open(part, "a", encoding="utf-8") as out:
        for start in range(0, len(todo), batch_size):
            ids = todo[start : start + batch_size]
            texts = [rows[i][0] for i in ids]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=160).to(device)
            with torch.inference_mode():
                result = model.generate(**enc, **gen)
            for i, ru in zip(ids, tok.batch_decode(result, skip_special_tokens=True)):
                ru = ru.replace("\t", " ").replace("\n", " ").strip()
                done[i] = ru
                out.write(f"{i}\t{ru}\n")
            out.flush()
            finished += len(ids)
            if (start // batch_size) % 25 == 0 or finished == len(todo):
                speed = finished / max(1e-6, time.time() - started)
                left = (len(todo) - finished) / max(1e-6, speed) / 60
                bar = progress_bar(len(done), len(rows))
                print(f"  [{label}] {bar}  {len(done)}/{len(rows)}  {speed:.0f} фраз/с, осталось ~{left:.1f} мин", flush=True)
    return done


def score_translated_block(labse, kw, rows, done, min_sim_sn: float, min_sim_en: float, label: str, tier_fn):
    keep_idx = []
    dropped = 0
    for i in range(len(rows)):
        ru = done.get(i, "")
        if ru and looks_like(RUS, ru) and good_pair(rows[i][1], ru, max_chars=400) and not REPEAT.search(ru):
            keep_idx.append(i)
        else:
            dropped += 1
    print(f"[{label}] Первичный фильтр: прошло {len(keep_idx)}/{len(rows)} (отброшено {dropped})", flush=True)
    if not keep_idx:
        return []

    en = [rows[i][0] for i in keep_idx]
    sn = [rows[i][1] for i in keep_idx]
    src = [rows[i][2] for i in keep_idx]
    ru = [done[i] for i in keep_idx]

    print(f"[{label}] Оценка LaBSE ({len(sn)} пар, пороги sn>={min_sim_sn}, en>={min_sim_en})...", flush=True)
    e_sn = labse.encode(sn, **kw)
    e_ru = labse.encode(ru, **kw)
    e_en = labse.encode(en, **kw)
    sn_ru = (e_sn * e_ru).sum(-1).float().cpu().tolist()
    en_ru = (e_en * e_ru).sum(-1).float().cpu().tolist()

    ordered = sorted(sn_ru)
    q = lambda p: ordered[min(len(ordered) - 1, int(p * len(ordered)))]
    print(f"[{label}] sim(sn,ru): 10%={q(0.1):.2f}, медиана={q(0.5):.2f}, 90%={q(0.9):.2f}", flush=True)

    kept = []
    for e, s, r, sc, a, b in zip(en, sn, ru, src, sn_ru, en_ru):
        if a >= min_sim_sn and b >= min_sim_en:
            kept.append((s, r, e, sc, tier_fn(sc), f"{a:.3f}", f"{b:.3f}"))
    print(f"[{label}] Осталось после LaBSE: {len(kept)} из {len(rows)}", flush=True)
    return kept


def score_direct_block(labse, kw, rows, min_sim_sn: float, label: str, tier_name: str):
    if not rows:
        return []
    sn = [r[0] for r in rows]
    ru = [r[1] for r in rows]
    src = [r[2] for r in rows]
    print(f"[{label}] Оценка LaBSE прямых пар sn–ru ({len(sn)} пар, порог >={min_sim_sn})...", flush=True)
    e_sn = labse.encode(sn, **kw)
    e_ru = labse.encode(ru, **kw)
    sims = (e_sn * e_ru).sum(-1).float().cpu().tolist()
    kept = []
    for s, r, sc, a in zip(sn, ru, src, sims):
        if a >= min_sim_sn:
            kept.append((s, r, "", sc, tier_name, f"{a:.3f}", "0.000"))
    print(f"[{label}] Осталось после LaBSE: {len(kept)} из {len(rows)}", flush=True)
    return kept


def run_smoke_mode(args):
    """Быстрый изолированный режим для --smoke-test."""
    nllb_rows = load_en_sn(CLEAN / "nllb.eng-sna.tsv", limit=args.limit, seed=args.seed, default_source="nllb")
    out_path = Path(args.out)
    part_path = Path(args.part)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    mt_path = resolve_model(args.mt_model)
    tok = AutoTokenizer.from_pretrained(mt_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(mt_path, dtype=dtype).to(device).eval()
    silence_hf_warnings(model)
    gen = {"num_beams": args.beams, "max_new_tokens": 160}
    if "nllb" in args.mt_model.lower():
        tok.src_lang = ENG
        gen["forced_bos_token_id"] = tok.convert_tokens_to_ids(RUS)
    done = translate_rows_with_model(model, tok, device, gen, nllb_rows, part_path, args.batch_size, "SMOKE")
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    from sentence_transformers import SentenceTransformer

    labse = SentenceTransformer(resolve_model(args.labse), device=device)
    if device == "cuda":
        labse.half()
    kw = {"batch_size": 256, "convert_to_tensor": True, "normalize_embeddings": True, "show_progress_bar": True}
    kept = score_translated_block(labse, kw, nllb_rows, done, args.min_sim_sn, args.min_sim_en, "SMOKE", lambda _: "web")
    write_tsv(out_path, ((r[0], r[1]) for r in kept))
    write_tsv(out_path.with_suffix(".scored.tsv"), ((r[0], r[1], r[5], r[6]) for r in kept))
    write_tsv(out_path.with_suffix(".eng-rus.tsv"), ((r[2], r[1], r[6]) for r in kept))
    print(f"[SMOKE] Готово: {len(kept)} пар → {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0,
                        help="устаревший/smoke лимит (если >0 и <=5000 или задан --skip-gold — быстрый режим)")
    parser.add_argument("--mt560-limit", type=int, default=150_000, help="сколько пар mt560_general перевести")
    parser.add_argument("--ft-limit", type=int, default=40_000, help="сколько пар finetranslations перевести")
    parser.add_argument("--nllb-limit", type=int, default=40_000, help="сколько пар NLLB перевести")
    parser.add_argument("--cc-limit", type=int, default=20_000, help="сколько пар CCAligned перевести")
    parser.add_argument("--mt-model", default="facebook/nllb-200-distilled-1.3B")
    parser.add_argument("--labse", default="sentence-transformers/LaBSE")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--beams", type=int, default=2)
    parser.add_argument("--min-sim-sn", type=float, default=0.62, help="базовый порог сходства шона–русский")
    parser.add_argument("--min-sim-en", type=float, default=0.78, help="базовый порог сходства английский–русский")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default=str(CLEAN / "synth.sna-rus.tsv"))
    parser.add_argument("--part", default=str(CLEAN / "synth.part.tsv"))
    parser.add_argument("--master-out", default=str(CLEAN / "master_pool.scored.tsv"))
    parser.add_argument("--skip-gold", action="store_true", help="быстрый smoke-режим без золотых корпусов")
    args = parser.parse_args()

    if args.skip_gold or (0 < args.limit <= 5000):
        if args.limit <= 0:
            args.limit = 2000
        run_smoke_mode(args)
        return

    # 1. Загружаем все слои en-sn для перевода
    blocks = [
        ("GOLD", load_en_sn(CLEAN / "gold.eng-sna.tsv", 0, args.seed, "gold"), CLEAN / "gold.part.tsv",
         max(args.min_sim_sn, 0.62), max(args.min_sim_en, 0.78),
         lambda s: "textbook" if s.startswith(("web_", "pdf_")) else "gold"),
        ("MT560", load_en_sn(CLEAN / "mt560_general.eng-sna.tsv", args.mt560_limit, args.seed, "mt560_general"),
         CLEAN / "mt560.part.tsv", 0.66, 0.80, lambda _: "mt560"),
        ("FINETRANS", load_en_sn(CLEAN / "finetranslations.eng-sna.tsv", args.ft_limit, args.seed, "finetranslations"),
         CLEAN / "ft.part.tsv", 0.72, 0.82, lambda _: "web"),
        ("NLLB", load_en_sn(CLEAN / "nllb.eng-sna.tsv", args.nllb_limit, args.seed, "nllb"),
         CLEAN / "nllb.part.tsv", 0.72, 0.82, lambda _: "web"),
        ("CCALIGNED", load_en_sn(CLEAN / "ccaligned.eng-sna.tsv", args.cc_limit, args.seed, "ccaligned"),
         CLEAN / "cc.part.tsv", 0.72, 0.82, lambda _: "web"),
    ]

    need_mt = any(len(load_done(part)) < len(rows) for _, rows, part, _, _, _ in blocks if rows)
    done_map = {}
    if need_mt:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        mt_path = resolve_model(args.mt_model)
        print(f"Модель перевода: {mt_path} (device={device})", flush=True)
        tok = AutoTokenizer.from_pretrained(mt_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(mt_path, dtype=dtype).to(device).eval()
        silence_hf_warnings(model)
        gen = {"num_beams": args.beams, "max_new_tokens": 160}
        if "nllb" in args.mt_model.lower():
            tok.src_lang = ENG
            gen["forced_bos_token_id"] = tok.convert_tokens_to_ids(RUS)
        for label, rows, part, _, _, _ in blocks:
            if rows:
                done_map[label] = translate_rows_with_model(model, tok, device, gen, rows, part, args.batch_size, label)
            else:
                done_map[label] = {}
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    else:
        for label, rows, part, _, _, _ in blocks:
            done_map[label] = load_done(part) if rows else {}

    # 2. Загружаем LaBSE один раз и фильтруем ВСЕ слои
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    labse_path = resolve_model(args.labse)
    print(f"\nМодель LaBSE: {labse_path} (device={device})", flush=True)
    labse = SentenceTransformer(labse_path, device=device)
    if device == "cuda":
        labse.half()
    kw = {"batch_size": 256, "convert_to_tensor": True, "normalize_embeddings": True, "show_progress_bar": True}

    master_rows = []

    # Ручной разговорник — без отсева
    pb_rows = load_sn_ru(CLEAN / "phrasebook.sna-rus.tsv", "phrasebook")
    for s, r, sc in pb_rows:
        master_rows.append((s, r, "", sc, "phrasebook", "1.000", "1.000"))
    print(f"[PHRASEBOOK] Сохранено без отсева: {len(pb_rows)}", flush=True)

    # Прямые человеческие пары (Belebele Q&A + UDHR+)
    dh_rows = load_sn_ru(CLEAN / "direct_human.sna-rus.tsv", "direct_human")
    master_rows.extend(score_direct_block(labse, kw, dh_rows, 0.58, "DIRECT_HUMAN", "direct_human"))

    # Автособранные custom (YouTube / NL) — обязательно через LaBSE
    cu_rows = load_sn_ru(CLEAN / "custom.sna-rus.tsv", "custom")
    master_rows.extend(score_direct_block(labse, kw, cu_rows, 0.62, "CUSTOM", "custom"))

    # Переведённые слои (GOLD, MT560, FINETRANS, NLLB, CCALIGNED)
    by_label = {}
    for label, rows, _, min_sn, min_en, tier_fn in blocks:
        if not rows:
            by_label[label] = []
            continue
        kept = score_translated_block(labse, kw, rows, done_map[label], min_sn, min_en, label, tier_fn)
        by_label[label] = kept
        master_rows.extend(kept)

    # Библия eBible
    bible_rows = load_sn_ru(CLEAN / "bible.sna-rus.tsv", "ebible")
    bible_kept = score_direct_block(labse, kw, bible_rows, 0.65, "BIBLE", "bible")
    master_rows.extend(bible_kept)
    if bible_kept:
        write_tsv(CLEAN / "bible.filtered.tsv", ((r[0], r[1]) for r in bible_kept))

    # 3. Сохраняем единый мастер-пул + обратно совместимые файлы
    master_path = Path(args.master_out)
    write_tsv(master_path, master_rows)

    gold_kept = by_label.get("GOLD", [])
    if gold_kept:
        write_tsv(CLEAN / "gold.synth.sna-rus.tsv", ((r[0], r[1]) for r in gold_kept))
        write_tsv(CLEAN / "gold.synth.sna-rus.eng-rus.tsv", ((r[2], r[1], r[6]) for r in gold_kept))

    synth_compat = by_label.get("MT560", []) + by_label.get("FINETRANS", []) + by_label.get("NLLB", []) + by_label.get("CCALIGNED", [])
    out_path = Path(args.out)
    write_tsv(out_path, ((r[0], r[1]) for r in synth_compat))
    write_tsv(out_path.with_suffix(".scored.tsv"), ((r[0], r[1], r[5], r[6]) for r in synth_compat))
    write_tsv(out_path.with_suffix(".eng-rus.tsv"), ((r[2], r[1], r[6]) for r in synth_compat))

    tier_counts = Counter(r[4] for r in master_rows)
    src_counts = Counter(r[3] for r in master_rows)
    print(f"\n=== ГОТОВ ЕДИНЫЙ МАСТЕР-ПУЛ: {len(master_rows)} пар → {master_path} ===", flush=True)
    print("  По слоям (tier):  ", dict(sorted(tier_counts.items())))
    print("  По источникам:    ", dict(sorted(src_counts.items())))


if __name__ == "__main__":
    main()
