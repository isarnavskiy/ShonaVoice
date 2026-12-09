"""Шаг 3. Синтетические пары шона–русский.

Идея: у нас много пар английский–шона (NLLB) и почти нет пар шона–русский. Переводим английскую
сторону на русский сильной моделью английский→русский, а шона оставляем как есть. Получаем пары
«настоящий шона — машинный русский». Плохие переводы отсеиваем моделью LaBSE: она переводит фразы
на разных языках в числа, и у фраз с одинаковым смыслом эти числа близки (сходство от 0 до 1).

Переводчик по умолчанию: Helsinki-NLP/opus-mt-en-ru (быстрый, Apache 2.0).
Можно взять более точный и медленный:  --mt-model facebook/nllb-200-3.3B

Скрипт можно прерывать (Ctrl+C) и запускать снова: уже переведённое не переводится повторно.

Результат: data/clean/synth.sna-rus.tsv   шона <TAB> русский
Запуск:    python scripts/03_synthetic.py --limit 200000
"""
import argparse
import re
import time

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common import CLEAN, ENG, RUS, good_pair, looks_like, read_tsv, write_tsv

REPEAT = re.compile(r"(\b\w+\b)(?:\W+\1\b){3,}", re.IGNORECASE)


def load_done(path):
    done = {}
    if path.exists():
        for cols in read_tsv(path):
            if len(cols) == 2 and cols[0].isdigit():
                done[int(cols[0])] = cols[1]
    return done


def translate_all(rows, args):
    part = CLEAN / "synth.part.tsv"
    done = load_done(part)
    todo = [i for i in range(len(rows)) if i not in done]
    print(f"Перевод английский → русский: всего {len(rows)}, уже готово {len(done)}, осталось {len(todo)}")
    if not todo:
        return done
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.mt_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.mt_model, dtype=dtype).to(device).eval()
    is_nllb = "nllb" in args.mt_model.lower()
    gen = {"num_beams": args.beams, "max_new_tokens": 256}
    if is_nllb:
        tok.src_lang = ENG
        gen["forced_bos_token_id"] = tok.convert_tokens_to_ids(RUS)
    # Сортировка по длине: в одной пачке фразы похожей длины, так быстрее.
    todo.sort(key=lambda i: len(rows[i][0]))
    started, finished = time.time(), 0
    with open(part, "a", encoding="utf-8") as out:
        for start in range(0, len(todo), args.batch_size):
            ids = todo[start:start + args.batch_size]
            texts = [rows[i][0] for i in ids]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
            with torch.inference_mode():
                result = model.generate(**enc, **gen)
            for i, ru in zip(ids, tok.batch_decode(result, skip_special_tokens=True)):
                ru = ru.replace("\t", " ").replace("\n", " ").strip()
                done[i] = ru
                out.write(f"{i}\t{ru}\n")
            out.flush()
            finished += len(ids)
            if (start // args.batch_size) % 20 == 0:
                speed = finished / max(1e-6, time.time() - started)
                left = (len(todo) - finished) / max(1e-6, speed) / 60
                print(f"  {len(done)}/{len(rows)}  {speed:.0f} фраз/с, осталось ~{left:.0f} мин", flush=True)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return done


def score_all(sn, ru, en, args):
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    labse = SentenceTransformer(args.labse, device=device)
    if device == "cuda":
        labse.half()
    print("Оценка сходства LaBSE...")
    kw = {"batch_size": 256, "convert_to_tensor": True, "normalize_embeddings": True, "show_progress_bar": True}
    e_sn = labse.encode(sn, **kw)
    e_ru = labse.encode(ru, **kw)
    e_en = labse.encode(en, **kw)
    sn_ru = (e_sn * e_ru).sum(-1).float().cpu().tolist()
    en_ru = (e_en * e_ru).sum(-1).float().cpu().tolist()
    return sn_ru, en_ru


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=200_000, help="сколько пар NLLB перевести")
    parser.add_argument("--mt-model", default="Helsinki-NLP/opus-mt-en-ru")
    parser.add_argument("--labse", default="sentence-transformers/LaBSE")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--min-sim-sn", type=float, default=0.60, help="порог сходства шона–русский")
    parser.add_argument("--min-sim-en", type=float, default=0.75, help="порог сходства английский–русский")
    args = parser.parse_args()

    rows = [c for c in read_tsv(CLEAN / "nllb.eng-sna.tsv") if len(c) >= 2][: args.limit]
    done = translate_all(rows, args)

    keep_idx = []
    dropped = 0
    for i in range(len(rows)):
        ru = done.get(i, "")
        if ru and looks_like(RUS, ru) and good_pair(rows[i][1], ru, max_chars=400) and not REPEAT.search(ru):
            keep_idx.append(i)
        else:
            dropped += 1
    print(f"Отброшено по алфавиту, длине и повторам: {dropped}")
    if not keep_idx:
        raise SystemExit("Не осталось ни одной пары. Проверьте, что переводчик выдаёт русский текст "
                         "(посмотрите data/clean/synth.part.tsv).")

    en = [rows[i][0] for i in keep_idx]
    sn = [rows[i][1] for i in keep_idx]
    ru = [done[i] for i in keep_idx]
    sn_ru, en_ru = score_all(sn, ru, en, args)

    ordered = sorted(sn_ru)
    if ordered:
        q = lambda p: ordered[min(len(ordered) - 1, int(p * len(ordered)))]
        print(f"Сходство шона–русский: 10% = {q(0.1):.2f}, медиана = {q(0.5):.2f}, 90% = {q(0.9):.2f}")

    out = []
    for s, r, a, b in zip(sn, ru, sn_ru, en_ru):
        if a >= args.min_sim_sn and b >= args.min_sim_en:
            out.append((s, r, f"{a:.3f}"))
    n = write_tsv(CLEAN / "synth.sna-rus.tsv", ((s, r) for s, r, _ in out))
    write_tsv(CLEAN / "synth.scored.tsv", out)
    print(f"Осталось синтетических пар: {n} из {len(rows)} → data/clean/synth.sna-rus.tsv")
    print("Примеры:")
    for s, r, a in out[:: max(1, len(out) // 5)][:5]:
        print(f"  [{a}] {s}\n         {r}")


if __name__ == "__main__":
    main()
