"""Шаг 4б (v6). Бесплатная сборка последовательных контекстных пар (prev -> cur) из локальных корпусов.

Извлекает НАСТОЯЩИЕ соседние предложения (prev_sn, prev_ru, cur_sn, cur_ru, origin) с диска
без внешних API и без утечки тестовых наборов (FLORES+, NTREX-128, FLEURS):
  Источник A (упорядоченные корпуса на диске, сопоставленные с master_pool.scored.tsv):
    * custom.sna-rus.tsv            (YouTube-субтитры и живые диалоги)
    * gold.eng-sna.tsv              (LAFAND новости, Конституция, учебники)
    * mt560_general.eng-sna.tsv     (светская проза по порядку документов)
    * finetranslations.eng-sna.tsv  (веб-статьи, строгий sim_sn >= 0.72)
    * bible.sna-rus.tsv             (стихи подряд, жёсткий потолок <= --bible-max)
  Источник B (многофразные строки внутри master_pool.scored.tsv):
    * строки, где и шона, и русский чисто делятся на одинаковое число предложений (2..5)
      с близким соотношением длин — гарантированно смежные предложения одного текста.

Выход: data/clean/context_pairs.tsv (prev_sn \\t prev_ru \\t cur_sn \\t cur_ru \\t origin)

Запуск:
  python scripts/04b_build_context_pairs.py
"""
import argparse
import re
from collections import Counter
from pathlib import Path

from common import CLEAN, RAW, normalize, read_tsv, write_tsv

PUNCT_STRIP_RE = re.compile(r"[^\w\s]", re.UNICODE)
SPACES_RE = re.compile(r"\s+")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+(?=[A-ZА-ЯЁ\"«(])")


def norm_key(text: str) -> str:
    s = PUNCT_STRIP_RE.sub(" ", normalize(text).lower())
    return SPACES_RE.sub(" ", s).strip()


def split_sentences(text: str) -> list[str]:
    """Аккуратно режет строку на предложения по финальной пунктуации."""
    clean = normalize(text)
    if not clean:
        return []
    parts = [p.strip() for p in SENT_SPLIT_RE.split(clean) if p.strip()]
    return parts


def load_test_keys() -> set[str]:
    """Собирает все строки тестовых наборов (FLORES+, NTREX-128, FLEURS) для защиты от утечки."""
    keys: set[str] = set()
    for name in ("flores", "ntrex", "fleurs"):
        folder = RAW / name
        if not folder.is_dir():
            continue
        for path in folder.glob("*.txt"):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    keys.add(normalize(line).lower())
                    nk = norm_key(line)
                    if nk:
                        keys.add(nk)
    return keys


def is_leaked(test_keys: set[str], *texts: str) -> bool:
    for t in texts:
        low = normalize(t).lower()
        if low in test_keys or norm_key(t) in test_keys:
            return True
    return False


def valid_pair(prev_sn: str, prev_ru: str, cur_sn: str, cur_ru: str, test_keys: set[str]) -> bool:
    for s in (prev_sn, prev_ru, cur_sn, cur_ru):
        if len(s) < 8 or len(s) > 320:
            return False
    if prev_sn.lower() == cur_sn.lower() or prev_ru.lower() == cur_ru.lower():
        return False
    if "|||" in prev_sn or "|||" in prev_ru or "|||" in cur_sn or "|||" in cur_ru:
        return False
    if is_leaked(test_keys, prev_sn, prev_ru, cur_sn, cur_ru):
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, default=CLEAN / "master_pool.scored.tsv")
    parser.add_argument("--out", type=Path, default=CLEAN / "context_pairs.tsv")
    parser.add_argument("--bible-max", type=int, default=2000)
    args = parser.parse_args()

    if not args.master.is_file():
        raise SystemExit(f"Не найден {args.master}")

    test_keys = load_test_keys()
    print(f"Ключей анти-утечки (FLORES/NTREX/FLEURS): {len(test_keys)}", flush=True)

    # 1. Загружаем master_pool.scored.tsv в индекс по norm_key(sn)
    master_rows: list[tuple[str, str, str, str, float]] = []
    sn_index: dict[str, tuple[str, str, str, str, float]] = {}
    for c in read_tsv(args.master):
        if len(c) < 7 or not c[0] or not c[1]:
            continue
        sn, ru, src, tier = normalize(c[0]), normalize(c[1]), c[3], c[4]
        try:
            sim_sn = float(c[5])
        except ValueError:
            continue
        rec = (sn, ru, src, tier, sim_sn)
        master_rows.append(rec)
        key = norm_key(sn)
        if not key:
            continue
        prev = sn_index.get(key)
        if prev is None or sim_sn > prev[4]:
            sn_index[key] = rec

    print(f"Индекс master_pool: {len(sn_index)} уникальных фраз шона", flush=True)

    out_rows: list[tuple[str, str, str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    counts: Counter[str] = Counter()
    bible_added = 0

    def try_add(prev_sn: str, prev_ru: str, cur_sn: str, cur_ru: str, origin: str, is_bible: bool = False):
        nonlocal bible_added
        if is_bible and bible_added >= args.bible_max:
            return
        if not valid_pair(prev_sn, prev_ru, cur_sn, cur_ru, test_keys):
            return
        dedup = (prev_sn.lower(), cur_sn.lower())
        if dedup in seen:
            return
        seen.add(dedup)
        out_rows.append((prev_sn, prev_ru, cur_sn, cur_ru, origin))
        counts[origin] += 1
        if is_bible:
            bible_added += 1

    # 2. Источник A: упорядоченные чистые файлы на диске
    ordered_specs = [
        (CLEAN / "custom.sna-rus.tsv", 0, 2, "custom-seq", 0.62, False),
        (CLEAN / "gold.eng-sna.tsv", 1, 2, "gold-seq", 0.62, False),
        (CLEAN / "mt560_general.eng-sna.tsv", 1, None, "mt560-seq", 0.66, False),
        (CLEAN / "finetranslations.eng-sna.tsv", 1, None, "ft-seq", 0.72, False),
        (CLEAN / "bible.sna-rus.tsv", 0, None, "bible-seq", 0.65, True),
    ]
    for path, sn_col, src_col, origin, min_sim, is_bible in ordered_specs:
        if not path.is_file():
            continue
        prev_rec = None
        prev_src = None
        for cols in read_tsv(path):
            if len(cols) <= sn_col:
                prev_rec = None
                prev_src = None
                continue
            key = norm_key(cols[sn_col])
            rec = sn_index.get(key) if key else None
            cur_src = cols[src_col] if (src_col is not None and len(cols) > src_col) else ""
            if rec is not None and rec[4] >= min_sim:
                if prev_rec is not None and (src_col is None or cur_src == prev_src):
                    try_add(prev_rec[0], prev_rec[1], rec[0], rec[1], origin, is_bible=is_bible)
                prev_rec = rec
                prev_src = cur_src
            else:
                # Разрыв последовательности: не связываем несоседние строки
                prev_rec = None
                prev_src = None

    # 3. Источник B: многофразные строки внутри master_pool.scored.tsv
    tier_min = {"phrasebook": 0.0, "custom": 0.62, "direct_human": 0.58, "textbook": 0.62, "gold": 0.62, "mt560": 0.66, "web": 0.72, "bible": 0.65}
    for sn, ru, _src, tier, sim_sn in master_rows:
        if sim_sn < tier_min.get(tier, 0.66):
            continue
        s_parts = split_sentences(sn)
        r_parts = split_sentences(ru)
        if len(s_parts) != len(r_parts) or not (2 <= len(s_parts) <= 5):
            continue
        ok = True
        for sp, rp in zip(s_parts, r_parts):
            if not (12 <= len(sp) <= 260 and 12 <= len(rp) <= 280):
                ok = False
                break
            ratio = max(len(sp), len(rp)) / max(1, min(len(sp), len(rp)))
            if ratio > 2.8:
                ok = False
                break
        if not ok:
            continue
        is_b = tier == "bible"
        for j in range(1, len(s_parts)):
            try_add(s_parts[j - 1], r_parts[j - 1], s_parts[j], r_parts[j], f"{tier}-split", is_bible=is_b)

    n = write_tsv(args.out, out_rows)
    print(f"\nСобрано контекстных пар: {n} → {args.out}", flush=True)
    for k, v in counts.most_common():
        print(f"  {k:<22} {v:>7}", flush=True)


if __name__ == "__main__":
    main()
