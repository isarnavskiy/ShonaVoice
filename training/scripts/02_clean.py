"""Шаг 2. Очистка скачанных данных.

Что делает:
  * приводит текст к одному виду (Юникод NFC, пробелы, кавычки);
  * выбрасывает пустые строки, слишком длинные и слишком короткие, пары с сильно разной длиной,
    строки со ссылками, «русский» не кириллицей и «шона» не латиницей;
  * выбрасывает пары, где «шона» на самом деле английский (много общих слов с английской стороной);
  * удаляет повторы и всё, что совпадает с тестовым набором FLORES+ (иначе оценка будет нечестной).

Результат:
  data/clean/bible.sna-rus.tsv   шона <TAB> русский
  data/clean/nllb.eng-sna.tsv    английский <TAB> шона

Запуск:  python scripts/02_clean.py
"""
import argparse

from common import CLEAN, ENG, RAW, RUS, SNA, good_pair, looks_like, normalize, read_tsv, write_tsv


def flores_sentences():
    seen = set()
    folder = RAW / "flores"
    if folder.exists():
        for path in folder.glob("*.txt"):
            seen.update(normalize(x).lower() for x in path.read_text(encoding="utf-8").splitlines())
    else:
        print("  ВНИМАНИЕ: нет data/raw/flores — проверка на пересечение с тестом пропущена")
    return seen


def words(text):
    return {w for w in text.lower().replace(",", " ").replace(".", " ").split() if len(w) > 2}


def clean_bible(test):
    folder = RAW / "ebible"
    sna = (folder / "sna-sna.txt").read_text(encoding="utf-8").split("\n")
    rus = (folder / "rus-russyn.txt").read_text(encoding="utf-8").split("\n")
    n = min(len(sna), len(rus))
    stats = {"всего стихов": n, "пустые или объединённые": 0, "фильтр": 0, "в тесте": 0, "повтор": 0}
    seen = set()
    rows = []
    for i in range(n):
        s, r = sna[i].strip(), rus[i].strip()
        nxt_s = sna[i + 1].strip() if i + 1 < n else ""
        nxt_r = rus[i + 1].strip() if i + 1 < n else ""
        # Если стих объединён с соседними (<range>) хотя бы в одном переводе, пары не совпадут по смыслу.
        if not s or not r or "<range>" in (s, r, nxt_s, nxt_r):
            stats["пустые или объединённые"] += 1
            continue
        s, r = normalize(s), normalize(r)
        if not good_pair(s, r, max_chars=600, max_ratio=2.5) or not looks_like(SNA, s) or not looks_like(RUS, r):
            stats["фильтр"] += 1
            continue
        if s.lower() in test or r.lower() in test:
            stats["в тесте"] += 1
            continue
        if s in seen:
            stats["повтор"] += 1
            continue
        seen.add(s)
        rows.append((s, r))
    count = write_tsv(CLEAN / "bible.sna-rus.tsv", rows)
    print("  Библия:", stats, "→ осталось", count)


def clean_nllb(test, min_laser):
    stats = {"строк": 0, "оценка LASER": 0, "фильтр": 0, "шона похож на английский": 0, "в тесте": 0, "повтор": 0}
    seen_en, seen_sn = set(), set()
    rows = []
    for cols in read_tsv(RAW / "nllb.eng-sna.tsv.gz"):
        stats["строк"] += 1
        if len(cols) < 3:
            stats["фильтр"] += 1
            continue
        try:
            score = float(cols[2])
        except ValueError:
            score = 0.0
        if score < min_laser:
            stats["оценка LASER"] += 1
            continue
        en, sn = normalize(cols[0]), normalize(cols[1])
        if not good_pair(en, sn, max_chars=300) or not looks_like(ENG, en) or not looks_like(SNA, sn):
            stats["фильтр"] += 1
            continue
        we, ws = words(en), words(sn)
        if ws and len(we & ws) / len(ws) > 0.5:
            stats["шона похож на английский"] += 1
            continue
        if en.lower() in test or sn.lower() in test:
            stats["в тесте"] += 1
            continue
        if en.lower() in seen_en or sn.lower() in seen_sn:
            stats["повтор"] += 1
            continue
        seen_en.add(en.lower())
        seen_sn.add(sn.lower())
        rows.append((en, sn))
    count = write_tsv(CLEAN / "nllb.eng-sna.tsv", rows)
    print("  NLLB:", stats, "→ осталось", count)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-laser", type=float, default=1.06,
                        help="минимальная оценка качества пары в NLLB (чем выше, тем строже)")
    args = parser.parse_args()
    test = flores_sentences()
    print("Очистка:")
    clean_bible(test)
    clean_nllb(test, args.min_laser)
    print("Готово. Чистые данные в папке data/clean")


if __name__ == "__main__":
    main()
