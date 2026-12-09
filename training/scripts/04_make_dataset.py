"""Шаг 4. Сборка обучающей смеси.

Одна и та же модель в приложении переводит во все стороны: шона→русский, русский→шона, а также через
английский. Если учить её только шона→русский, она может «разучиться» остальному. Поэтому в смесь
кроме основного направления входят обратное (русский→шона) и немного шона↔английский.

Состав по умолчанию:
  шона → русский   Библия (все пары) + синтетика (все пары)
  русский → шона   половина от объёма шона→русский (те же пары, перевёрнутые)
  шона → английский и английский → шона   по 20 000 пар из NLLB
Для контроля во время обучения: 300 предложений FLORES+ dev шона→русский.

Результат: data/train/train.jsonl и data/train/dev.jsonl
Запуск:    python scripts/04_make_dataset.py
"""
import argparse
import random

from common import CLEAN, ENG, RUS, SNA, TRAIN, flores, read_tsv, write_jsonl


def pairs(path):
    if not path.exists():
        print(f"  ВНИМАНИЕ: нет {path}, пропускаю")
        return []
    return [(c[0], c[1]) for c in read_tsv(path) if len(c) >= 2 and c[0] and c[1]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reverse-share", type=float, default=0.5, help="доля русский→шона от шона→русский")
    parser.add_argument("--english-pairs", type=int, default=20_000, help="пар шона↔английский в каждую сторону")
    parser.add_argument("--bible-max", type=int, default=0, help="ограничить число библейских пар (0 = все)")
    parser.add_argument("--dev-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rnd = random.Random(args.seed)

    bible = pairs(CLEAN / "bible.sna-rus.tsv")
    if args.bible_max:
        rnd.shuffle(bible)
        bible = bible[: args.bible_max]
    synth = pairs(CLEAN / "synth.sna-rus.tsv")
    en_sn = pairs(CLEAN / "nllb.eng-sna.tsv")

    sn_ru = [{"src_lang": SNA, "tgt_lang": RUS, "src": s, "tgt": r, "from": "bible"} for s, r in bible]
    sn_ru += [{"src_lang": SNA, "tgt_lang": RUS, "src": s, "tgt": r, "from": "synth"} for s, r in synth]
    rev = rnd.sample(sn_ru, int(len(sn_ru) * args.reverse_share)) if sn_ru else []
    ru_sn = [{"src_lang": RUS, "tgt_lang": SNA, "src": x["tgt"], "tgt": x["src"], "from": x["from"]} for x in rev]

    # Для шона↔английский берём пары с конца списка, чтобы они не совпадали с переведёнными на шаге 3.
    tail = en_sn[-2 * args.english_pairs:] if len(en_sn) >= 2 * args.english_pairs else en_sn
    rnd.shuffle(tail)
    half = len(tail) // 2
    sn_en = [{"src_lang": SNA, "tgt_lang": ENG, "src": s, "tgt": e, "from": "nllb"} for e, s in tail[:half]]
    en_sn_rows = [{"src_lang": ENG, "tgt_lang": SNA, "src": e, "tgt": s, "from": "nllb"} for e, s in tail[half:]]

    train = sn_ru + ru_sn + sn_en + en_sn_rows
    rnd.shuffle(train)
    n = write_jsonl(TRAIN / "train.jsonl", train)

    dev_sn, dev_ru = flores(SNA, "dev"), flores(RUS, "dev")
    dev = [{"src_lang": SNA, "tgt_lang": RUS, "src": s, "tgt": r, "from": "flores-dev"}
           for s, r in zip(dev_sn, dev_ru)][: args.dev_size]
    write_jsonl(TRAIN / "dev.jsonl", dev)

    print(f"шона→русский:   {len(sn_ru):>7} (Библия {len(bible)}, синтетика {len(synth)})")
    print(f"русский→шона:   {len(ru_sn):>7}")
    print(f"шона→английский:{len(sn_en):>7}")
    print(f"английский→шона:{len(en_sn_rows):>7}")
    print(f"Всего: {n} пар → data/train/train.jsonl; контроль: {len(dev)} → data/train/dev.jsonl")


if __name__ == "__main__":
    main()
