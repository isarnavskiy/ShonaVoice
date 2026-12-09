"""Шаг 1. Скачивание данных.

Что скачивается (все источники проверены 9 декабря 2026):
  1) Библия eBible.org, выровненная по стихам (репозиторий BibleNLP/ebible на GitHub):
       шона  — Biblica «Bhaibheri Dzvene Rakasununguka MuChiShona Chanhasi» 2017 (sna-sna.txt)
       русский — Синодальный перевод (rus-russyn.txt, общественное достояние)
     Даёт около 30 тысяч прямых пар шона–русский.
  2) Корпус NLLB (allenai/nllb), пара английский–шона, найденная в интернете. Строки отсортированы по
     качеству (LASER), поэтому берём первые N строк — самые надёжные. Файл целиком 1,6 ГБ, скачиваем
     только начало.
  3) FLORES+ (openlanguagedata/flores_plus) — тестовый набор: одни и те же 2009 предложений на шона,
     русском и английском. Нужен вход в Hugging Face и согласие с условиями (см. инструкцию, шаг 6).

Запуск:  python scripts/01_download.py            (по умолчанию 400 000 строк NLLB)
         python scripts/01_download.py --nllb-lines 800000
"""
import argparse
import gzip
import time
import urllib.request
from pathlib import Path

from common import ENG, RAW, RUS, SNA

EBIBLE = "https://raw.githubusercontent.com/BibleNLP/ebible/main"
EBIBLE_FILES = {
    "vref.txt": f"{EBIBLE}/metadata/vref.txt",
    "sna-sna.txt": f"{EBIBLE}/corpus/sna-sna.txt",
    "rus-russyn.txt": f"{EBIBLE}/corpus/rus-russyn.txt",
}
NLLB_URL = "https://storage.googleapis.com/allennlp-data-bucket/nllb/eng_Latn-sna_Latn.gz"


def fetch(url: str, target: Path, tries=5):
    if target.exists() and target.stat().st_size > 0:
        print(f"  уже есть: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, tries + 1):
        try:
            print(f"  качаю {url}")
            tmp = target.with_suffix(target.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(target)
            return
        except Exception as e:
            print(f"  ошибка ({e}), попытка {attempt}/{tries}")
            time.sleep(5 * attempt)
    raise SystemExit(f"Не удалось скачать {url}")


def download_bible():
    print("1/3 Библия (eBible.org)")
    for name, url in EBIBLE_FILES.items():
        fetch(url, RAW / "ebible" / name)


def download_nllb(lines: int):
    print(f"2/3 NLLB английский–шона: первые {lines} строк (лучшие по качеству)")
    target = RAW / "nllb.eng-sna.tsv.gz"
    if target.exists():
        print(f"  уже есть: {target} (удалите файл, чтобы скачать заново)")
        return
    tmp = target.with_suffix(".part")
    for attempt in range(1, 6):
        try:
            written = 0
            with urllib.request.urlopen(NLLB_URL, timeout=60) as response, \
                    gzip.GzipFile(fileobj=response) as source, \
                    gzip.open(tmp, "wt", encoding="utf-8") as out:
                for raw in source:
                    cols = raw.decode("utf-8", errors="replace").rstrip("\n").split("\t")
                    if len(cols) < 3:
                        continue
                    # столбцы: английский, шона, оценка LASER, ...
                    out.write(f"{cols[0]}\t{cols[1]}\t{cols[2]}\n")
                    written += 1
                    if written % 50000 == 0:
                        print(f"  {written} строк")
                    if written >= lines:
                        break
            tmp.rename(target)
            print(f"  сохранено {written} строк в {target}")
            return
        except Exception as e:
            print(f"  ошибка ({e}), попытка {attempt}/5")
            time.sleep(5 * attempt)
    raise SystemExit("Не удалось скачать NLLB")


def download_flores():
    print("3/3 FLORES+ (dev и devtest) для шона, русского и английского")
    from datasets import load_dataset

    folder = RAW / "flores"
    folder.mkdir(parents=True, exist_ok=True)
    for lang in (SNA, RUS, ENG):
        for split in ("dev", "devtest"):
            target = folder / f"{split}.{lang}.txt"
            if target.exists():
                print(f"  уже есть: {target}")
                continue
            try:
                ds = load_dataset("openlanguagedata/flores_plus", lang, split=split)
            except Exception as e:
                raise SystemExit(
                    f"Не удалось открыть FLORES+ ({e}).\n"
                    "Проверьте: 1) вы приняли условия на https://huggingface.co/datasets/openlanguagedata/flores_plus\n"
                    "           2) выполнили  hf auth login  и вставили токен."
                )
            rows = sorted(ds, key=lambda r: int(r["id"])) if "id" in ds.column_names else list(ds)
            target.write_text("\n".join(r["text"].replace("\n", " ") for r in rows) + "\n", encoding="utf-8")
            print(f"  {target}: {len(rows)} предложений")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nllb-lines", type=int, default=400_000)
    parser.add_argument("--skip-flores", action="store_true")
    args = parser.parse_args()
    download_bible()
    download_nllb(args.nllb_lines)
    if not args.skip_flores:
        download_flores()
    print("Готово. Данные в папке data/raw")


if __name__ == "__main__":
    main()
