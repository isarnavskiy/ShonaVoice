"""Шаг 1. Последовательное скачивание всех открытых источников данных (v4).

Что скачивается (все ссылки проверены 19 декабря 2026):
  1) Библия eBible.org (BibleNLP/ebible): шона Biblica 2017 + Синодальный русский (~30 тыс. стихов).
  2) NLLB (allenai/nllb): первые N строк eng_Latn–sna_Latn, отсортированных по качеству LASER.
  3) Золотые человеческие корпуса: Google SMOL, Masakhane LAFAND-MT, OPUS (wikimedia, translatewiki, Tatoeba).
  4) Новые корпуса v4 (все gated=False):
       * michsethowusu/english-shona_sentence-pairs_mt560 (763 546 человеческих пар en–sn, 99.5 МБ Parquet)
       * facebook/belebele (sna_Latn, rus_Cyrl, eng_Latn — 4 500 прямых пар Q&A; flores_passage не берём!)
       * CommonGlot/udhr_plus (sna_Latn, rus_Cyrl, eng_Latn — ~90 прямых абзацев Декларации прав человека)
       * ayymen/Pontoon-Translations (en-sn — 266 человеческих UI-строк Mozilla)
       * masakhane/afrimgsm (data/eng + data/sna — текстовые задачи)
       * OPUS CCAligned en-sn (86 869 веб-пар, 8.7 МБ ZIP, под строгий фильтр)
       * HuggingFaceFW/finetranslations (sna_Latn — 83 574 документа, 780 МБ Parquet, под фильтр edu>=3 + LaBSE)
  5) Открытые PDF-учебники и Конституция Зимбабве 2013 (FSI Shona, Fivaz & Ratzlaff, Veritas EN + SN).
  6) FLORES+ (openlanguagedata/flores_plus) — тестовый набор (опционально, нужен hf auth login).

Запуск:
  python scripts/01_download.py --skip-flores
  python scripts/01_download.py --skip-flores --skip-finetranslations --skip-pdfs
"""
import argparse
import gzip
import time
import urllib.request
from pathlib import Path

from common import ENG, RAW, RUS, SNA

USER_AGENT = "ShonaVoiceDataBuilder/1.0 (https://github.com/isarnavskiy/ShonaVoice)"

EBIBLE = "https://raw.githubusercontent.com/BibleNLP/ebible/main"
EBIBLE_FILES = {
    "vref.txt": f"{EBIBLE}/metadata/vref.txt",
    "sna-sna.txt": f"{EBIBLE}/corpus/sna-sna.txt",
    "rus-russyn.txt": f"{EBIBLE}/corpus/rus-russyn.txt",
}
NLLB_URL = "https://storage.googleapis.com/allennlp-data-bucket/nllb/eng_Latn-sna_Latn.gz"

SMOL_BASE = "https://huggingface.co/datasets/google/smol/resolve/main"
SMOL_FILES = {
    "smolsent.en_sn.jsonl": f"{SMOL_BASE}/smolsent/en_sn.jsonl",
    "smoldoc.en_sn.jsonl": f"{SMOL_BASE}/smoldoc/en_sn.jsonl",
}
LAFAND_BASE = "https://raw.githubusercontent.com/masakhane-io/lafand-mt/main/data/text_files/en-sna"
LAFAND_FILES = {
    "dev.en": f"{LAFAND_BASE}/dev.en",
    "dev.sna": f"{LAFAND_BASE}/dev.sna",
    "test.en": f"{LAFAND_BASE}/test.en",
    "test.sna": f"{LAFAND_BASE}/test.sna",
}
OPUS_FILES = {
    "wikimedia.en-sn.zip": "https://object.pouta.csc.fi/OPUS-wikimedia/v20260327/moses/en-sn.txt.zip",
    "translatewiki.en-sn.zip": "https://object.pouta.csc.fi/OPUS-translatewiki/v2026-07-01/moses/en-sn.txt.zip",
    "tatoeba.en-sn.zip": "https://object.pouta.csc.fi/OPUS-Tatoeba/v2026-07-08/moses/en-sn.txt.zip",
}

MT560_URL = "https://huggingface.co/datasets/michsethowusu/english-shona_sentence-pairs_mt560/resolve/main/data/train-00000-of-00001.parquet"
BELEBELE_BASE = "https://huggingface.co/datasets/facebook/belebele/resolve/main/data"
BELEBELE_FILES = {
    "eng_Latn.jsonl": f"{BELEBELE_BASE}/eng_Latn.jsonl",
    "rus_Cyrl.jsonl": f"{BELEBELE_BASE}/rus_Cyrl.jsonl",
    "sna_Latn.jsonl": f"{BELEBELE_BASE}/sna_Latn.jsonl",
}
UDHR_BASE = "https://huggingface.co/datasets/CommonGlot/udhr_plus/resolve/main/jsonl"
UDHR_FILES = {
    "eng_Latn.jsonl": f"{UDHR_BASE}/eng_Latn.jsonl",
    "rus_Cyrl.jsonl": f"{UDHR_BASE}/rus_Cyrl.jsonl",
    "sna_Latn.jsonl": f"{UDHR_BASE}/sna_Latn.jsonl",
}
PONTOON_URL = "https://huggingface.co/datasets/ayymen/Pontoon-Translations/resolve/main/en-sn.tsv"
AFRIMGSM_BASE = "https://huggingface.co/datasets/masakhane/afrimgsm/resolve/main/data"
AFRIMGSM_FILES = {
    "eng_dev.tsv": f"{AFRIMGSM_BASE}/eng/dev.tsv",
    "eng_test.tsv": f"{AFRIMGSM_BASE}/eng/test.tsv",
    "sna_dev.tsv": f"{AFRIMGSM_BASE}/sna/dev.tsv",
    "sna_test.tsv": f"{AFRIMGSM_BASE}/sna/test.tsv",
}
CCALIGNED_URL = "https://object.pouta.csc.fi/OPUS-CCAligned/v1/moses/en-sn.txt.zip"
FINETRANSLATIONS_URL = "https://huggingface.co/datasets/HuggingFaceFW/finetranslations/resolve/main/data/sna_Latn/000_00000.parquet"

PDF_FILES = {
    "fsi_shona_basic_course.pdf": "https://fsi-languages.yojik.eu/languages/FSI/Shona/Basic/FSI%20-%20Shona%20Basic%20Course%20-%20Student%20Text.pdf",
    "fivaz_ratzlaff_shona_lessons.pdf": "https://archive.org/download/fivaz-ratzlaff-shona-language-lessons-new-edition/Fivaz%20%26%20Ratzlaff%20-%20Shona%20Language%20Lessons%2C%20New%20Edition.pdf",
    "constitution_zimbabwe_en.pdf": "https://www.veritaszim.net/sites/veritas_d/files/Constitution%20of%20Zimbabwe%20Amendment%20%28No.%2020%29.pdf",
    "constitution_zimbabwe_sn.pdf": "https://www.veritaszim.net/sites/veritas_d/files/Constitution%20of%20Zimbabwe%202013%20%28PDF%20Format%29%20SHONA.pdf",
}


def fetch(url: str, target: Path, tries: int = 5, timeout: int = 120):
    if target.exists() and target.stat().st_size > 0:
        mb = target.stat().st_size / (1024 * 1024)
        print(f"  уже есть: {target} ({mb:.2f} МБ)", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, tries + 1):
        try:
            print(f"  качаю {url}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                next_report = 50 * 1024 * 1024
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if done >= next_report:
                        if total > 0:
                            print(f"    {done / (1024 * 1024):.0f} / {total / (1024 * 1024):.0f} МБ", flush=True)
                        else:
                            print(f"    {done / (1024 * 1024):.0f} МБ", flush=True)
                        next_report += 50 * 1024 * 1024
            if total > 0 and tmp.stat().st_size != total:
                raise IOError(f"неполная загрузка: {tmp.stat().st_size} != {total}")
            tmp.rename(target)
            print(f"  готово: {target} ({target.stat().st_size / (1024 * 1024):.2f} МБ)", flush=True)
            return
        except Exception as e:
            print(f"  ошибка ({e}), попытка {attempt}/{tries}", flush=True)
            if tmp.exists():
                tmp.unlink()
            time.sleep(5 * attempt)
    raise SystemExit(f"Не удалось скачать {url}")


def download_bible():
    print("1/6 Библия (eBible.org)", flush=True)
    for name, url in EBIBLE_FILES.items():
        fetch(url, RAW / "ebible" / name)


def download_nllb(lines: int):
    print(f"2/6 NLLB английский–шона: первые {lines} строк (лучшие по качеству)", flush=True)
    target = RAW / "nllb.eng-sna.tsv.gz"
    if target.exists() and target.stat().st_size > 0:
        print(f"  уже есть: {target} (удалите файл, чтобы скачать заново)", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    for attempt in range(1, 6):
        try:
            written = 0
            req = urllib.request.Request(NLLB_URL, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as response, \
                    gzip.GzipFile(fileobj=response) as source, \
                    gzip.open(tmp, "wt", encoding="utf-8") as out:
                for raw in source:
                    cols = raw.decode("utf-8", errors="replace").rstrip("\n").split("\t")
                    if len(cols) < 3:
                        continue
                    out.write(f"{cols[0]}\t{cols[1]}\t{cols[2]}\n")
                    written += 1
                    if written % 50000 == 0:
                        print(f"  {written} строк", flush=True)
                    if written >= lines:
                        break
            tmp.rename(target)
            print(f"  сохранено {written} строк в {target}", flush=True)
            return
        except Exception as e:
            print(f"  ошибка ({e}), попытка {attempt}/5", flush=True)
            time.sleep(5 * attempt)
    raise SystemExit("Не удалось скачать NLLB")


def download_gold_corpora():
    print("3/6 Золотые человеческие корпуса (Google SMOL, Masakhane LAFAND-MT, OPUS)", flush=True)
    for name, url in SMOL_FILES.items():
        fetch(url, RAW / "smol" / name)
    for name, url in LAFAND_FILES.items():
        fetch(url, RAW / "lafand" / name)
    for name, url in OPUS_FILES.items():
        try:
            fetch(url, RAW / "opus" / name, tries=3)
        except SystemExit as e:
            print(f"  ПРИМЕЧАНИЕ: пропускаю {name} ({e})", flush=True)


def download_extra_corpora(skip_finetranslations: bool):
    print("4/6 Новые корпуса v4 (mt560, Belebele, UDHR+, Pontoon, AfriMGSM, CCAligned, FineTranslations)", flush=True)
    fetch(MT560_URL, RAW / "mt560" / "train.parquet", tries=5)
    for name, url in BELEBELE_FILES.items():
        fetch(url, RAW / "belebele" / name, tries=5)
    for name, url in UDHR_FILES.items():
        fetch(url, RAW / "udhr_plus" / name, tries=5)
    fetch(PONTOON_URL, RAW / "pontoon" / "en-sn.tsv", tries=5)
    for name, url in AFRIMGSM_FILES.items():
        fetch(url, RAW / "afrimgsm" / name, tries=5)
    fetch(CCALIGNED_URL, RAW / "opus" / "ccaligned.en-sn.zip", tries=5)
    if skip_finetranslations:
        print("  пропускаю FineTranslations (--skip-finetranslations)", flush=True)
    else:
        fetch(FINETRANSLATIONS_URL, RAW / "finetranslations" / "000_00000.parquet", tries=5, timeout=180)


def download_pdfs():
    print("5/6 Открытые PDF-учебники и Конституция Зимбабве 2013", flush=True)
    for name, url in PDF_FILES.items():
        try:
            fetch(url, RAW / "pdfs" / name, tries=3, timeout=120)
        except SystemExit as e:
            print(f"  ПРЕДУПРЕЖДЕНИЕ: не удалось скачать PDF {name} ({e}), продолжаю...", flush=True)


def download_flores():
    print("6/6 FLORES+ (dev и devtest) для шона, русского и английского", flush=True)
    from datasets import load_dataset

    folder = RAW / "flores"
    folder.mkdir(parents=True, exist_ok=True)
    for lang in (SNA, RUS, ENG):
        for split in ("dev", "devtest"):
            target = folder / f"{split}.{lang}.txt"
            if target.exists():
                print(f"  уже есть: {target}", flush=True)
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
            print(f"  {target}: {len(rows)} предложений", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nllb-lines", type=int, default=400_000)
    parser.add_argument("--skip-flores", action="store_true")
    parser.add_argument("--skip-finetranslations", action="store_true")
    parser.add_argument("--skip-pdfs", action="store_true")
    args = parser.parse_args()
    download_bible()
    download_nllb(args.nllb_lines)
    download_gold_corpora()
    download_extra_corpora(args.skip_finetranslations)
    if not args.skip_pdfs:
        download_pdfs()
    if not args.skip_flores:
        download_flores()
    print("Готово. Все данные в папке data/raw", flush=True)


if __name__ == "__main__":
    main()
