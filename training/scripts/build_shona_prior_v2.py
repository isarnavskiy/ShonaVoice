"""Пересборка таблицы частот 1–5-грамм символов шона (app/src/main/resources/asr_language/sna.json).

В отличие от базовой таблицы (Leipzig 2018 + FLEURS train), v2 строится на чистом светском
корпусе шона из training/data/clean/ (с отделёнными религиозными текстами и 0 утечек с тестами
FLEURS/NTREX) + ~320 высокочастотных слов «шонглиша» (бытовые английские вставки, числа словами,
единицы, зимбабвийские города и локативы), чтобы CtcDecoder не переписывал английские слова и
топонимы в библейскую лексику.

Формат выхода 100% совместим с CtcDecoder.kt: плоский JSON {"ngram": int_count}, размер ~1.5–2.2 МБ.
"""
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "training" / "data" / "clean"
RAW = ROOT / "training" / "data" / "raw"
OUT_JSON = ROOT / "app" / "src" / "main" / "resources" / "asr_language" / "sna.json"

ORDER = 5
ALPHABET = set("abcdefghijklmnopqrstuvwxyz-'’ ")

# Источники: (файл в training/data/clean, индекс колонки шона, вес, макс. строк или None)
SOURCES = [
    ("phrasebook.sna-rus.tsv", 0, 20, None),
    ("gold.eng-sna.tsv", 1, 6, None),
    ("direct_human.sna-rus.tsv", 0, 4, None),
    ("finetranslations.eng-sna.tsv", 1, 1, None),
    ("mt560_general.eng-sna.tsv", 1, 1, 350_000),
]

# Частые слова «шонглиша» (живой разговорный шона Зимбабве + топонимы и локативы)
SHONGLISH_WORDS = [
    # Школа, работа, институты
    "grade", "primary", "secondary", "boarding", "school", "college", "university",
    "academy", "military", "police", "army", "office", "company", "factory", "bakery",
    "perfect", "hospital", "clinic", "pharmacy", "bank", "shop", "store", "market",
    "hotel", "restaurant", "station", "airport", "border", "church", "village", "town",
    "city", "country", "government", "president", "minister", "project", "contract",
    "business", "meeting", "manager", "boss", "director", "worker", "driver", "doctor",
    "nurse", "teacher", "student", "engineer", "mechanic", "builder", "guard", "soldier",
    # Время, числа, единицы
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
    "eighty", "ninety", "hundred", "thousand", "million", "first", "second", "third",
    "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    "second", "seconds", "minute", "minutes", "hour", "hours", "day", "days",
    "week", "weeks", "month", "months", "year", "years", "morning", "afternoon",
    "evening", "night", "today", "tomorrow", "yesterday", "time", "times", "clock",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "kilometre", "kilometres", "kilometer", "kilometers", "metre", "metres", "meter",
    "meters", "litre", "litres", "kilogram", "kilograms", "dollar", "dollars", "rand",
    "cent", "cents", "percent", "number", "price", "money", "cash", "change", "pay",
    # Повседневные английские вставки в живой речи шона
    "from", "after", "before", "until", "since", "during", "about", "around", "near",
    "here", "there", "where", "when", "what", "which", "because", "maybe", "really",
    "actually", "already", "always", "never", "still", "just", "only", "very", "more",
    "most", "much", "many", "some", "every", "other", "another", "same", "different",
    "good", "better", "best", "fine", "okay", "nice", "great", "important", "possible",
    "difficult", "hard", "easy", "ready", "busy", "free", "open", "closed", "late",
    "early", "fast", "slow", "small", "large", "long", "short", "high", "low", "right",
    "wrong", "true", "false", "sure", "sorry", "please", "thanks", "thank", "welcome",
    "hello", "imagine", "can", "you", "life", "problem", "problems", "question",
    "answer", "reason", "place", "house", "home", "room", "door", "window", "water",
    "food", "bread", "meat", "milk", "sugar", "salt", "phone", "call", "message",
    "whatsapp", "internet", "network", "battery", "charger", "power", "light", "car",
    "bus", "truck", "road", "street", "bridge", "ticket", "passport", "visa", "paper",
    "document", "documents", "name", "family", "brother", "sister", "mother", "father",
    "friend", "friends", "children", "baby", "people", "person", "man", "woman",
    # Топонимы Зимбабве, стран и локативы шона
    "zimbabwe", "kuzimbabwe", "muzimbabwe",
    "harare", "kuharare", "muharare", "paharare",
    "rusape", "kwarusape", "kurusape", "murusape",
    "kadoma", "kukadoma", "mukadoma",
    "chakari", "kuchakari", "muchakari",
    "chikwaka", "kwachikwaka", "kuchikwaka",
    "bulawayo", "kubulawayo", "mubulawayo",
    "mutare", "kumutare", "mumutare",
    "gweru", "kugweru", "mugweru",
    "kwekwe", "kukwekwe", "mukwekwe",
    "masvingo", "kumasvingo", "mumasvingo",
    "chinhoyi", "kuchinhoyi", "chitungwiza", "kuchitungwiza",
    "marondera", "kumarondera", "bindura", "kubindura",
    "hwange", "kuhwange", "kariba", "kukariba",
    "zvishavane", "kuzvishavane", "chegutu", "kuchegutu",
    "shurugwi", "kushurugwi", "norton", "kunorton",
    "gokwe", "kugokwe", "beitbridge", "kubeitbridge",
    "karoi", "chipinge", "nyanga", "chiredzi",
    "mashonaland", "matabeleland", "manicaland", "midlands",
    "russia", "kurussia", "murussia", "rashiya", "kurashiya",
    "moscow", "kumoscow", "africa", "zambia", "mozambique", "botswana",
    "malawi", "namibia", "kenya", "tanzania", "china", "india", "london",
    "dubai", "johannesburg", "pretoria", "opc", "kuopc", "zrp", "zdf", "zesa",
    "john", "johns", "saint", "st", "bururu", "bhururu", "kambani", "chikoro",
]


def normalize(sentence: str) -> str:
    s = unicodedata.normalize("NFC", (sentence or "").lower())
    s = re.sub(r"[^\w\s'ʼ-]+", " ", s)
    s = s.replace("ʼ", "'").replace("_", " ")
    s = re.sub(r"\d+", " ", s)
    return " ".join(s.split())


def load_eval_blacklist() -> set[str]:
    """Собирает все строки тестовых наборов FLEURS и NTREX (dev + devtest) для 100% защиты от утечки."""
    banned = set()
    for path in (
        RAW / "fleurs" / "dev.sna_Latn.txt",
        RAW / "fleurs" / "devtest.sna_Latn.txt",
        RAW / "ntrex" / "dev.sna_Latn.txt",
        RAW / "ntrex" / "devtest.sna_Latn.txt",
    ):
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                norm = normalize(line)
                if norm:
                    banned.add(norm)
    return banned


def add_counts(counts: Counter, sentences, weight: int):
    pad = " " * (ORDER - 1)
    for sentence in sentences:
        filtered = "".join(c for c in sentence if c in ALPHABET)
        if not filtered:
            continue
        text = pad + filtered + " "
        n = len(text)
        for end in range(ORDER, n + 1):
            for length in range(1, ORDER + 1):
                counts[text[end - length : end]] += weight


def main():
    banned = load_eval_blacklist()
    print(f"Чёрный список тестовых строк (FLEURS+NTREX): {len(banned):,}")

    counts: Counter = Counter()
    total_sentences = 0
    skipped_leaks = 0

    for fname, col, weight, limit in SOURCES:
        path = CLEAN / fname
        if not path.is_file():
            print(f"  [пропуск] нет файла {path}")
            continue
        seen = set()
        kept = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) <= col:
                    continue
                norm = normalize(parts[col])
                if len(norm) < 3 or norm in seen:
                    continue
                if norm in banned:
                    skipped_leaks += 1
                    continue
                seen.add(norm)
                kept.append(norm)
                if limit is not None and len(kept) >= limit:
                    break
        add_counts(counts, kept, weight)
        total_sentences += len(kept)
        print(f"  + {fname:32s}: {len(kept):7,} уникальных строк (вес ×{weight})")

    # Мягкий вклад шонглиш-словаря (вес ×25): выравнивает вероятность английских вставок и
    # топонимов с обычными шона-словами (~+1.3..+1.8), не перебивая шона-грамматику.
    shonglish_phrases = [f"{w}" for w in SHONGLISH_WORDS]
    add_counts(counts, shonglish_phrases, weight=25)
    print(f"  + Шонглиш/топонимы: {len(shonglish_phrases)} слов (вес ×25)")
    print(f"Всего строк: {total_sentences:,}, отфильтровано совпадений с тестами: {skipped_leaks}")

    # Подбираем пороги для длинных n-грамм так, чтобы размер sna.json остался компактным (~1.5–2.2 МБ).
    target_max_bytes = 2_250_000
    min_counts_grid = [
        (0, 1, 2, 5, 12, 22),
        (0, 1, 2, 7, 16, 30),
        (0, 1, 2, 10, 25, 45),
        (0, 1, 2, 15, 35, 65),
    ]
    chosen_compact = None
    chosen_text = None
    chosen_thresholds = None
    for thresholds in min_counts_grid:
        compact = {k: v for k, v in sorted(counts.items()) if v >= thresholds[len(k)]}
        text = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
        size = len(text.encode("utf-8"))
        print(f"  Пороги {thresholds}: {len(compact):,} ключей, {size / (1024*1024):.2f} МБ")
        chosen_compact, chosen_text, chosen_thresholds = compact, text, thresholds
        if size <= target_max_bytes:
            break

    # Нормализуем масштаб счётчиков до безопасного int32 (в CtcDecoder.kt getInt() читает Int32 <= 2.14e9)
    max_val = max(chosen_compact.values())
    if max_val > 1_000_000_000:
        scale = 1_000_000_000.0 / max_val
        chosen_compact = {k: max(1, int(round(v * scale))) for k, v in chosen_compact.items()}
        chosen_text = json.dumps(chosen_compact, ensure_ascii=False, separators=(",", ":"))
        print(f"  Масштабировано под int32 (max был {max_val:,} -> {max(chosen_compact.values()):,})")

    OUT_JSON.write_text(chosen_text, encoding="utf-8")
    final_mb = OUT_JSON.stat().st_size / (1024 * 1024)
    print(f"\nСохранено: {OUT_JSON} ({final_mb:.2f} МБ, {len(chosen_compact):,} ключей, пороги={chosen_thresholds})")


if __name__ == "__main__":
    main()
