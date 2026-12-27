"""Сборка компактного частотного словаря шона + шонглиша для расклейки слов и ROVER.

Выход: app/src/main/resources/asr_language/sna_words.tsv (~450 КБ, ~150 КБ в APK)
Формат строк: word\tfreq\tflag  (flag='e' для частых английских слов шонглиша, иначе пусто).

Строится из светских корпусов в training/data/clean/ с 0% утечек из тестовых наборов
FLORES+, NTREX-128 и FLEURS (dev + devtest).

Запуск:
  python3 training/scripts/build_shona_lexicon.py
"""
from collections import Counter
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "training" / "data" / "clean"
RAW = ROOT / "training" / "data" / "raw"
OUT_TSV = ROOT / "app" / "src" / "main" / "resources" / "asr_language" / "sna_words.tsv"

WORD_RE = re.compile(r"[a-z]+")

SOURCES = [
    ("phrasebook.sna-rus.tsv", 0, None, 20),
    ("direct_human.sna-rus.tsv", 0, None, 5),
    ("gold.eng-sna.tsv", 1, 0, 5),
    ("finetranslations.eng-sna.tsv", 1, 0, 1),
    ("mt560_general.eng-sna.tsv", 1, 0, 1),
]

# Ключевые топонимы/локативы и разговорные слова шона, которые часто склеиваются в OmniASR
PRIORITY_SHONA_LOCATIVES = [
    "kuharare", "muharare", "kwarusape", "kurusape", "kukadoma", "mukadoma",
    "kuchakari", "muchakari", "kwachikwaka", "kuchikwaka", "kubulawayo", "mubulawayo",
    "kumutare", "mumutare", "kugweru", "kukwekwe", "kumasvingo", "kuchinhoyi",
    "kuchitungwiza", "kumarondera", "kubindura", "kuhwange", "kukariba",
    "kuzimbabwe", "muzimbabwe", "kurussia", "murussia", "kuopc", "ndobva",
    "ndinonzi", "anonzi", "vanonzi", "kunonzi", "tazoenda", "tazodzoka",
    "tatanga", "makore", "anokwana", "pandasangana", "bhururu", "kambani",
]

PRIORITY_SHONGLISH_EN = [
    "grade", "primary", "secondary", "boarding", "school", "college", "university",
    "academy", "military", "police", "army", "office", "company", "factory", "bakery",
    "perfect", "hospital", "clinic", "pharmacy", "bank", "shop", "store", "market",
    "hotel", "restaurant", "station", "airport", "border", "church", "village", "town",
    "city", "country", "government", "president", "minister", "project", "contract",
    "business", "meeting", "manager", "director", "worker", "driver", "doctor",
    "nurse", "teacher", "student", "engineer", "mechanic", "builder", "guard", "soldier",
    "three", "four", "five", "seven", "eight", "nine", "eleven", "twelve", "thirteen",
    "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
    "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred",
    "thousand", "million", "first", "second", "third", "fourth", "fifth", "sixth",
    "seventh", "eighth", "ninth", "tenth", "seconds", "minute", "minutes", "hour",
    "hours", "week", "weeks", "month", "months", "year", "years", "morning",
    "afternoon", "evening", "night", "today", "tomorrow", "yesterday", "time", "times",
    "clock", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "june", "july", "august", "september",
    "october", "november", "december", "kilometre", "kilometres", "kilometer",
    "kilometers", "metre", "metres", "meter", "meters", "litre", "litres", "kilogram",
    "kilograms", "dollar", "dollars", "rand", "cent", "cents", "percent", "number",
    "price", "money", "cash", "change", "from", "after", "before", "until", "since",
    "during", "about", "around", "near", "here", "there", "where", "when", "what",
    "which", "because", "maybe", "really", "actually", "already", "always", "never",
    "still", "just", "only", "very", "more", "most", "much", "many", "some", "every",
    "other", "another", "same", "different", "good", "better", "best", "fine", "okay",
    "nice", "great", "important", "possible", "difficult", "hard", "easy", "ready",
    "busy", "free", "open", "closed", "late", "early", "fast", "slow", "small", "large",
    "long", "short", "high", "low", "right", "wrong", "true", "false", "sure", "sorry",
    "please", "thanks", "thank", "welcome", "hello", "imagine", "life", "problem",
    "problems", "question", "answer", "reason", "place", "house", "home", "room", "door",
    "window", "water", "food", "bread", "meat", "milk", "sugar", "salt", "phone", "call",
    "message", "whatsapp", "internet", "network", "battery", "charger", "power", "light",
    "truck", "road", "street", "bridge", "ticket", "passport", "visa", "paper",
    "document", "documents", "name", "family", "brother", "sister", "mother", "father",
    "friend", "friends", "children", "baby", "people", "person", "woman", "john", "johns",
    "saint",
]


def load_eval_blacklist() -> set[str]:
    banned: set[str] = set()
    for name in ("fleurs", "ntrex", "flores"):
        for split in ("dev", "devtest"):
            p = RAW / name / f"{split}.sna_Latn.txt"
            if p.is_file():
                for line in p.read_text(encoding="utf-8").splitlines():
                    norm = " ".join(WORD_RE.findall(line.lower()))
                    if norm:
                        banned.add(norm)
    return banned


def main():
    banned = load_eval_blacklist()
    print(f"Чёрный список тестовых строк (FLORES/NTREX/FLEURS): {len(banned):,}")

    sn_counts: Counter[str] = Counter()
    en_counts: Counter[str] = Counter()
    skipped = 0

    for fname, sn_col, en_col, w in SOURCES:
        p = CLEAN / fname
        if not p.is_file():
            print(f"  [пропуск] нет {p}")
            continue
        lines = 0
        with p.open("r", encoding="utf-8") as fin:
            for line in fin:
                cols = line.rstrip("\n").split("\t")
                if len(cols) <= sn_col:
                    continue
                sn_norm = " ".join(WORD_RE.findall(cols[sn_col].lower()))
                if not sn_norm:
                    continue
                if sn_norm in banned:
                    skipped += 1
                    continue
                lines += 1
                for tok in sn_norm.split():
                    sn_counts[tok] += w
                if en_col is not None and len(cols) > en_col:
                    for tok in WORD_RE.findall(cols[en_col].lower()):
                        en_counts[tok] += w
        print(f"  + {fname:32s}: {lines:7,} строк (вес ×{w})")

    print(f"Отфильтровано пересечений с тестами: {skipped}")

    lex: Counter[str] = Counter(
        {w: c for w, c in sn_counts.most_common(40_000) if c >= 4 and len(w) >= 2}
    )
    en_words: set[str] = {
        w for w, c in en_counts.most_common(4_000) if c >= 150 and len(w) >= 4
    }
    en_words.update(w for w in PRIORITY_SHONGLISH_EN if len(w) >= 4)

    for w in en_words:
        lex[w] = max(lex.get(w, 0), min(max(en_counts.get(w, 0), 1500), 5000))

    for loc in PRIORITY_SHONA_LOCATIVES:
        lex[loc] = max(lex.get(loc, 0), 2000)

    OUT_TSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_TSV.open("w", encoding="utf-8") as fout:
        for word, freq in sorted(lex.items(), key=lambda kv: (-kv[1], kv[0])):
            flag = "e" if word in en_words else ""
            if flag:
                fout.write(f"{word}\t{freq}\t{flag}\n")
            else:
                fout.write(f"{word}\t{freq}\n")

    size_kb = OUT_TSV.stat().st_size / 1024.0
    print(f"Сохранено: {OUT_TSV} ({len(lex):,} слов, {len(en_words):,} англ., {size_kb:.1f} КБ)")


if __name__ == "__main__":
    main()
