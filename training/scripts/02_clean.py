"""Шаг 2. Многоуровневое сито очистки v4 и глобальная дедупликация с приоритетом источника.

Порядок обработки (от высшего доверия к низшему — дубликаты в более шумных слоях отбрасываются):
  1) phrasebook.sna-rus.tsv          ручной разговорник шона ↔ русский
  2) direct_human.sna-rus.tsv        прямые человеческие пары шона ↔ русский:
                                       * facebook/belebele (ТОЛЬКО question + mc_answer1..4;
                                         flores_passage жёстко исключён!)
                                       * CommonGlot/udhr_plus (aligned == True)
  3) custom.sna-rus.tsv              автособранные/свои data/custom/*.sna-rus.tsv (YouTube и др.)
  4) gold.eng-sna.tsv                золотые en–sn: веб-разговорники, PDF-учебники, Конституция,
                                     data/custom/*.eng-sna.tsv, SMOL, LAFAND, AfriMGSM,
                                     OPUS (wikimedia, translatewiki, Tatoeba), Mozilla Pontoon
  5) mt560_general.eng-sna.tsv и     человеческие переводы MT560 (763k, Moses-детокенизация,
     mt560_religious.eng-sna.tsv     разделение светской прозы и религиозных строк)
  6) finetranslations.eng-sna.tsv    HuggingFaceFW/finetranslations (ТОЛЬКО edu_score >= 3,
                                     og_language_score >= 0.99, not early_stop)
  7) nllb.eng-sna.tsv                NLLB (LASER >= min_laser, анти-спам, глобальный дедуп)
  8) ccaligned.eng-sna.tsv           OPUS CCAligned (жёсткий фильтр от веб-спама)
  9) bible.sna-rus.tsv               Библия eBible (защита от сдвига Септуагинты)

Также сохраняет подробный отчёт data/clean/cleaning_report.txt с таблицей и примерами.

Запуск: python scripts/02_clean.py
"""
import argparse
import json
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

from common import CLEAN, DATA, ENG, RAW, RUS, SNA, good_pair, looks_like, normalize, read_tsv, write_tsv

PUNCT_STRIP_RE = re.compile(r"[^\w\s]", re.UNICODE)
SPACES_RE = re.compile(r"\s+")
VERSE_REF_RE = re.compile(r"\b\d{1,3}\s*:\s*\d{1,3}\b")
PLACEHOLDER_RE = re.compile(r"(?:%\d*\$?[sdif]|%[sd]|&[a-z]+;|\{\d*\}|\{\{.*?\}\}|</?[a-z][^>]*>)", re.I)
REPEAT_WORD_RE = re.compile(r"\b(\w{2,})\b(?:\W+\1\b){2,}", re.I)

EN_STOPWORDS = {
    "the", "and", "that", "with", "have", "this", "from", "they", "would",
    "there", "their", "about", "which", "because", "your", "what", "when",
    "where", "will", "been", "were", "into", "more", "some", "could", "should",
    "these", "those", "other", "than", "then", "also", "only", "just",
}

RELIGIOUS_KEYWORDS = (
    "jehovah", "jehovha", "jesus", "jesu", "bible", "bhaibheri", "scripture",
    "scriptures", "magwaro", "apostle", "muapostora", "vaapostora", "revelation",
    "zvakazarurwa", "genesis", "genesisi", "psalm", "mapisarema", "matthew",
    "mateu", "corinthians", "vakorinde", "hebrews", "vahebheru", "satan",
    "satani", "christ", "kristu", "watchtower", "nharireyomurindi",
    "god's kingdom", "umambo hwamwari", "jehovah's witnesses", "zvapupu zvajehovha",
    "israeli", "israelites", "vaisraeri", "pharisees", "vafarisi", "messiah", "mesiya",
)
RELIGIOUS_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in RELIGIOUS_KEYWORDS) + r")\b",
    re.I,
)

SPAM_KEYWORDS = (
    "casino", "forex", "porn", "xxx", "betting", "slot machine", "citizenship",
    "download pdf", "click here", "all rights reserved", "privacy policy",
    "cookie policy", "terms of service", "subscribe now", "buy now", "promo code",
    "free shipping", "whatsapp +", "telegram @",
)
SPAM_RE = re.compile(r"(?:" + "|".join(re.escape(w) for w in SPAM_KEYWORDS) + r")", re.I)


def norm_key(text: str) -> str:
    """Ключ без пунктуации и регистра для жёсткого анти-ликиджа и дедупликации."""
    s = PUNCT_STRIP_RE.sub(" ", normalize(text).lower())
    return SPACES_RE.sub(" ", s).strip()


def detokenize_moses(text: str) -> str:
    """Убирает Moses-пробелы перед пунктуацией (типично для MT560 / JW300)."""
    s = normalize(text)
    s = re.sub(r"\s+([,.;:?!%])", r"\1", s)
    s = re.sub(r"([(\[{])\s+", r"\1", s)
    s = re.sub(r"\s+([)\]}])", r"\1", s)
    s = re.sub(r"\s+('(?:s|re|ve|ll|m|d)|n't)\b", r"\1", s, flags=re.I)
    s = re.sub(r'"\s+([^"]+?)\s+"', r'"\1"', s)
    s = re.sub(r"'\s+([^']+?)\s+'", r"'\1'", s)
    s = re.sub(r"([,.;:?!])([A-Za-zА-Яа-яЁё])", r"\1 \2", s)
    return SPACES_RE.sub(" ", s).strip()


def has_code_placeholder(text: str) -> bool:
    return bool(PLACEHOLDER_RE.search(text))


def words(text: str) -> set[str]:
    return {w for w in PUNCT_STRIP_RE.sub(" ", text.lower()).split() if len(w) > 2}


def looks_too_english(en: str, sn: str, max_overlap: float = 0.5) -> bool:
    we, ws = words(en), words(sn)
    if ws and len(we & ws) / len(ws) > max_overlap:
        return True
    sn_toks = [w for w in PUNCT_STRIP_RE.sub(" ", sn.lower()).split() if len(w) >= 3]
    if len(sn_toks) >= 4:
        en_stop_share = sum(1 for w in sn_toks if w in EN_STOPWORDS) / len(sn_toks)
        if en_stop_share >= 0.35:
            return True
    return False


def is_religious_mt560(en: str, sn: str) -> bool:
    if VERSE_REF_RE.search(en) or VERSE_REF_RE.search(sn):
        return True
    if RELIGIOUS_RE.search(en) or RELIGIOUS_RE.search(sn):
        return True
    return False


def is_web_spam(en: str, sn: str) -> bool:
    for t in (en, sn):
        if SPAM_RE.search(t) or REPEAT_WORD_RE.search(t):
            return True
        letters = [c for c in t if c.isalpha()]
        if len(letters) >= 12:
            upper_share = sum(1 for c in letters if c.isupper()) / len(letters)
            if upper_share > 0.70:
                return True
        non_alpha = sum(1 for c in t if not c.isalpha() and not c.isspace())
        if len(t) >= 10 and non_alpha / len(t) > 0.30:
            return True
    return False


def test_sentences() -> set[str]:
    """Собирает все фразы из тестовых наборов (FLORES+, NTREX-128, FLEURS) в сыром и безпунктуационном виде."""
    seen = set()
    for name in ("flores", "ntrex", "fleurs"):
        folder = RAW / name
        if not folder.exists():
            if name == "flores":
                print("  ПРИМЕЧАНИЕ: нет data/raw/flores (после скачивания FLORES+ можно перепрогнать 02_clean.py)")
            continue
        for path in folder.glob("*.txt"):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    seen.add(normalize(line).lower())
                    nk = norm_key(line)
                    if nk:
                        seen.add(nk)
        for path in folder.glob("*.tsv"):
            for cols in read_tsv(path):
                if len(cols) >= 3 and cols[2].strip():
                    seen.add(normalize(cols[2]).lower())
                    nk = norm_key(cols[2])
                    if nk:
                        seen.add(nk)
    print(f"  Исключаем пересечения с тестами: {len(seen)} уникальных ключей")
    return seen


def in_test(test_keys: set[str], *texts: str) -> bool:
    for t in texts:
        if not t:
            continue
        if t.lower() in test_keys or norm_key(t) in test_keys:
            return True
    return False


class DedupState:
    def __init__(self):
        self.seen_sn: set[str] = set()
        self.seen_en: set[str] = set()
        self.seen_sn_ru: set[tuple[str, str]] = set()

    def add_sn_ru(self, sn: str, ru: str) -> bool:
        ks, kr = norm_key(sn), norm_key(ru)
        if not ks or not kr or (ks, kr) in self.seen_sn_ru:
            return False
        self.seen_sn_ru.add((ks, kr))
        self.seen_sn.add(ks)
        return True

    def add_en_sn(self, en: str, sn: str) -> bool:
        ke, ks = norm_key(en), norm_key(sn)
        if not ke or not ks:
            return False
        if ks in self.seen_sn or ke in self.seen_en:
            return False
        self.seen_en.add(ke)
        self.seen_sn.add(ks)
        return True


def clean_phrasebook(test: set[str], dedup: DedupState, summary: list):
    pb = Path("phrasebook.sna-rus.tsv")
    raw_n, kept = 0, []
    if pb.exists():
        for cols in read_tsv(pb):
            if len(cols) < 2 or cols[0].startswith("#"):
                continue
            raw_n += 1
            s, r = normalize(cols[0]), normalize(cols[1])
            if not s or not r or not looks_like(SNA, s) or not looks_like(RUS, r):
                continue
            if in_test(test, s, r):
                continue
            if dedup.add_sn_ru(s, r):
                kept.append((s, r))
    out = CLEAN / "phrasebook.sna-rus.tsv"
    write_tsv(out, kept)
    print(f"  1) Разговорник (phrasebook): {raw_n} → {len(kept)}")
    summary.append(("phrasebook.sna-rus.tsv", raw_n, len(kept), kept))


def clean_direct_human(test: set[str], dedup: DedupState, summary: list):
    """Прямые человеческие пары шона ↔ русский: Belebele (ТОЛЬКО Q&A, без flores_passage!) + UDHR+."""
    raw_n, dropped_test, kept = 0, 0, []

    # Belebele: строго только question и mc_answer1..4 (flores_passage НЕ берём!)
    b_sn = RAW / "belebele" / "sna_Latn.jsonl"
    b_ru = RAW / "belebele" / "rus_Cyrl.jsonl"
    if b_sn.exists() and b_ru.exists():
        sn_map = {}
        for ln in b_sn.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            sn_map[(row["link"], str(row["question_number"]))] = row
        for ln in b_ru.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            ru_row = json.loads(ln)
            key = (ru_row["link"], str(ru_row["question_number"]))
            sn_row = sn_map.get(key)
            if not sn_row:
                continue
            for field in ("question", "mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4"):
                raw_n += 1
                s = normalize(str(sn_row.get(field, "")))
                r = normalize(str(ru_row.get(field, "")))
                if not good_pair(s, r, min_chars=4, max_chars=400, max_ratio=3.2):
                    continue
                if not looks_like(SNA, s) or not looks_like(RUS, r):
                    continue
                if in_test(test, s, r):
                    dropped_test += 1
                    continue
                if dedup.add_sn_ru(s, r):
                    kept.append((s, r, "belebele_qa"))

    # UDHR+: выравнивание по unit где aligned == True на обеих сторонах
    u_sn = RAW / "udhr_plus" / "sna_Latn.jsonl"
    u_ru = RAW / "udhr_plus" / "rus_Cyrl.jsonl"
    if u_sn.exists() and u_ru.exists():
        sn_u = {}
        for ln in u_sn.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if row.get("aligned") and row.get("unit") and row.get("text"):
                sn_u[row["unit"]] = row["text"]
        for ln in u_ru.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if row.get("aligned") and row.get("unit") in sn_u and row.get("text"):
                raw_n += 1
                s = normalize(str(sn_u[row["unit"]]))
                r = normalize(str(row["text"]))
                if not good_pair(s, r, min_chars=6, max_chars=600, max_ratio=3.0):
                    continue
                if not looks_like(SNA, s) or not looks_like(RUS, r):
                    continue
                if in_test(test, s, r):
                    dropped_test += 1
                    continue
                if dedup.add_sn_ru(s, r):
                    kept.append((s, r, "udhr_plus"))

    out = CLEAN / "direct_human.sna-rus.tsv"
    write_tsv(out, kept)
    print(f"  2) Прямые человеческие sn–ru (Belebele Q&A + UDHR+): {raw_n} → {len(kept)} (в тесте {dropped_test})")
    summary.append(("direct_human.sna-rus.tsv", raw_n, len(kept), kept))


def clean_custom(test: set[str], dedup: DedupState, summary: list):
    """Автособранные/пользовательские data/custom/*.sna-rus.tsv (отдельно от phrasebook, под LaBSE)."""
    raw_n, kept = 0, []
    custom_dir = DATA / "custom"
    if custom_dir.is_dir():
        for src_path in sorted(custom_dir.glob("*.sna-rus.tsv")):
            tag = f"custom_{src_path.stem.split('.')[0]}"
            for cols in read_tsv(src_path):
                if len(cols) < 2 or cols[0].startswith("#"):
                    continue
                raw_n += 1
                s, r = normalize(cols[0]), normalize(cols[1])
                if not good_pair(s, r, min_chars=3, max_chars=400, max_ratio=3.0):
                    continue
                if not looks_like(SNA, s) or not looks_like(RUS, r):
                    continue
                if in_test(test, s, r):
                    continue
                if dedup.add_sn_ru(s, r):
                    kept.append((s, r, tag))
    out = CLEAN / "custom.sna-rus.tsv"
    write_tsv(out, kept)
    print(f"  3) Свои/YouTube прямые пары (data/custom/*.sna-rus.tsv): {raw_n} → {len(kept)}")
    summary.append(("custom.sna-rus.tsv", raw_n, len(kept), kept))


def iter_gold_raw():
    """Все золотые en–sn источники в порядке убывания разговорности и качества."""
    # 1) Веб-разговорники и PDF-учебники/Конституция
    for path, default_tag in [
        (RAW / "web" / "phrasebooks.eng-sna.tsv", "web_phrasebook"),
        (RAW / "pdfs" / "textbooks.eng-sna.tsv", "pdf_textbook"),
        (RAW / "pdfs" / "constitution.eng-sna.tsv", "pdf_constitution"),
    ]:
        if path.exists():
            for cols in read_tsv(path):
                if len(cols) >= 2:
                    yield cols[0], cols[1], (cols[2] if len(cols) >= 3 and cols[2] else default_tag)

    # 2) Пользовательские / YouTube en-sn
    custom_dir = DATA / "custom"
    if custom_dir.is_dir():
        for p in sorted(custom_dir.glob("*.eng-sna.tsv")):
            tag = f"custom_{p.stem.split('.')[0]}"
            for cols in read_tsv(p):
                if len(cols) >= 2:
                    yield cols[0], cols[1], tag

    # 3) Google SMOL
    smol_dir = RAW / "smol"
    if smol_dir.is_dir():
        for p in sorted(smol_dir.glob("*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if "srcs" in row and "trgs" in row:
                    for e, s in zip(row["srcs"], row["trgs"]):
                        yield e, s, "smoldoc"
                elif "src" in row and "trg" in row:
                    yield row["src"], row["trg"], "smolsent"

    # 4) Masakhane LAFAND-MT
    lafand_dir = RAW / "lafand"
    if lafand_dir.is_dir():
        for split in ("dev", "test", "train"):
            fe, fs = lafand_dir / f"{split}.en", lafand_dir / f"{split}.sna"
            if fe.exists() and fs.exists():
                for e, s in zip(
                    fe.read_text(encoding="utf-8").splitlines(),
                    fs.read_text(encoding="utf-8").splitlines(),
                ):
                    yield e, s, "lafand"

    # 5) Masakhane AfriMGSM (eng_{dev,test}.tsv <-> sna_{dev,test}.tsv, колонка question)
    mgsm_dir = RAW / "afrimgsm"
    if mgsm_dir.is_dir():
        for split in ("dev", "test"):
            fe, fs = mgsm_dir / f"eng_{split}.tsv", mgsm_dir / f"sna_{split}.tsv"
            if fe.exists() and fs.exists():
                en_rows = list(read_tsv(fe))
                sn_rows = list(read_tsv(fs))
                for er, sr in zip(en_rows[1:], sn_rows[1:]):
                    if er and sr and er[0].strip() and sr[0].strip():
                        yield er[0], sr[0], "afrimgsm"

    # 6) OPUS gold (wikimedia, translatewiki, Tatoeba — НЕ ccaligned!)
    opus_dir = RAW / "opus"
    if opus_dir.is_dir():
        for zp in sorted(opus_dir.glob("*.zip")):
            if "ccaligned" in zp.name.lower():
                continue
            tag = f"opus_{zp.stem.split('.')[0]}"
            try:
                with zipfile.ZipFile(zp) as z:
                    en_names = [n for n in z.namelist() if n.endswith(".en")]
                    sn_names = [n for n in z.namelist() if n.endswith(".sn")]
                    if en_names and sn_names:
                        en_lines = z.read(en_names[0]).decode("utf-8", errors="replace").splitlines()
                        sn_lines = z.read(sn_names[0]).decode("utf-8", errors="replace").splitlines()
                        for e, s in zip(en_lines, sn_lines):
                            yield e, s, tag
            except Exception as exc:
                print(f"  ПРИМЕЧАНИЕ: не удалось прочитать {zp.name}: {exc}")

    # 7) Mozilla Pontoon
    pontoon = RAW / "pontoon" / "en-sn.tsv"
    if pontoon.exists():
        rows = list(read_tsv(pontoon))
        for cols in rows[1:]:
            if len(cols) >= 2:
                yield cols[0], cols[1], "pontoon"


def clean_gold(test: set[str], dedup: DedupState, summary: list):
    stats = defaultdict(int)
    by_src = defaultdict(int)
    kept = []
    for raw_en, raw_sn, src in iter_gold_raw():
        stats["всего"] += 1
        en, sn = normalize(raw_en), normalize(raw_sn)
        if has_code_placeholder(en) or has_code_placeholder(sn):
            stats["плейсхолдер"] += 1
            continue
        if not good_pair(en, sn, min_chars=3, max_chars=400, max_ratio=3.5) or not looks_like(ENG, en) or not looks_like(SNA, sn):
            stats["фильтр"] += 1
            continue
        if looks_too_english(en, sn, max_overlap=0.6):
            stats["шона похож на англ."] += 1
            continue
        if in_test(test, en, sn):
            stats["в тесте"] += 1
            continue
        if not dedup.add_en_sn(en, sn):
            stats["повтор"] += 1
            continue
        kept.append((en, sn, src))
        by_src[src] += 1
    out = CLEAN / "gold.eng-sna.tsv"
    write_tsv(out, kept)
    print(f"  4) Золотые en–sn: {dict(stats)} → {len(kept)} | по источникам: {dict(sorted(by_src.items()))}")
    summary.append(("gold.eng-sna.tsv", stats["всего"], len(kept), kept))


def clean_mt560(test: set[str], dedup: DedupState, summary: list):
    pq_path = RAW / "mt560" / "train.parquet"
    if not pq_path.exists():
        print("  5) MT560: файл не найден, пропускаю")
        return
    import pyarrow.parquet as pq

    stats = defaultdict(int)
    gen_rows, rel_rows = [], []
    pf = pq.ParquetFile(pq_path)
    for batch in pf.iter_batches(batch_size=50_000, columns=["eng", "sna"]):
        en_col = batch.column("eng").to_pylist()
        sn_col = batch.column("sna").to_pylist()
        for raw_en, raw_sn in zip(en_col, sn_col):
            stats["всего"] += 1
            if not raw_en or not raw_sn:
                stats["фильтр"] += 1
                continue
            en, sn = detokenize_moses(str(raw_en)), detokenize_moses(str(raw_sn))
            if has_code_placeholder(en) or has_code_placeholder(sn):
                stats["плейсхолдер"] += 1
                continue
            if not good_pair(en, sn, min_chars=6, max_chars=350, max_ratio=2.5) or not looks_like(ENG, en) or not looks_like(SNA, sn):
                stats["фильтр"] += 1
                continue
            if looks_too_english(en, sn, max_overlap=0.5):
                stats["шона похож на англ."] += 1
                continue
            if in_test(test, en, sn):
                stats["в тесте"] += 1
                continue
            if not dedup.add_en_sn(en, sn):
                stats["повтор"] += 1
                continue
            if is_religious_mt560(en, sn):
                rel_rows.append((en, sn))
            else:
                gen_rows.append((en, sn))
    write_tsv(CLEAN / "mt560_general.eng-sna.tsv", gen_rows)
    write_tsv(CLEAN / "mt560_religious.eng-sna.tsv", rel_rows)
    print(f"  5) MT560: {dict(stats)} → general={len(gen_rows)}, religious={len(rel_rows)}")
    summary.append(("mt560_general.eng-sna.tsv", stats["всего"], len(gen_rows), gen_rows))
    summary.append(("mt560_religious.eng-sna.tsv", stats["всего"], len(rel_rows), rel_rows))


def extract_ft_pairs_from_chunks(og_chunks, tr_chunks):
    """Извлекает короткие выровненные абзацы/сегменты из чанков FineTranslations."""
    if not og_chunks or not tr_chunks or len(og_chunks) != len(tr_chunks):
        return
    for s_chunk, e_chunk in zip(og_chunks, tr_chunks):
        if not s_chunk or not e_chunk:
            continue
        s_lines = [normalize(x) for x in str(s_chunk).splitlines() if x.strip()]
        e_lines = [normalize(x) for x in str(e_chunk).splitlines() if x.strip()]
        if len(s_lines) == len(e_lines) and len(s_lines) >= 1:
            for e, s in zip(e_lines, s_lines):
                if 20 <= len(e) <= 350 and 20 <= len(s) <= 350:
                    yield e, s
        else:
            e, s = normalize(str(e_chunk)), normalize(str(s_chunk))
            if 20 <= len(e) <= 350 and 20 <= len(s) <= 350:
                yield e, s


def clean_finetranslations(test: set[str], dedup: DedupState, summary: list):
    pq_path = RAW / "finetranslations" / "000_00000.parquet"
    if not pq_path.exists():
        print("  6) FineTranslations: файл не найден, пропускаю")
        return
    import pyarrow.parquet as pq

    stats = defaultdict(int)
    kept = []
    pf = pq.ParquetFile(pq_path)
    cols = ["og_chunks", "translated_chunks", "edu_score", "og_language_score", "early_stop"]
    for batch in pf.iter_batches(batch_size=2_000, columns=cols):
        d = batch.to_pydict()
        for og_c, tr_c, edu, lsc, estop in zip(
            d["og_chunks"], d["translated_chunks"], d["edu_score"], d["og_language_score"], d["early_stop"]
        ):
            stats["документов"] += 1
            if estop or edu is None or edu < 3 or lsc is None or lsc < 0.99:
                stats["док_отсеян_edu_lang"] += 1
                continue
            stats["док_прошёл"] += 1
            for en, sn in extract_ft_pairs_from_chunks(og_c, tr_c):
                stats["сегментов"] += 1
                if has_code_placeholder(en) or has_code_placeholder(sn):
                    stats["плейсхолдер"] += 1
                    continue
                if not good_pair(en, sn, min_chars=20, max_chars=350, max_ratio=2.2) or not looks_like(ENG, en) or not looks_like(SNA, sn):
                    stats["фильтр"] += 1
                    continue
                if is_web_spam(en, sn) or looks_too_english(en, sn, max_overlap=0.45):
                    stats["спам_или_англ"] += 1
                    continue
                if in_test(test, en, sn):
                    stats["в тесте"] += 1
                    continue
                if not dedup.add_en_sn(en, sn):
                    stats["повтор"] += 1
                    continue
                kept.append((en, sn))
    write_tsv(CLEAN / "finetranslations.eng-sna.tsv", kept)
    print(f"  6) FineTranslations (edu>=3, lang>=0.99): {dict(stats)} → {len(kept)}")
    summary.append(("finetranslations.eng-sna.tsv", stats["сегментов"], len(kept), kept))


def clean_nllb(test: set[str], min_laser: float, dedup: DedupState, summary: list):
    src = RAW / "nllb.eng-sna.tsv.gz"
    if not src.exists():
        print("  7) NLLB: файл не найден, пропускаю")
        return
    stats = defaultdict(int)
    kept = []
    for cols in read_tsv(src):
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
        if has_code_placeholder(en) or has_code_placeholder(sn):
            stats["плейсхолдер"] += 1
            continue
        if not good_pair(en, sn, min_chars=6, max_chars=300, max_ratio=2.6) or not looks_like(ENG, en) or not looks_like(SNA, sn):
            stats["фильтр"] += 1
            continue
        if is_web_spam(en, sn) or looks_too_english(en, sn, max_overlap=0.5):
            stats["спам_или_англ"] += 1
            continue
        if in_test(test, en, sn):
            stats["в тесте"] += 1
            continue
        if not dedup.add_en_sn(en, sn):
            stats["повтор"] += 1
            continue
        kept.append((en, sn))
    write_tsv(CLEAN / "nllb.eng-sna.tsv", kept)
    print(f"  7) NLLB (после дедупа с высшими слоями): {dict(stats)} → {len(kept)}")
    summary.append(("nllb.eng-sna.tsv", stats["строк"], len(kept), kept))


def clean_ccaligned(test: set[str], dedup: DedupState, summary: list):
    zp = RAW / "opus" / "ccaligned.en-sn.zip"
    if not zp.exists():
        print("  8) OPUS CCAligned: файл не найден, пропускаю")
        return
    stats = defaultdict(int)
    kept = []
    with zipfile.ZipFile(zp) as z:
        en_names = [n for n in z.namelist() if n.endswith(".en")]
        sn_names = [n for n in z.namelist() if n.endswith(".sn")]
        if en_names and sn_names:
            en_lines = z.read(en_names[0]).decode("utf-8", errors="replace").splitlines()
            sn_lines = z.read(sn_names[0]).decode("utf-8", errors="replace").splitlines()
            for raw_en, raw_sn in zip(en_lines, sn_lines):
                stats["строк"] += 1
                en, sn = normalize(raw_en), normalize(raw_sn)
                if has_code_placeholder(en) or has_code_placeholder(sn):
                    stats["плейсхолдер"] += 1
                    continue
                if not good_pair(en, sn, min_chars=12, max_chars=280, max_ratio=2.2) or not looks_like(ENG, en) or not looks_like(SNA, sn):
                    stats["фильтр"] += 1
                    continue
                if is_web_spam(en, sn) or looks_too_english(en, sn, max_overlap=0.45):
                    stats["спам_или_англ"] += 1
                    continue
                if in_test(test, en, sn):
                    stats["в тесте"] += 1
                    continue
                if not dedup.add_en_sn(en, sn):
                    stats["повтор"] += 1
                    continue
                kept.append((en, sn))
    write_tsv(CLEAN / "ccaligned.eng-sna.tsv", kept)
    print(f"  8) OPUS CCAligned (жёсткий фильтр): {dict(stats)} → {len(kept)}")
    summary.append(("ccaligned.eng-sna.tsv", stats["строк"], len(kept), kept))


def clean_bible(test: set[str], dedup: DedupState, summary: list):
    folder = RAW / "ebible"
    if not (folder / "vref.txt").exists():
        print("  9) Библия: файлы не найдены, пропускаю")
        return
    vref = (folder / "vref.txt").read_text(encoding="utf-8").split("\n")
    sna = (folder / "sna-sna.txt").read_text(encoding="utf-8").split("\n")
    rus = (folder / "rus-russyn.txt").read_text(encoding="utf-8").split("\n")
    n = min(len(vref), len(sna), len(rus))

    # Исключаем Псалтирь (PSA) и все главы с разным числом стихов (сдвиг Септуагинты)
    ch_sna, ch_rus = defaultdict(int), defaultdict(int)
    for i in range(n):
        ref = vref[i].strip()
        if not ref or ":" not in ref:
            continue
        bc = ref.rsplit(":", 1)[0]
        if sna[i].strip():
            ch_sna[bc] += 1
        if rus[i].strip():
            ch_rus[bc] += 1
    valid_chapters = {
        bc for bc in ch_sna
        if bc and ch_sna[bc] > 0 and ch_sna[bc] == ch_rus[bc] and not bc.startswith("PSA ")
    }

    stats = defaultdict(int)
    kept = []
    for i in range(n):
        stats["всего стихов"] += 1
        ref = vref[i].strip()
        bc = ref.rsplit(":", 1)[0] if ":" in ref else ""
        if bc not in valid_chapters:
            stats["сдвиг нумерации"] += 1
            continue
        s, r = sna[i].strip(), rus[i].strip()
        nxt_s = sna[i + 1].strip() if i + 1 < n else ""
        nxt_r = rus[i + 1].strip() if i + 1 < n else ""
        if not s or not r or "<range>" in (s, r, nxt_s, nxt_r):
            stats["пустые/объединённые"] += 1
            continue
        s, r = normalize(s), normalize(r)
        if not good_pair(s, r, max_chars=600, max_ratio=2.5) or not looks_like(SNA, s) or not looks_like(RUS, r):
            stats["фильтр"] += 1
            continue
        if in_test(test, s, r):
            stats["в тесте"] += 1
            continue
        if not dedup.add_sn_ru(s, r):
            stats["повтор"] += 1
            continue
        kept.append((s, r))
    write_tsv(CLEAN / "bible.sna-rus.tsv", kept)
    print(f"  9) Библия (eBible): {dict(stats)} → {len(kept)}")
    summary.append(("bible.sna-rus.tsv", n, len(kept), kept))


def write_cleaning_report(summary: list):
    lines = ["=== СВОДНЫЙ ОТЧЁТ ОЧИСТКИ ДАННЫХ (v4) ===\n"]
    lines.append(f"{'Файл в data/clean/':32s} | {'Сырых':>10s} | {'Чистых':>10s} | {'Доля':>6s}")
    lines.append("-" * 68)
    total_clean = 0
    for fname, raw_n, clean_n, _ in summary:
        pct = f"{100.0 * clean_n / max(1, raw_n):.1f}%" if raw_n else "—"
        lines.append(f"{fname:32s} | {raw_n:>10d} | {clean_n:>10d} | {pct:>6s}")
        total_clean += clean_n
    lines.append("-" * 68)
    lines.append(f"{'ИТОГО УНИКАЛЬНЫХ ЧИСТЫХ ПАР':32s} | {'':>10s} | {total_clean:>10d} |")

    rnd = random.Random(42)
    lines.append("\n=== СЛУЧАЙНЫЕ ПРИМЕРЫ ПО КАЖДОМУ ИСТОЧНИКУ (проверка глазами) ===")
    for fname, _, clean_n, rows in summary:
        if not rows:
            continue
        lines.append(f"\n--- {fname} ({clean_n} пар) ---")
        for row in rnd.sample(rows, min(5, len(rows))):
            tag = f"[{row[2]}] " if len(row) >= 3 else ""
            lines.append(f"  {tag}{row[0][:140]}")
            lines.append(f"     → {row[1][:140]}")

    rep_path = CLEAN / "cleaning_report.txt"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nСводный отчёт сохранён в {rep_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-laser", type=float, default=1.06,
                        help="минимальная оценка качества пары в NLLB (чем выше, тем строже)")
    args = parser.parse_args()
    test = test_sentences()
    dedup = DedupState()
    summary = []

    print("Очистка v4 (строгий порядок приоритета слоёв):")
    clean_phrasebook(test, dedup, summary)
    clean_direct_human(test, dedup, summary)
    clean_custom(test, dedup, summary)
    clean_gold(test, dedup, summary)
    clean_mt560(test, dedup, summary)
    clean_finetranslations(test, dedup, summary)
    clean_nllb(test, args.min_laser, dedup, summary)
    clean_ccaligned(test, dedup, summary)
    clean_bible(test, dedup, summary)
    write_cleaning_report(summary)
    print("Готово. Чистые данные в папке data/clean")


if __name__ == "__main__":
    main()
