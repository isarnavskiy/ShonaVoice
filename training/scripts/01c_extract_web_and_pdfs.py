"""Шаг 1в. Автоматическое извлечение пар из открытых веб-разговорников и PDF-учебников/документов.

Что делает:
  1) Веб-разговорники (Omniglot, iLanguages, Learn101, Wikivoyage через Wikimedia API):
       → data/raw/web/phrasebooks.eng-sna.tsv  (английский <TAB> шона <TAB> источник)
  2) Аудит текстового слоя 4 PDF в data/raw/pdfs/ (через pypdf, если установлен):
       * классифицирует каждый PDF как TEXT_LAYER или SCANNED_IMAGE;
       * для чистых текстовых учебников (FSI, Fivaz) извлекает проверенные пары en–sn
         → data/raw/pdfs/textbooks.eng-sna.tsv (если скан или битый OCR — мусор НЕ пишется);
       * для параллельной Конституции Зимбабве 2013 (EN + SN) выравнивает совпадающие статьи/пункты
         → data/raw/pdfs/constitution.eng-sna.tsv.
  3) Пишет подробный отчёт data/clean/extraction_report.txt с примерами.

Запуск:
  python scripts/01c_extract_web_and_pdfs.py
"""
import html
import json
import random
import re
import unicodedata
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from common import CLEAN, ENG, RAW, SNA, good_pair, looks_like, normalize, write_tsv

USER_AGENT = "ShonaVoiceDataBuilder/1.0 (https://github.com/isarnavskiy/ShonaVoice)"

EN_STOP = {
    "the", "and", "that", "with", "have", "this", "from", "they", "would",
    "there", "their", "about", "which", "because", "your", "what", "when",
    "where", "will", "are", "you", "for", "not", "can", "was", "were", "has",
    "please", "how", "who", "why", "good", "hello", "thank", "sorry", "yes",
}
SN_HINTS = (
    "ndi", "ndino", "ndiri", "muri", "vari", "tiri", "zvaka", "zvin", "kwa",
    "mhoro", "mhoroi", "makadii", "wakadii", "ndapota", "ndinotenda", "pamusoroi",
    "handi", "kuti", "uye", "kana", "saka", "asi", "here", "kupi", "zvako", "zvenyu",
)

PAREN_TAG_RE = re.compile(
    r"\s*\((?:sg|pl|inf|frm|m|f|singular|plural|formal|informal|polite|lit\.?[^)]*|to [^)]*|by [^)]*|reply[^)]*|general[^)]*)\)",
    re.I,
)


def fetch_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def strip_tone_diacritics(text: str) -> str:
    """Снимает диакритики тонов (áàâǎ → a), сохраняя обычный латинский алфавит шона."""
    nfd = unicodedata.normalize("NFD", text)
    cleaned = "".join(ch for ch in nfd if not (0x0300 <= ord(ch) <= 0x036F))
    return unicodedata.normalize("NFC", cleaned)


def clean_phrase_cell(text: str) -> str:
    text = html.unescape(text)
    text = PAREN_TAG_RE.sub("", text)
    text = re.sub(r"\s*\[[^\]]*\]", "", text)
    text = re.sub(r"\s+", " ", text).strip(" \t\r\n-:;/|")
    return normalize(text)


def valid_web_pair(en: str, sn: str) -> bool:
    if not good_pair(en, sn, min_chars=3, max_chars=250, max_ratio=3.5):
        return False
    if not looks_like(ENG, en) or not looks_like(SNA, sn):
        return False
    en_l, sn_l = en.lower(), sn.lower()
    if en_l == sn_l:
        return False
    bad_headers = {
        "english", "shona", "english phrases", "shona phrases", "vocabulary",
        "phrase", "translation", "meaning", "pronunciation", "audio", "chishona",
    }
    if en_l in bad_headers or sn_l in bad_headers:
        return False
    # Отсеиваем одиночные буквы/числа
    if len(re.findall(r"[A-Za-z]", en)) < 2 or len(re.findall(r"[A-Za-z]", sn)) < 2:
        return False
    return True


class TableParser(HTMLParser):
    """Извлекает строки таблиц <tr>, сохраняя разрывы <br> внутри ячеек как '\n'."""

    def __init__(self):
        super().__init__()
        self.rows = []
        self._in_tr = False
        self._in_cell = False
        self._cur_row = []
        self._cur_buf = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t == "tr":
            self._in_tr = True
            self._cur_row = []
        elif self._in_tr and t in ("td", "th"):
            self._in_cell = True
            self._cur_buf = []
        elif self._in_cell and t == "br":
            self._cur_buf.append("\n")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ("td", "th") and self._in_cell:
            self._cur_row.append("".join(self._cur_buf))
            self._in_cell = False
            self._cur_buf = []
        elif t == "tr" and self._in_tr:
            if self._cur_row:
                self.rows.append(self._cur_row)
            self._in_tr = False
            self._cur_row = []

    def handle_data(self, data):
        if self._in_cell:
            self._cur_buf.append(data)


class ILanguagesParser(HTMLParser):
    """Извлекает блоки <div class='entry'><span class='entry-source'>...<span class='entry-target'>..."""

    def __init__(self):
        super().__init__()
        self.pairs = []
        self._mode = None
        self._src = []
        self._tgt = []

    def handle_starttag(self, tag, attrs):
        cls = dict(attrs).get("class", "")
        if tag == "div" and "entry" in cls.split():
            self._src, self._tgt = [], []
        elif tag == "span" and "entry-source" in cls.split():
            self._mode = "src"
        elif tag == "span" and "entry-target" in cls.split():
            self._mode = "tgt"

    def handle_endtag(self, tag):
        if tag == "span" and self._mode is not None:
            self._mode = None
        elif tag == "div" and self._src and self._tgt:
            self.pairs.append(("".join(self._src), "".join(self._tgt)))
            self._src, self._tgt = [], []

    def handle_data(self, data):
        if self._mode == "src":
            self._src.append(data)
        elif self._mode == "tgt":
            self._tgt.append(data)


def extract_omniglot() -> tuple[list, str]:
    url = "https://omniglot.com/language/phrases/shona.php"
    try:
        page = fetch_text(url)
    except Exception as e:
        return [], f"ERR ({e})"
    tp = TableParser()
    tp.feed(page)
    pairs = []
    for row in tp.rows:
        if len(row) < 2:
            continue
        en_raw = clean_phrase_cell(row[0].replace("\n", " "))
        # Часто в Omniglot несколько вариантов на шона разделены <br>
        for variant in row[1].split("\n"):
            sn_clean = clean_phrase_cell(variant)
            if valid_web_pair(en_raw, sn_clean):
                pairs.append((en_raw, sn_clean, "web_omniglot"))
    return pairs, f"OK ({len(pairs)} пар)"


def extract_ilanguages() -> tuple[list, str]:
    pages = [
        "https://ilanguages.org/shona_phrases.php",
        "https://ilanguages.org/shona_vocabulary.php",
        "https://ilanguages.org/shona_grammar.php",
    ]
    pairs = []
    notes = []
    for url in pages:
        try:
            page = fetch_text(url)
        except Exception as e:
            notes.append(f"{url.split('/')[-1]}: ERR({e})")
            continue
        p = ILanguagesParser()
        p.feed(page)
        n_before = len(pairs)
        for en_raw, sn_raw in p.pairs:
            en, sn = clean_phrase_cell(en_raw), clean_phrase_cell(sn_raw)
            if valid_web_pair(en, sn):
                pairs.append((en, sn, "web_ilanguages"))
        notes.append(f"{url.split('/')[-1]}: {len(pairs) - n_before}")
    return pairs, f"OK ({len(pairs)} пар; {', '.join(notes)})"


def extract_learn101() -> tuple[list, str]:
    base = "https://learn101.org/"
    subpages = [
        "shona_phrases.php",
        "shona_vocabulary.php",
        "shona_nouns.php",
        "shona_adjectives.php",
        "shona_verbs.php",
        "shona_adverbs.php",
        "shona_pronouns.php",
        "shona_prepositions.php",
        "shona_questions.php",
        "shona_negation.php",
    ]
    pairs = []
    ok_pages = 0
    for sp in subpages:
        try:
            page = fetch_text(base + sp)
        except Exception:
            continue
        ok_pages += 1
        tp = TableParser()
        tp.feed(page)
        for row in tp.rows:
            if len(row) != 2:
                continue
            en = clean_phrase_cell(row[0].replace("\n", " "))
            sn = clean_phrase_cell(row[1].replace("\n", " "))
            # Learn101 иногда в таблицах даёт переводы без двоеточий
            en = en.rstrip(":")
            sn = sn.rstrip(":")
            if valid_web_pair(en, sn):
                pairs.append((en, sn, "web_learn101"))
    return pairs, f"OK ({len(pairs)} пар с {ok_pages} стр.)"


def extract_wikivoyage() -> tuple[list, str]:
    api = (
        "https://en.wikivoyage.org/w/api.php?"
        "action=parse&page=Shona_phrasebook&prop=wikitext&format=json"
    )
    try:
        data = json.loads(fetch_text(api))
        wikitext = data["parse"]["wikitext"]["*"]
    except Exception as e:
        return [], f"ERR ({e})"

    pairs = []
    for line in wikitext.splitlines():
        line = line.strip()
        if not line.startswith(";") or ":" not in line:
            continue
        body = line[1:].strip()
        en_part, sn_part = body.split(":", 1)
        # Убираем вики-разметку [[a|b]] -> b, ''italic'' -> italic
        for_clean = lambda s: re.sub(
            r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]",
            r"\1",
            re.sub(r"'{2,}", "", s),
        )
        en = clean_phrase_cell(for_clean(en_part))
        sn_raw = for_clean(sn_part)
        # В Wikivoyage после фразы часто идёт произношение в скобках: "Mhoro. (m-HOH-roh)"
        sn_raw = re.sub(r"\([^)]*\)", "", sn_raw)
        sn = clean_phrase_cell(sn_raw)
        if valid_web_pair(en, sn):
            pairs.append((en, sn, "web_wikivoyage"))
    return pairs, f"OK ({len(pairs)} пар)"


def audit_pdf(path: Path) -> dict:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    n_pages = len(reader.pages)
    texts = []
    total_chars = 0
    alpha_chars = 0
    for page in reader.pages:
        t = page.extract_text() or ""
        texts.append(t)
        total_chars += len(t)
        alpha_chars += sum(1 for ch in t if ch.isalpha())
    avg_chars = total_chars / max(1, n_pages)
    alpha_share = alpha_chars / max(1, total_chars)
    # Проверяем долю «странных» не-ASCII/символьных знаков (признак битого OCR)
    weird_chars = sum(
        1 for t in texts for ch in t
        if not (ch.isalnum() or ch.isspace() or ch in ".,;:?!'\"-()[]/&$%+=*@#")
        and not (0x00C0 <= ord(ch) <= 0x024F)
        and not (0x0300 <= ord(ch) <= 0x036F)
    )
    weird_share = weird_chars / max(1, total_chars)
    is_text = avg_chars >= 80 and alpha_share >= 0.45 and weird_share < 0.08
    return {
        "pages": n_pages,
        "total_chars": total_chars,
        "avg_chars": avg_chars,
        "alpha_share": alpha_share,
        "weird_share": weird_share,
        "status": "TEXT_LAYER" if is_text else "SCANNED_IMAGE",
        "texts": texts,
    }


def score_lang_en_vs_sn(s: str) -> str:
    """Грубо отличает английскую фразу от шона для двуколоночных учебников."""
    toks = [w.lower() for w in re.findall(r"[A-Za-z']+", s)]
    if not toks:
        return "unk"
    en_hits = sum(1 for w in toks if w in EN_STOP)
    sn_hits = sum(1 for w in toks if any(w.startswith(p) for p in SN_HINTS))
    if en_hits >= 1 and en_hits > sn_hits:
        return "en"
    if sn_hits >= 1 and sn_hits > en_hits:
        return "sn"
    # Характерные шонские сочетания букв (zv, sv, dz, ts, ng, ny, kw, mw, rw, vh, ch)
    sn_digraphs = len(re.findall(r"(?:zv|sv|dz|ts|ny|kw|mw|rw|vh|ngw|mbw|nd|mh)", s.lower()))
    if sn_digraphs >= 2 and en_hits == 0:
        return "sn"
    return "unk"


def extract_textbook_pairs(pages_text: list[str], source_name: str) -> list:
    """Осторожно извлекает двуколоночные пары English <-> Shona из учебников с текстовым слоем."""
    pairs = []
    # Ищем строки вида "Shona phrase    English translation" или наоборот (разделитель >= 3 пробелов)
    col_re = re.compile(r"^([^\t]{8,140}?)(?:\t+|\s{3,})([^\t]{8,140})$")
    for page in pages_text:
        for raw_line in page.splitlines():
            line = strip_tone_diacritics(raw_line).strip()
            if not line or len(line) < 20 or len(line) > 260:
                continue
            # Отсекаем строки оглавления с точками ".... 42" или номерами страниц
            if "...." in line or re.search(r"\.{3,}\s*\d+$", line):
                continue
            m = col_re.match(line)
            if not m:
                continue
            left = normalize(m.group(1)).strip(" -•·0123456789.)(")
            right = normalize(m.group(2)).strip(" -•·0123456789.)(")
            if len(left) < 10 or len(right) < 10:
                continue
            if not (looks_like(ENG, left) and looks_like(ENG, right)):
                continue
            if not good_pair(left, right, min_chars=10, max_chars=220, max_ratio=2.4):
                continue
            l_lang = score_lang_en_vs_sn(left)
            r_lang = score_lang_en_vs_sn(right)
            if l_lang == "en" and r_lang == "sn":
                pairs.append((left, right, source_name))
            elif l_lang == "sn" and r_lang == "en":
                pairs.append((right, left, source_name))
    return pairs


def extract_constitution_sections(pages_text: list[str]) -> dict[str, str]:
    """Извлекает нумерованные статьи/подпункты Конституции Зимбабве по номеру раздела."""
    full = "\n".join(pages_text)
    full = strip_tone_diacritics(full)
    # Ищем заголовки разделов вида "\n3. Founding values..." или "\n48. Right to life"
    # Внутри раздела берём нумерованные пункты (1) ... (2) ...
    sections = {}
    cur_sec = None
    cur_sub = None
    buf = []

    def flush():
        if cur_sec is not None and buf:
            txt = normalize(" ".join(buf))
            if 25 <= len(txt) <= 360:
                key = f"{cur_sec}.{cur_sub}" if cur_sub else cur_sec
                sections.setdefault(key, txt)

    sec_re = re.compile(r"^(\d{1,3})\s+[A-Z]")
    sub_re = re.compile(r"^\((\d{1,2})\)\s+(.*)$")
    for raw in full.splitlines():
        ln = raw.strip()
        if not ln or re.fullmatch(r"\d{1,3}", ln):
            continue
        ms = sec_re.match(ln)
        if ms and int(ms.group(1)) <= 345:
            flush()
            cur_sec = ms.group(1)
            cur_sub = None
            buf = []
            continue
        msub = sub_re.match(ln)
        if cur_sec is not None and msub:
            flush()
            cur_sub = msub.group(1)
            buf = [msub.group(2)]
            continue
        if cur_sec is not None and cur_sub is not None:
            if ln.startswith(("(", "CHAPTER", "PART ", "CHITSAUKO", "CHIKAMU")):
                flush()
                cur_sub = None
                buf = []
            else:
                buf.append(ln)
    flush()
    return sections


def main():
    report = []
    report.append("=== ОТЧЁТ ИЗВЛЕЧЕНИЯ ВЕБ-РАЗГОВОРНИКОВ И PDF ===\n")

    # 1. Веб-разговорники
    web_all = []
    report.append("--- 1. Веб-разговорники ---")
    for name, fn in [
        ("Omniglot", extract_omniglot),
        ("iLanguages", extract_ilanguages),
        ("Learn101", extract_learn101),
        ("Wikivoyage", extract_wikivoyage),
    ]:
        rows, status = fn()
        report.append(f"  {name:14s}: {status}")
        web_all.extend(rows)

    # Дедупликация веб-пар
    seen = set()
    web_dedup = []
    for en, sn, src in web_all:
        k = (en.lower(), sn.lower())
        if k not in seen:
            seen.add(k)
            web_dedup.append((en, sn, src))
    web_out = RAW / "web" / "phrasebooks.eng-sna.tsv"
    if web_dedup:
        write_tsv(web_out, web_dedup)
    report.append(f"  ИТОГО уникальных веб-пар: {len(web_dedup)} → {web_out}")
    if web_dedup:
        report.append("  Примеры веб-пар:")
        rnd = random.Random(42)
        for en, sn, src in rnd.sample(web_dedup, min(5, len(web_dedup))):
            report.append(f"    [{src}] {en}  ||  {sn}")

    # 2. PDF-файлы
    report.append("\n--- 2. Аудит и извлечение из PDF ---")
    try:
        import pypdf  # noqa: F401
        has_pypdf = True
    except ImportError:
        has_pypdf = False
        report.append("  pypdf не установлен — шаг аудита PDF пропущен.")

    pdf_dir = RAW / "pdfs"
    if has_pypdf and pdf_dir.is_dir():
        audits = {}
        for fname in [
            "fsi_shona_basic_course.pdf",
            "fivaz_ratzlaff_shona_lessons.pdf",
            "constitution_zimbabwe_en.pdf",
            "constitution_zimbabwe_sn.pdf",
        ]:
            p = pdf_dir / fname
            if not p.exists():
                report.append(f"  {fname}: файл не найден")
                continue
            try:
                info = audit_pdf(p)
                audits[fname] = info
                report.append(
                    f"  {fname}: {info['status']} | стр={info['pages']} | "
                    f"симв={info['total_chars']} (ср. {info['avg_chars']:.0f}/стр) | "
                    f"буквы={info['alpha_share']:.2f} | странные={info['weird_share']:.3f}"
                )
            except Exception as e:
                report.append(f"  {fname}: ERR ({e})")

        # Извлечение из учебников (только если чистый TEXT_LAYER!)
        tb_rows = []
        for fname, src_tag in [
            ("fsi_shona_basic_course.pdf", "pdf_fsi"),
            ("fivaz_ratzlaff_shona_lessons.pdf", "pdf_fivaz"),
        ]:
            info = audits.get(fname)
            if not info:
                continue
            if info["status"] != "TEXT_LAYER":
                report.append(f"  {fname}: пропущен (скан / нет чистого текстового слоя — мусор не пишем)")
                continue
            extracted = extract_textbook_pairs(info["texts"], src_tag)
            report.append(f"  {fname}: извлечено чистых двуколоночных пар = {len(extracted)}")
            tb_rows.extend(extracted)

        tb_seen = set()
        tb_dedup = []
        for en, sn, src in tb_rows:
            k = (en.lower(), sn.lower())
            if k not in tb_seen:
                tb_seen.add(k)
                tb_dedup.append((en, sn, src))
        tb_out = pdf_dir / "textbooks.eng-sna.tsv"
        if tb_dedup:
            write_tsv(tb_out, tb_dedup)
            report.append(f"  ИТОГО пар из учебников: {len(tb_dedup)} → {tb_out}")
            rnd = random.Random(42)
            for en, sn, src in rnd.sample(tb_dedup, min(5, len(tb_dedup))):
                report.append(f"    [{src}] {en}  ||  {sn}")
        else:
            if tb_out.exists():
                tb_out.unlink()
            report.append("  Пар из учебников не сохранено (требуется чистый OCR или разбор колонок).")

        # Извлечение параллельных пунктов Конституции Зимбабве 2013
        c_en = audits.get("constitution_zimbabwe_en.pdf")
        c_sn = audits.get("constitution_zimbabwe_sn.pdf")
        const_out = pdf_dir / "constitution.eng-sna.tsv"
        if c_en and c_sn and c_en["status"] == "TEXT_LAYER" and c_sn["status"] == "TEXT_LAYER":
            sec_en = extract_constitution_sections(c_en["texts"])
            sec_sn = extract_constitution_sections(c_sn["texts"])
            common_keys = sorted(set(sec_en) & set(sec_sn))
            c_rows = []
            for k in common_keys:
                en, sn = sec_en[k], sec_sn[k]
                if good_pair(en, sn, min_chars=25, max_chars=360, max_ratio=2.2) and looks_like(ENG, en) and looks_like(SNA, sn):
                    c_rows.append((en, sn, "pdf_constitution"))
            if c_rows:
                write_tsv(const_out, c_rows)
                report.append(
                    f"  Конституция Зимбабве: секций EN={len(sec_en)}, SN={len(sec_sn)}, "
                    f"совпало чистых пар={len(c_rows)} → {const_out}"
                )
                rnd = random.Random(42)
                for en, sn, src in rnd.sample(c_rows, min(5, len(c_rows))):
                    report.append(f"    [{src}] {en[:110]}  ||  {sn[:110]}")
            else:
                if const_out.exists():
                    const_out.unlink()
                report.append(f"  Конституция Зимбабве: секций EN={len(sec_en)}, SN={len(sec_sn)}, чистых совпадений 0.")
        else:
            if const_out.exists():
                const_out.unlink()
            report.append("  Конституция Зимбабве: один из PDF без текстового слоя, пропущено.")

    report_text = "\n".join(report) + "\n"
    CLEAN.mkdir(parents=True, exist_ok=True)
    rep_path = CLEAN / "extraction_report.txt"
    rep_path.write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"Отчёт сохранён в {rep_path}")


if __name__ == "__main__":
    main()
