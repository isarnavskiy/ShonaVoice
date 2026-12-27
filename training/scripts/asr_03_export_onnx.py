"""Запекание дообученного Shona-адаптера в ~11 МБ sna-v2.onnx и прод-проверка в ONNX Runtime 1.22.0.

Запускается в окружении ~/venvs/export (onnx + onnxruntime==1.22.0, без PyTorch GPU).

Принцип работы:
  - Берёт OpenVoiceOS/mms-1b-all-onnx/model.int8.onnx (2.05 МБ), который ссылается на
    model.int8.onnx_data (1 004 264 448 байт, SHA-256 8dc635552abf... — побайтово идентичный
    встроенному в APK ShonaVoice!).
  - Удаляет 290 входов адаптера из graph.input (оставляя ТОЛЬКО input_values и input_lengths)
    и добавляет 290 обученных float32-тензоров из adapter.sna.npz как inline-инициализаторы.
  - Сохраняет sna-v2.onnx (~11 МБ) без переквантования и без изменения 1.00 ГБ model.int8.onnx_data.
  - Проверяет совместимость с ORT 1.22.0, точность формы/LogSoftmax и прогоняет сравнение
    sna-base.onnx vs sna-v2.onnx точным портом продакшн-пайплайна Android v1.12.1
    (HPF 100 Гц + CtcDecoder.kt + sna.json + SpeechFilter.fixShona).

Запуск:
  ~/venvs/export/bin/python scripts/asr_03_export_onnx.py --work-dir /mnt/e/shona-asr
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import progress_bar  # noqa: E402

SAMPLE_RATE = 16000
RECEPTIVE_FIELD = 400
STRIDE = 320
SINGLE_WINDOW_SAMPLES = 12 * SAMPLE_RATE
CORE_FRAMES = 500
CONTEXT_FRAMES = 48
NEG_INF = float("-inf")

OVOS_FILES = {
    "model.int8.onnx": (
        "https://huggingface.co/OpenVoiceOS/mms-1b-all-onnx/resolve/main/model.int8.onnx",
        2_046_421,
        "81b6b407181bdac758ff4c80051dc8bff622a2a3ce91658512542d6b64239d17",
    ),
    "model.int8.onnx_data": (
        "https://huggingface.co/OpenVoiceOS/mms-1b-all-onnx/resolve/main/model.int8.onnx_data",
        1_004_264_448,
        "8dc635552abf596fe4f2e287187b3ea856a7b6508f03530706f0ebb372b06e04",
    ),
    "sna-base.npz": (
        "https://huggingface.co/OpenVoiceOS/mms-1b-all-onnx/resolve/main/adapters/sna.npz",
        9_036_138,
        "f2e4e24ce2acd02b7bbbd0fc5a1b10156734a7d73a143a6119145c3acb525d72",
    ),
}

# 1-в-1 словарь facebook/mms-1b-all vocab["sna"] / OpenVoiceOS vocabs/sna.txt / asr/sna.tokens.json
MMS_SNA_SYMBOLS = [
    "<blk>", "<s>", "</s>", "<unk>", "a", " ", "i", "n", "e", "u",
    "k", "r", "o", "m", "v", "z", "h", "t", "s", "d",
    "w", "y", "g", "p", "c", "b", "f", "l", "j", "0",
    "1", "2", "9", "5", "4", "3", "8", "6", "-", ".",
    "7", "x", ",", "'", "q", ":", "/", "$", "?", ";",
    "%", "ü", "°", '"', "!", "&", "ç", "á", "[", "]",
    "_", "ã", "ú", "é", "ʼ",
]
MMS_SNA_BLANK_ID = 0
MMS_SNA_SKIP_IDS = {0, 1, 2, 3}
SHONA_ALPHABET = set("abcdefghijklmnopqrstuvwxyz0123456789-'’")


# ---------------------------------------------------------------------------
# Точный порт SpeechFilter.fixShona из app/src/main/java/dev/nikita/voice/SpeechFilter.kt (v1.15.0)
# ---------------------------------------------------------------------------

_SHONA_PREFIXES = (
    "zveku|dzeku|neku|paku|veku|weku|yeku|cheku|reku|seku|"
    "zvemu|dzemu|nemu|pamu|vemu|wemu|yemu|chemu|remu|"
    "zvekwa|dzekwa|nekwa|vekwa|wekwa|yekwa|chekwa|rekwa|"
    "zvoku|dzoku|noku|voku|woku|yoku|choku|roku|"
    "zvomu|dzomu|nomu|vomu|zvokwa|dzokwa|nokwa|vokwa|"
    "kuku|kwa|ku|mu|pa|ne|na|va|ve|we|ye|che|ze|re|se|zve|dze"
)

_SHONA_PROPER_NOUNS = {
    "harare": "Harare",
    "rusape": "Rusape",
    "kadoma": "Kadoma",
    "chakari": "Chakari",
    "chikwaka": "Chikwaka",
    "bulawayo": "Bulawayo",
    "mutare": "Mutare",
    "gweru": "Gweru",
    "kwekwe": "Kwekwe",
    "masvingo": "Masvingo",
    "chinhoyi": "Chinhoyi",
    "chitungwiza": "Chitungwiza",
    "marondera": "Marondera",
    "bindura": "Bindura",
    "hwange": "Hwange",
    "kariba": "Kariba",
    "zvishavane": "Zvishavane",
    "chegutu": "Chegutu",
    "shurugwi": "Shurugwi",
    "norton": "Norton",
    "gokwe": "Gokwe",
    "beitbridge": "Beitbridge",
    "karoi": "Karoi",
    "chipinge": "Chipinge",
    "nyanga": "Nyanga",
    "chiredzi": "Chiredzi",
    "epworth": "Epworth",
    "chivhu": "Chivhu",
    "murewa": "Murewa",
    "mutoko": "Mutoko",
    "mvuma": "Mvuma",
    "mvurwi": "Mvurwi",
    "shamva": "Shamva",
    "glendale": "Glendale",
    "mazowe": "Mazowe",
    "banket": "Banket",
    "gutu": "Gutu",
    "bikita": "Bikita",
    "zaka": "Zaka",
    "mwenezi": "Mwenezi",
    "rutenga": "Rutenga",
    "esigodini": "Esigodini",
    "filabusi": "Filabusi",
    "gwanda": "Gwanda",
    "plumtree": "Plumtree",
    "lupane": "Lupane",
    "chimanimani": "Chimanimani",
    "mbare": "Mbare",
    "highfield": "Highfield",
    "dzivarasekwa": "Dzivarasekwa",
    "borrowdale": "Borrowdale",
    "avondale": "Avondale",
    "mufakose": "Mufakose",
    "mabvuku": "Mabvuku",
    "hatcliffe": "Hatcliffe",
    "seke": "Seke",
    "zengesa": "Zengesa",
    "parirenyatwa": "Parirenyatwa",
    "mpilo": "Mpilo",
    "mashonaland": "Mashonaland",
    "matabeleland": "Matabeleland",
    "manicaland": "Manicaland",
    "midlands": "Midlands",
    "zimbabwe": "Zimbabwe",
    "russia": "Russia",
    "rashiya": "Russia",
    "moscow": "Moscow",
    "moskva": "Moscow",
    "petersburg": "Petersburg",
    "ukraine": "Ukraine",
    "belarus": "Belarus",
    "kazakhstan": "Kazakhstan",
    "africa": "Africa",
    "afrika": "Africa",
    "zambia": "Zambia",
    "mozambique": "Mozambique",
    "botswana": "Botswana",
    "malawi": "Malawi",
    "namibia": "Namibia",
    "kenya": "Kenya",
    "tanzania": "Tanzania",
    "uganda": "Uganda",
    "ethiopia": "Ethiopia",
    "nigeria": "Nigeria",
    "ghana": "Ghana",
    "angola": "Angola",
    "lesotho": "Lesotho",
    "eswatini": "Eswatini",
    "swaziland": "Swaziland",
    "congo": "Congo",
    "rwanda": "Rwanda",
    "burundi": "Burundi",
    "somalia": "Somalia",
    "sudan": "Sudan",
    "egypt": "Egypt",
    "china": "China",
    "india": "India",
    "japan": "Japan",
    "germany": "Germany",
    "france": "France",
    "britain": "Britain",
    "england": "England",
    "america": "America",
    "canada": "Canada",
    "australia": "Australia",
    "brazil": "Brazil",
    "london": "London",
    "dubai": "Dubai",
    "johannesburg": "Johannesburg",
    "pretoria": "Pretoria",
    "opc": "OPC",
    "zrp": "ZRP",
    "zdf": "ZDF",
    "zinara": "ZINARA",
    "zesa": "ZESA",
    "zimra": "ZIMRA",
    "zimsec": "ZIMSEC",
    "zupco": "ZUPCO",
    "econet": "Econet",
    "netone": "NetOne",
    "telecel": "Telecel",
    "ecocash": "EcoCash",
    "innbucks": "InnBucks",
    "nssa": "NSSA",
    "zacc": "ZACC",
    "zbc": "ZBC",
    "whatsapp": "WhatsApp",
}

_LETTER_START = r"(?<![A-Za-zА-Яа-яЁё])"
_LETTER_END = r"(?![A-Za-zА-Яа-яЁё])"
_LETTER_DIGIT_SPLIT = re.compile(r"(?<=[A-Za-z])(?=\d)")
_DIGIT_LETTER_SPLIT = re.compile(r"(?<=\d)(?=[A-Za-z])(?!st\b|nd\b|rd\b|th\b)", re.IGNORECASE)
_GRAD_BEFORE_NUMBER = re.compile(
    rf"{_LETTER_START}grad(?=\s+(?:\d|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve){_LETTER_END})",
    re.IGNORECASE,
)
_GREAT_IN_SCHOOL_GRADE = re.compile(
    rf"{_LETTER_START}(kusvika|from|ndabva|kubva)\s+great(?=\s+(?:[1-7]|one|two|three|four|five|six|seven){_LETTER_END})",
    re.IGNORECASE,
)
_BROKEN_TEN_BEFORE_UNIT = re.compile(
    rf"{_LETTER_START}(?:t\s+0|1\s+e\s+0)(?=\s+(?:km|kilometres?|kilometers?|komita|kilomita|metres?|meters?){_LETTER_END})",
    re.IGNORECASE,
)
_KM_AFTER_DIGIT = re.compile(rf"(?<!\d)(\d+)\s+(?:komita|kilomita){_LETTER_END}", re.IGNORECASE)
_OMNI_TWO = re.compile(rf"(?<![A-Za-zА-Яа-яЁё0-9])2\s+wo{_LETTER_END}", re.IGNORECASE)
_OMNI_FIVE = re.compile(rf"(?<![A-Za-zА-Яа-яЁё0-9])5\s+ive{_LETTER_END}", re.IGNORECASE)
_OMNI_OPIC = re.compile(rf"{_LETTER_START}(zveku|neku|ku|mu|pa)?opic{_LETTER_END}", re.IGNORECASE)
_OMNI_RASIA = re.compile(rf"{_LETTER_START}(zveku|neku|ku|mu|pa)?rasia{_LETTER_END}", re.IGNORECASE)
_OMNI_MO_PLACE = re.compile(rf"{_LETTER_START}mo(harare|rusape|kadoma|zimbabwe){_LETTER_END}", re.IGNORECASE)
_OMNI_KUKO_PLACE = re.compile(rf"{_LETTER_START}kuko(harare|rusape|kadoma|opc){_LETTER_END}", re.IGNORECASE)
_NDOBVA_PREF = re.compile(rf"{_LETTER_START}(?:ndopva|ndopfa|nopva|dopva)(?=[a-z]{{4,}}|{_LETTER_END})", re.IGNORECASE)
_BAKERY_PHON = re.compile(rf"{_LETTER_START}(zveku|neku|ku|mu|pa)?(?:bekari|bhekari){_LETTER_END}", re.IGNORECASE)
_BOARDING_SCHOOL = re.compile(rf"{_LETTER_START}(?:boading|bodin)\s+(?:school|schuol){_LETTER_END}", re.IGNORECASE)
_BOARDING_ONLY = re.compile(rf"{_LETTER_START}boading{_LETTER_END}", re.IGNORECASE)
_KILOMETRES_PHON = re.compile(rf"{_LETTER_START}(?:kilomiters|kilomitas|kilomites){_LETTER_END}", re.IGNORECASE)
_DIFFERENTI_PHON = re.compile(rf"{_LETTER_START}differenti{_LETTER_END}", re.IGNORECASE)
_KWARISAPE_PHON = re.compile(rf"{_LETTER_START}kwarisap[ei]{_LETTER_END}", re.IGNORECASE)
_MAKUSENISENI_PHON = re.compile(rf"{_LETTER_START}makuseniseni{_LETTER_END}", re.IGNORECASE)
_BHURURU_PHON = re.compile(rf"{_LETTER_START}bhuru\s+rwangu{_LETTER_END}", re.IGNORECASE)
_MONTHS_PHON = re.compile(
    rf"{_LETTER_START}(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:monsi|mons|monz|manzi|manz){_LETTER_END}",
    re.IGNORECASE,
)
_MULTI_SPACE = re.compile(r" {2,}")
_LOCATIVE_CHAKARI_RE = re.compile(rf"{_LETTER_START}(zveku|neku|ku|mu|pa)chakare{_LETTER_END}", re.IGNORECASE)
_SHONGLISH_PROCLITIC_RE = re.compile(
    rf"{_LETTER_START}(zveku|neku|ku|mu|pa|ne|na|zve|dze|ve|we|ye|che|re)("
    r"life|school|grade|boarding|company|bakery|hospital|clinic|office|bank|shop|store|market|"
    r"hotel|restaurant|station|airport|border|church|business|meeting|manager|director|doctor|"
    r"teacher|student|engineer|mechanic|police|army|military|academy|college|university|factory|"
    r"government|president|minister|project|contract|phone|whatsapp|internet|network|battery|"
    r"charger|ticket|passport|visa|document|documents|family|brother|sister|problem|problems|"
    r"different|perfect|months|years|kilometres|kilometers|minutes|hours|dollars|money|number|"
    r"paper|water|bread|sugar|village|town|city|country|house|home|room|road|street|bridge|truck"
    rf"){_LETTER_END}",
    re.IGNORECASE,
)
_SHONA_PROPER_RE = re.compile(
    rf"{_LETTER_START}({_SHONA_PREFIXES})?("
    + "|".join(_SHONA_PROPER_NOUNS.keys())
    + rf"){_LETTER_END}",
    re.IGNORECASE,
)


_LEXICON_CACHE: tuple[dict[str, int], set[str]] | None = None
_FORBIDDEN_FIRST = {
    "ne", "na", "ku", "mu", "pa", "va", "wa", "ra", "za", "ka", "ta", "sa", "ha", "ma", "ya",
    "che", "kwe", "zve", "dze", "ve", "we", "ye", "re", "se", "kune", "zvino", "riri", "wachi",
    "dzino", "zvaka", "dzaka", "vaka", "taka", "ndaka", "aka", "kwa", "kwema", "muma", "pama",
    "kuma", "nezve", "mune", "zvine",
}
_INTRODUCERS = ("ndinonzi", "anonzi", "vanonzi", "kunonzi", "chinonzi", "zvinonzi", "munonzi")
_NUM_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten",
}


def load_shona_lexicon(path: Path | None = None) -> tuple[dict[str, int], set[str]]:
    """Загружает app/src/main/resources/asr_language/sna_words.tsv (зеркало ShonaLexicon.kt)."""
    global _LEXICON_CACHE
    if path is None and _LEXICON_CACHE is not None:
        return _LEXICON_CACHE
    candidates = [path] if path is not None else [
        SCRIPT_DIR.parents[1] / "app" / "src" / "main" / "resources" / "asr_language" / "sna_words.tsv",
        Path.cwd() / "ShonaVoice" / "app" / "src" / "main" / "resources" / "asr_language" / "sna_words.tsv",
        Path("/mnt/f/Projects/02 Личное/08 Переводчик Шона/app/src/main/resources/asr_language/sna_words.tsv"),
    ]
    freqs: dict[str, int] = {}
    english: set[str] = set()
    for p in candidates:
        if p and p.is_file():
            with p.open("r", encoding="utf-8") as fin:
                for line in fin:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 2 and parts[0]:
                        try:
                            f = int(parts[1])
                        except ValueError:
                            continue
                        if f > 0:
                            freqs[parts[0]] = f
                            if len(parts) >= 3 and parts[2] == "e":
                                english.add(parts[0])
            break
    if path is None:
        _LEXICON_CACHE = (freqs, english)
    return freqs, english


def split_word_shona(word: str, freqs: dict[str, int], english: set[str]) -> str:
    n = len(word)
    if n < 10 or not word.isascii() or not word.islower() or not word.isalpha():
        return word
    if not freqs or word in freqs:
        return word
    for intro in _INTRODUCERS:
        if word.startswith(intro) and n - len(intro) >= 4:
            return f"{intro} {word[len(intro):]}"
    best_sc = float("-inf")
    best_cut = -1
    for k in range(3, n - 1):
        left = word[:k]
        if left in _FORBIDDEN_FIRST:
            continue
        fl = freqs.get(left, 0)
        if fl < 150:
            continue
        right = word[k:]
        fr = freqs.get(right, 0)
        if right in english and len(right) >= 5 and fl >= 150 and len(left) >= 3:
            sc = math.log(fl) + math.log(max(1, fr)) + 4.0
        elif fl >= 200 and fr >= 200 and len(left) >= 4 and len(right) >= 3:
            sc = math.log(fl) + math.log(fr)
        elif fl >= 400 and len(left) >= 8 and right in ("na", "ne"):
            sc = math.log(fl) + 3.0
        else:
            continue
        if sc > best_sc:
            best_sc = sc
            best_cut = k
    return f"{word[:best_cut]} {word[best_cut:]}" if best_cut > 0 else word


def split_glued_shona(text: str) -> str:
    trimmed = text.strip()
    if not trimmed:
        return trimmed
    freqs, english = load_shona_lexicon()
    if not freqs:
        return trimmed
    return " ".join(split_word_shona(tok, freqs, english) for tok in trimmed.split())


def _apply_proper_nouns(text: str) -> str:
    def _repl(m: re.Match) -> str:
        raw_prefix = m.group(1) or ""
        prefix = raw_prefix[:2] if raw_prefix.lower() == "kuku" else raw_prefix
        stem = m.group(2).lower()
        return prefix + _SHONA_PROPER_NOUNS.get(stem, m.group(2))

    return _SHONA_PROPER_RE.sub(_repl, text)


def fix_shona(text: str, use_lexicon: bool = True, use_v18_phonetic: bool = True) -> str:
    """Точный порт SpeechFilter.fixShona() из Android-приложения ShonaVoice v1.18.0."""
    result = _LETTER_DIGIT_SPLIT.sub(" ", text)
    result = _DIGIT_LETTER_SPLIT.sub(" ", result)
    result = _OMNI_TWO.sub("two", result)
    result = _OMNI_FIVE.sub("five", result)
    result = _OMNI_OPIC.sub(lambda m: f"{m.group(1) or ''}OPC", result)
    result = _OMNI_RASIA.sub(lambda m: f"{m.group(1) or ''}Russia", result)
    result = _OMNI_MO_PLACE.sub(
        lambda m: f"mu{_SHONA_PROPER_NOUNS.get(m.group(1).lower(), m.group(1))}", result
    )
    result = _OMNI_KUKO_PLACE.sub(
        lambda m: f"ku{_SHONA_PROPER_NOUNS.get(m.group(1).lower(), m.group(1))}", result
    )
    result = _GRAD_BEFORE_NUMBER.sub("grade", result)
    result = _GREAT_IN_SCHOOL_GRADE.sub(lambda m: f"{m.group(1)} grade", result)
    result = _BROKEN_TEN_BEFORE_UNIT.sub("10", result)
    result = _KM_AFTER_DIGIT.sub(lambda m: f"{m.group(1)} km", result)
    if use_v18_phonetic:
        result = _NDOBVA_PREF.sub("ndobva ", result)
        result = _BAKERY_PHON.sub(lambda m: f"{m.group(1) + ' ' if m.group(1) else ''}bakery", result)
        result = _BOARDING_SCHOOL.sub("boarding school", result)
        result = _BOARDING_ONLY.sub("boarding", result)
        result = _KILOMETRES_PHON.sub("kilometres", result)
        result = _DIFFERENTI_PHON.sub("different", result)
        result = _KWARISAPE_PHON.sub("kwaRusape", result)
        result = _MAKUSENISENI_PHON.sub("makuseni-seni", result)
        result = _BHURURU_PHON.sub("bhururu wangu", result)
        result = _MONTHS_PHON.sub(lambda m: f"{m.group(1)} months", result)
        result = _MULTI_SPACE.sub(" ", result).strip()
    result = _LOCATIVE_CHAKARI_RE.sub(lambda m: f"{m.group(1)}Chakari", result)
    result = _SHONGLISH_PROCLITIC_RE.sub(
        lambda m: f"{m.group(1)} {'WhatsApp' if m.group(2).lower() == 'whatsapp' else m.group(2)}",
        result,
    )
    result = _apply_proper_nouns(result)
    if use_lexicon:
        result = split_glued_shona(result)
        result = _apply_proper_nouns(result)
    return result


def _norm_num(token: str) -> str:
    lw = "".join(c.lower() for c in token if c.isascii() and c.isalnum())
    return _NUM_WORDS.get(lw, lw)


def _lev_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return 1.0 - dp[m] / max(n, m)


def _word_score(token: str, freqs: dict[str, int]) -> float:
    lw = "".join(c.lower() for c in token if c.isascii() and c.isalnum())
    if not lw:
        return -10.0
    if lw.isdigit():
        return 7.5
    f = freqs.get(lw, 0)
    if f > 0:
        return math.log(f + 1.0) + 3.0
    if any(c.isupper() for c in token):
        return 7.0
    return -1.5


def _prefer_form(a: str, b: str) -> str:
    if a.isalpha() != b.isalpha() and _norm_num(a) == _norm_num(b):
        return a if a.isalpha() else b
    au = sum(1 for c in a if c.isupper())
    bu = sum(1 for c in b if c.isupper())
    if au != bu:
        return a if au > bu else b
    return a


def _align_to_backbone(base: list[str], other: list[str]):
    n, m = len(base), len(other)
    indel = 0.85
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i * indel; bt[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j * indel; bt[0][j] = 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = dp[i - 1][j - 1] + (1.0 - _lev_sim(_norm_num(base[i - 1]), _norm_num(other[j - 1])))
            op = 0
            if dp[i - 1][j] + indel < best:
                best = dp[i - 1][j] + indel; op = 1
            if dp[i][j - 1] + indel < best:
                best = dp[i][j - 1] + indel; op = 2
            dp[i][j] = best; bt[i][j] = op
    matched = [None] * n
    insertions = [[] for _ in range(n + 1)]
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == 0:
            matched[i - 1] = other[j - 1]; i -= 1; j -= 1
        elif op == 1:
            i -= 1
        else:
            insertions[i].append(other[j - 1]); j -= 1
    for lst in insertions:
        lst.reverse()
    return matched, insertions


def _append_nodup(out: list[str], tok: str):
    if out and _norm_num(out[-1]) == _norm_num(tok):
        return
    out.append(tok)


def _rover_two(w1: list[str], w2: list[str], freqs: dict[str, int]) -> str:
    matched, insertions = _align_to_backbone(w1, w2)
    out: list[str] = []
    for i in range(len(w1) + 1):
        for ins in insertions[i]:
            if len(ins) >= 2 and _word_score(ins, freqs) >= 4.0:
                _append_nodup(out, ins)
        if i < len(w1):
            a, b = w1[i], matched[i]
            if b is not None:
                chosen = _prefer_form(a, b) if _norm_num(a) == _norm_num(b) else (
                    a if _word_score(a, freqs) >= _word_score(b, freqs) else b
                )
                _append_nodup(out, chosen)
            elif len(a) >= 2 and _word_score(a, freqs) >= 4.0:
                _append_nodup(out, a)
    return " ".join(out)


def rover_fuse(hypotheses: list[str]) -> str:
    """Точный порт AsrRover.fuse() для шона (2 или 3 прогона OmniASR)."""
    clean = [h.strip() for h in hypotheses if h and h.strip()]
    if not clean:
        return ""
    if len(clean) == 1:
        return clean[0]
    toks = [h.split() for h in clean if h.split()]
    if len(toks) <= 1:
        return " ".join(toks[0]) if toks else ""
    freqs, _ = load_shona_lexicon()
    if len(toks) == 2:
        return _rover_two(toks[0], toks[1], freqs)
    hyps = toks[:3]
    med_len = sorted(len(h) for h in hyps)[len(hyps) // 2]
    base_idx = max(
        range(len(hyps)),
        key=lambda idx: sum(_word_score(t, freqs) for t in hyps[idx]) / max(1, len(hyps[idx])) - abs(len(hyps[idx]) - med_len) * 0.15,
    )
    base = hyps[base_idx]
    aligns = [_align_to_backbone(base, hyps[k]) for k in range(len(hyps)) if k != base_idx]
    out: list[str] = []
    for i in range(len(base) + 1):
        gaps = [ins[i] for _, ins in aligns if ins[i]]
        if len(gaps) >= 2:
            for tok in _rover_two(gaps[0], gaps[1], freqs).split():
                _append_nodup(out, tok)
        if i < len(base):
            votes = [base[i]] + [m[i] for m, _ in aligns if m[i] is not None]
            if len(votes) >= 2:
                groups: dict[str, list[str]] = {}
                for v in votes:
                    groups.setdefault(_norm_num(v), []).append(v)
                maj = max(groups.values(), key=len)
                if len(maj) >= 2:
                    chosen = maj[0]
                    for x in maj[1:]:
                        chosen = _prefer_form(chosen, x)
                else:
                    chosen = max(votes, key=lambda v: _word_score(v, freqs))
                _append_nodup(out, chosen)
            elif _word_score(base[i], freqs) >= 7.0:
                _append_nodup(out, base[i])
    return " ".join(out)


def dedupe_overlap(previous: str, current: str) -> str:
    """Точный порт SpeechFilter.dedupeOverlap()."""
    pw = previous.strip().split()
    cw = current.strip().split()
    if not pw or len(cw) <= 1:
        return current.strip()
    max_k = min(3, len(pw), len(cw) - 1)
    for k in range(max_k, 0, -1):
        ok = True
        for j in range(k):
            a = "".join(c.lower() for c in pw[len(pw) - k + j] if c.isalnum())
            b = "".join(c.lower() for c in cw[j] if c.isalnum())
            if not a or not b:
                ok = False; break
            if a != b and not (len(a) >= 4 and len(b) >= 4 and _lev_sim(a, b) >= 0.80):
                ok = False; break
        if ok:
            return " ".join(cw[k:])
    return current.strip()


def rumble_ratio(audio: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    """Точный порт SpeechTrim.rumbleRatio() — доля энергии ниже 100 Гц."""
    x = np.asarray(audio, dtype=np.float64)
    if x.size < 64:
        return 0.0
    x = x - float(np.mean(x))
    tot = float(np.mean(x * x))
    if tot < 1e-10:
        return 0.0
    try:
        from scipy.signal import butter, lfilter

        b, a = butter(2, 100.0, btype="highpass", fs=sr)
        y = lfilter(b, a, x)
        hp_e = float(np.mean(y * y))
        return max(0.0, min(1.0, 1.0 - hp_e / tot))
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Точный порт CtcDecoder.kt и SpeechTrim.highPass100Hz
# ---------------------------------------------------------------------------

def highpass_100hz(audio: np.ndarray, sr: int = SAMPLE_RATE, cutoff_hz: float = 100.0) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32)
    if x.size < 64:
        return x
    x = x - float(np.mean(x))
    try:
        from scipy.signal import butter, sosfiltfilt

        sos = butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")
        x = sosfiltfilt(sos, x).astype(np.float32)
    except Exception:
        pass
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1e-6:
        gain = min(0.95 / peak, 6.0)
        x = np.clip(x * gain, -0.98, 0.98).astype(np.float32)
    return x


def _log_add(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    larger = a if a >= b else b
    smaller = b if a >= b else a
    return larger + math.log1p(math.exp(smaller - larger))


class CharacterPrior:
    """Точный порт CtcDecoder.CharacterPrior из CtcDecoder.kt."""

    def __init__(self, json_path: Path):
        self.counts: dict[str, int] = json.loads(json_path.read_text(encoding="utf-8"))
        self.denominator = 1.0 + sum(v + 1 for k, v in self.counts.items() if len(k) == 1)
        self._cache: dict[str, float] = {}

    def score(self, context: str) -> float:
        cached = self._cache.get(context)
        if cached is not None:
            return cached
        prob = (self.counts.get(context[-1:], 0) + 1) / self.denominator
        for length in range(2, len(context) + 1):
            gram = context[-length:]
            prefix_count = self.counts.get(gram[:-1], 0)
            if prefix_count > 0:
                prob = (self.counts.get(gram, 0) + 12.0 * prob) / (prefix_count + 12.0)
        val = math.log(prob) + 2.0
        self._cache[context] = val
        return val


def ctc_beam_decode(
    log_probs: np.ndarray,
    symbols: list[str] = MMS_SNA_SYMBOLS,
    blank_id: int = MMS_SNA_BLANK_ID,
    skip_ids: set[int] = MMS_SNA_SKIP_IDS,
    prior: CharacterPrior | None = None,
    weight: float = 0.4,
    beam_width: int = 8,
    top_k: int = 8,
    threshold_gap: float = 10.0,
) -> str:
    """Точный порт CtcDecoder.decodeAll из CtcDecoder.kt (v1.12.0+, с сохранением цифр 0–9)."""
    allowed = [all(ch == " " or ch in SHONA_ALPHABET for ch in s.lower()) for s in symbols]
    beams: dict[str, list[float]] = {"": [0.0, NEG_INF]}

    for t in range(log_probs.shape[0]):
        frame = log_probs[t]
        k = min(top_k, frame.shape[0])
        top_idx = np.argpartition(frame, -k)[-k:]
        top_idx = top_idx[np.argsort(frame[top_idx])[::-1]]
        thresh = float(frame[top_idx[0]]) - threshold_gap
        candidates = [
            int(i) for i in top_idx if int(i) not in skip_ids and allowed[int(i)] and float(frame[i]) >= thresh
        ]

        nxt: dict[str, list[float]] = {}
        blank_score = float(frame[blank_id])
        for prefix, (end_blank, end_char) in beams.items():
            total = _log_add(end_blank, end_char)
            same = nxt.get(prefix)
            if same is None:
                same = [NEG_INF, NEG_INF]
                nxt[prefix] = same
            same[0] = _log_add(same[0], total + blank_score)

            for idx in candidates:
                sym = symbols[idx]
                sym_score = float(frame[idx])
                base = total
                if prefix.endswith(sym):
                    same[1] = _log_add(same[1], end_char + sym_score)
                    base = end_blank
                if base == NEG_INF:
                    continue
                extended = prefix + sym
                sc = base + sym_score
                if prior is not None and weight > 0.0 and not (len(sym) == 1 and sym.isdigit()):
                    sc += weight * prior.score(("    " + extended)[-5:])
                dst = nxt.get(extended)
                if dst is None:
                    dst = [NEG_INF, NEG_INF]
                    nxt[extended] = dst
                dst[1] = _log_add(dst[1], sc)

        ranked = sorted(nxt.items(), key=lambda kv: _log_add(kv[1][0], kv[1][1]), reverse=True)[:beam_width]
        beams = dict(ranked)

    if not beams:
        return ""
    best = next(iter(beams.keys()))
    return re.sub(r" +", " ", best.strip())


def greedy_decode_logprobs(log_probs: np.ndarray, symbols: list[str] = MMS_SNA_SYMBOLS) -> str:
    ids = np.argmax(log_probs, axis=-1)
    out = []
    prev = -1
    for i in ids:
        idx = int(i)
        if idx != prev and idx not in MMS_SNA_SKIP_IDS and 0 <= idx < len(symbols):
            out.append(symbols[idx])
        prev = idx
    return re.sub(r" +", " ", "".join(out).strip())


# ---------------------------------------------------------------------------
# Метрики и утилиты
# ---------------------------------------------------------------------------

def normalize_for_wer(text: str) -> str:
    lower = unicodedata.normalize("NFC", (text or "").lower())
    cleaned = "".join(" " if unicodedata.category(c).startswith("P") else c for c in lower)
    return " ".join(cleaned.split())


def edit_distance(ref_seq, hyp_seq) -> int:
    row = list(range(len(hyp_seq) + 1))
    for i, r_tok in enumerate(ref_seq):
        prev = row
        row = [i + 1]
        for j, h_tok in enumerate(hyp_seq):
            row.append(min(prev[j] + (r_tok != h_tok), prev[j + 1] + 1, row[-1] + 1))
    return row[-1]


def compute_wer_cer(refs: list[str], hyps: list[str]) -> dict:
    w_err = w_tot = c_err = c_tot = 0
    for r, h in zip(refs, hyps):
        rn = normalize_for_wer(r)
        hn = normalize_for_wer(h)
        rw, hw = rn.split(), hn.split()
        w_tot += len(rw)
        w_err += edit_distance(rw, hw)
        c_tot += len(rn)
        c_err += edit_distance(rn, hn)
    return {
        "wer": round(100.0 * w_err / max(1, w_tot), 2),
        "cer": round(100.0 * c_err / max(1, c_tot), 2),
        "word_errors": w_err,
        "ref_words": w_tot,
        "char_errors": c_err,
        "ref_chars": c_tot,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download_verified(url: str, dest: Path, expected_bytes: int, expected_sha256: str):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size == expected_bytes:
        if sha256_file(dest) == expected_sha256:
            print(f"  ✓ {dest.name} проверен (SHA-256 ок)", flush=True)
            return
        dest.unlink(missing_ok=True)

    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 5):
        try:
            existing = part.stat().st_size if part.is_file() else 0
            headers = {"User-Agent": "ShonaVoice-ONNX-Export/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if status == 200 and existing > 0:
                    existing = 0
                    part.unlink(missing_ok=True)
                mode = "ab" if (status == 206 and existing > 0) else "wb"
                done = existing if mode == "ab" else 0
                last_t = time.monotonic()
                with part.open(mode) as fout:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        fout.write(chunk)
                        done += len(chunk)
                        if time.monotonic() - last_t >= 4.0:
                            pct = 100.0 * done / max(1, expected_bytes)
                            print(f"  ↓ {dest.name}: {done / 1e6:.1f}/{expected_bytes / 1e6:.1f} МБ ({pct:.1f}%)", flush=True)
                            last_t = time.monotonic()
            actual_sz = part.stat().st_size
            if actual_sz != expected_bytes:
                raise IOError(f"Размер {actual_sz} != {expected_bytes}")
            actual_sha = sha256_file(part)
            if actual_sha != expected_sha256:
                part.unlink(missing_ok=True)
                raise ValueError(f"SHA-256 не совпал для {dest.name}: {actual_sha} != {expected_sha256}")
            os.replace(part, dest)
            print(f"  ✓ {dest.name}: {expected_bytes / 1e6:.1f} МБ (SHA-256 совпал с APK)", flush=True)
            return
        except Exception as e:
            print(f"  [!] Попытка {attempt}/4 для {dest.name}: {e}", flush=True)
            if attempt == 4:
                raise
            time.sleep(3 * attempt)


# ---------------------------------------------------------------------------
# Запекание 290 тензоров адаптера в model.int8.onnx
# ---------------------------------------------------------------------------

def _read_int8_initializer(init, onnx_dir: Path) -> np.ndarray:
    import onnx

    dims = tuple(int(d) for d in init.dims)
    if init.data_location == onnx.TensorProto.EXTERNAL:
        ext = {kv.key: kv.value for kv in init.external_data}
        data_path = onnx_dir / ext["location"]
        offset = int(ext.get("offset", "0"))
        length = int(ext["length"])
        with data_path.open("rb") as f:
            f.seek(offset)
            raw = f.read(length)
        assert len(raw) == length, f"Короткое чтение {init.name}: {len(raw)} < {length}"
        return np.frombuffer(raw, dtype=np.int8).reshape(dims).copy()
    if init.raw_data:
        return np.frombuffer(init.raw_data, dtype=np.int8).reshape(dims).copy()
    if len(init.int32_data) > 0:
        return np.array(list(init.int32_data), dtype=np.int8).reshape(dims)
    # В protobuf3 пустое поле для скаляра/тензора означает нулевое значение (zero_point = 0)
    return np.zeros(dims, dtype=np.int8)


def _convert_conv_integer_s8_to_u8(model, onnx_dir: Path) -> int:
    """Переводит веса 7 слоёв ConvInteger из INT8 в битово-эквивалентный UINT8 (+128).

    ONNX Runtime 1.22.0 CPUExecutionProvider (Linux x86-64 и Android ARM64) реализует
    ConvInteger(10) только для U8U8 (uint8 x uint8), а не U8S8 (uint8 x int8).
    Алгебраически: (X - x_zp) * ((W + 128) - (w_zp + 128)) == (X - x_zp) * (W - w_zp)
    без единого бита потерь. Аналогично собран штатный asr/sna.onnx (15.18 МБ).
    """
    import onnx
    from onnx import numpy_helper

    init_idx = {init.name: idx for idx, init in enumerate(model.graph.initializer)}
    converted_names: set[str] = set()
    converted_nodes = 0

    for node in model.graph.node:
        if node.op_type != "ConvInteger" or len(node.input) < 4:
            continue
        w_name = node.input[1]
        zp_name = node.input[3]
        if w_name not in init_idx or zp_name not in init_idx:
            continue
        w_init = model.graph.initializer[init_idx[w_name]]
        if w_init.data_type != onnx.TensorProto.INT8:
            continue

        w_s8 = _read_int8_initializer(w_init, onnx_dir)
        w_u8 = (w_s8.astype(np.int16) + 128).astype(np.uint8)
        model.graph.initializer[init_idx[w_name]].CopyFrom(numpy_helper.from_array(w_u8, name=w_name))
        converted_names.add(w_name)

        zp_init = model.graph.initializer[init_idx[zp_name]]
        zp_s8 = _read_int8_initializer(zp_init, onnx_dir)
        zp_u8 = (zp_s8.astype(np.int16) + 128).astype(np.uint8)
        model.graph.initializer[init_idx[zp_name]].CopyFrom(numpy_helper.from_array(zp_u8, name=zp_name))
        converted_names.add(zp_name)
        converted_nodes += 1

    # Обновляем value_info, если эти имена там перечислены
    for vi in model.graph.value_info:
        if vi.name in converted_names and vi.type.tensor_type.elem_type == onnx.TensorProto.INT8:
            vi.type.tensor_type.elem_type = onnx.TensorProto.UINT8

    assert converted_nodes == 7, f"Ожидалось 7 слоёв ConvInteger(INT8→UINT8), преобразовано {converted_nodes}"
    return converted_nodes


def bake_adapter_into_onnx(base_onnx: Path, adapter_npz: Path, out_onnx: Path) -> dict:
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(base_onnx), load_external_data=False)
    npz = np.load(str(adapter_npz))
    adapter_arrays = {
        k: np.ascontiguousarray(npz[k], dtype=np.float32)
        for k in npz.files
        if k != "vocab_size"
    }
    assert len(adapter_arrays) == 290, f"Ожидалось 290 тензоров в {adapter_npz}, получено {len(adapter_arrays)}"

    all_inputs = [inp.name for inp in model.graph.input]
    expected_adapter_inputs = set(all_inputs) - {"input_values", "input_lengths"}
    missing = expected_adapter_inputs - set(adapter_arrays.keys())
    extra = set(adapter_arrays.keys()) - expected_adapter_inputs
    assert not missing and not extra, f"Несовпадение входов ONNX! missing={len(missing)}, extra={len(extra)}"

    # Оставляем в graph.input ТОЛЬКО input_values и input_lengths
    kept_inputs = [inp for inp in model.graph.input if inp.name in ("input_values", "input_lengths")]
    del model.graph.input[:]
    model.graph.input.extend(kept_inputs)
    assert [i.name for i in model.graph.input] == ["input_values", "input_lengths"]

    # Конвертируем 7 слоёв ConvInteger из INT8 в битово-точный UINT8 (совместимость с ORT 1.22.0 CPU/Android)
    _convert_conv_integer_s8_to_u8(model, base_onnx.parent)

    # Убираем возможные дубликаты в initializer и добавляем 290 inline-тензоров адаптера
    existing_init_names = {init.name for init in model.graph.initializer}
    overlap = existing_init_names & set(adapter_arrays.keys())
    if overlap:
        kept_inits = [init for init in model.graph.initializer if init.name not in overlap]
        del model.graph.initializer[:]
        model.graph.initializer.extend(kept_inits)

    for name in sorted(adapter_arrays.keys()):
        model.graph.initializer.append(numpy_helper.from_array(adapter_arrays[name], name=name))

    # Фиксируем размерность словаря на выходе logprobs -> 65
    if model.graph.output and model.graph.output[0].type.tensor_type.HasField("shape"):
        dims = model.graph.output[0].type.tensor_type.shape.dim
        if len(dims) == 3:
            dims[2].ClearField("dim_param")
            dims[2].dim_value = 65

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    tmp_onnx = out_onnx.with_suffix(".onnx.tmp")
    onnx.save(model, str(tmp_onnx))
    os.replace(tmp_onnx, out_onnx)

    size_bytes = out_onnx.stat().st_size
    assert 13_000_000 <= size_bytes <= 20_000_000, (
        f"Подозрительный размер {out_onnx.name}: {size_bytes:,} байт (ожидалось 13–20 МБ; "
        "вероятно случайно заинлайнился 1 ГБ ствол!)"
    )
    digest = sha256_file(out_onnx)
    return {"path": str(out_onnx), "bytes": size_bytes, "sha256": digest}


def create_ort_session(onnx_path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(4, os.cpu_count() or 2)
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.enable_mem_pattern = False
    opts.enable_cpu_mem_arena = False
    return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])


def run_onnx_windowed(session, audio16k: np.ndarray) -> np.ndarray:
    """Точный порт оконного инференса из MmsAsr.kt (400 receptive field, 320 stride, 500/48 frames)."""
    x = np.asarray(audio16k, dtype=np.float32)
    if x.size < RECEPTIVE_FIELD:
        return np.zeros((0, 65), dtype=np.float32)
    frame_count = 1 + (x.size - RECEPTIVE_FIELD) // STRIDE
    scores = np.zeros((frame_count, 65), dtype=np.float32)
    core_size = frame_count if x.size <= SINGLE_WINDOW_SAMPLES else CORE_FRAMES

    for core_start in range(0, frame_count, core_size):
        core_end = min(frame_count, core_start + core_size)
        win_start = max(0, core_start - CONTEXT_FRAMES)
        win_end = min(frame_count, core_end + CONTEXT_FRAMES)
        samp_start = win_start * STRIDE
        samp_end = x.size if win_end == frame_count else (win_end - 1) * STRIDE + RECEPTIVE_FIELD
        chunk = np.ascontiguousarray(x[samp_start:samp_end], dtype=np.float32)
        feed = {
            "input_values": chunk[None, :],
            "input_lengths": np.array([chunk.size], dtype=np.int64),
        }
        out = session.run(None, feed)[0][0]
        offset = core_start - win_start
        scores[core_start:core_end] = out[offset : offset + (core_end - core_start)]
    return scores


def verify_onnx_runtime(onnx_path: Path) -> dict:
    import onnxruntime as ort

    sess = create_ort_session(onnx_path)
    t = np.arange(24000, dtype=np.float32) / float(SAMPLE_RATE)
    dummy = (0.25 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    out = sess.run(
        None,
        {"input_values": dummy[None, :], "input_lengths": np.array([dummy.size], dtype=np.int64)},
    )[0]
    assert out.shape == (1, 74, 65), f"Ожидалась форма (1, 74, 65), получено {out.shape}"
    assert out.dtype == np.float32, f"Ожидался dtype float32, получено {out.dtype}"
    assert np.all(np.isfinite(out)), "В выходе ONNX обнаружены NaN/Inf!"
    prob_sum = np.exp(out).sum(axis=-1)
    min_sum, max_sum = float(prob_sum.min()), float(prob_sum.max())
    assert 0.99 <= min_sum and max_sum <= 1.01, f"Выход не похож на LogSoftmax: sum(exp) в [{min_sum}, {max_sum}]"
    return {
        "ort_version": ort.__version__,
        "dummy_shape": list(out.shape),
        "logsoftmax_sum_min": round(min_sum, 6),
        "logsoftmax_sum_max": round(max_sum, 6),
    }


def load_audio_wav_or_any(path: Path) -> np.ndarray:
    """Читает WAV/FLAC/M4A в 16 кГц mono float32 (работает и в ~/venvs/export без PyAV)."""
    # 1. soundfile (WAV/FLAC/OGG)
    try:
        import soundfile as sf

        arr, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        if sr != SAMPLE_RATE:
            from scipy.signal import resample_poly

            g = math.gcd(int(sr), SAMPLE_RATE)
            arr = resample_poly(arr, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
        return np.asarray(arr, dtype=np.float32)
    except Exception:
        pass

    # 2. scipy.io.wavfile
    if path.suffix.lower() == ".wav":
        from scipy.io import wavfile

        sr, data = wavfile.read(str(path))
        if data.dtype == np.int16:
            arr = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            arr = data.astype(np.float32) / 2147483648.0
        else:
            arr = data.astype(np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        return arr

    # 3. ffmpeg CLI
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_wav = Path(tmp.name)
        try:
            subprocess.run(
                [ffmpeg, "-y", "-i", str(path), "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "wav", str(tmp_wav)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return load_audio_wav_or_any(tmp_wav)
        finally:
            tmp_wav.unlink(missing_ok=True)

    raise RuntimeError(f"Не удалось прочитать аудио {path} в окружении export")


def eval_official_fleurs(session, quality_json: Path, manifests_dir: Path, prior: CharacterPrior | None) -> dict:
    """Оценка на официальных 12 dev и 32 test клипах из docs/quality/shona-asr.json."""
    if not quality_json.is_file():
        return {}
    report = json.loads(quality_json.read_text(encoding="utf-8"))

    # Индекс файлов FLEURS по имени .wav из val.jsonl и test_fleurs.jsonl
    by_file: dict[str, dict] = {}
    for mf in (manifests_dir / "val.jsonl", manifests_dir / "test_fleurs.jsonl"):
        if mf.is_file():
            for line in mf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("source") == "fleurs" and r.get("file"):
                    by_file[r["file"]] = r

    out = {}
    for split in ("dev", "test"):
        recs = report.get("splits", {}).get(split, {}).get("recordings", [])
        refs, hyps_prior, hyps_raw = [], [], []
        missing = 0
        for item in recs:
            row = by_file.get(item["file"])
            if row is None or not Path(row["audio"]).is_file():
                missing += 1
                continue
            wav = load_audio_wav_or_any(Path(row["audio"]))
            # Точно как в tools/verify_shona_asr.py: PCM16-округление, без HPF на чистом FLEURS
            pcm = np.rint(np.clip(wav, -1.0, 32767.0 / 32768.0) * 32768.0).astype(np.int16)
            x = pcm.astype(np.float32) / 32768.0
            lp = run_onnx_windowed(session, x)
            refs.append(row.get("raw_text") or row["text"])
            hyps_raw.append(greedy_decode_logprobs(lp))
            hyps_prior.append(ctc_beam_decode(lp, prior=prior, weight=0.4 if prior else 0.0))
        if refs:
            out[split] = {
                "clips": len(refs),
                "missing": missing,
                "prior": compute_wer_cer(refs, hyps_prior),
                "raw": compute_wer_cer(refs, hyps_raw),
            }
    return out


def eval_car_audio_onnx(
    session,
    car_audio: np.ndarray,
    segments: list[dict],
    prior: CharacterPrior | None,
    save_seg0_path: Path | None = None,
) -> dict:
    refs = []
    raw_texts = []
    prod_texts = []
    t0 = time.perf_counter()
    for idx, seg in enumerate(segments):
        s = max(0, int(round(seg["start"] * SAMPLE_RATE)))
        e = min(car_audio.size, int(round(seg["end"] * SAMPLE_RATE)))
        chunk = highpass_100hz(car_audio[s:e])
        lp = run_onnx_windowed(session, chunk)
        if idx == 0 and save_seg0_path is not None:
            save_seg0_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(save_seg0_path), lp.astype(np.float32))
        raw_txt = greedy_decode_logprobs(lp)
        beam_txt = ctc_beam_decode(lp, prior=prior, weight=0.4 if prior else 0.0)
        prod_txt = fix_shona(beam_txt)
        refs.append(seg.get("ref_sn", ""))
        raw_texts.append(raw_txt)
        prod_texts.append(prod_txt)
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "compute_s": elapsed,
        "raw": {"metrics": compute_wer_cer(refs, raw_texts), "texts": raw_texts},
        "prod": {"metrics": compute_wer_cer(refs, prod_texts), "texts": prod_texts},
    }


def find_first(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.is_file():
            return p
    return None


def main():
    parser = argparse.ArgumentParser(description="Запекание sna-v2.onnx и прод-проверка в ORT 1.22.0")
    parser.add_argument("--work-dir", type=Path, default=Path("/mnt/e/shona-asr"), help="Рабочая папка на диске E:")
    parser.add_argument("--adapter-npz", type=Path, default=None, help="Путь к best/adapter.sna.npz")
    parser.add_argument("--car-audio", type=Path, default=None, help="WAV/M4A файл реальной автозаписи")
    parser.add_argument("--ref-json", type=Path, default=None, help="Путь к asr_benchmark_ref.json")
    parser.add_argument("--prior", type=Path, default=None, help="Путь к app/src/main/resources/asr_language/sna.json")
    parser.add_argument("--quality-json", type=Path, default=None, help="Путь к docs/quality/shona-asr.json")
    args = parser.parse_args()

    work_dir = args.work_dir.expanduser().resolve()
    onnx_dir = work_dir / "onnx_base"
    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter_npz = args.adapter_npz or (work_dir / "models" / "mms-sna-v2" / "best" / "adapter.sna.npz")
    if not adapter_npz.is_file():
        raise SystemExit(f"Не найден обученный адаптер: {adapter_npz}. Сначала выполните asr_02_train_mms.py")

    repo_root = SCRIPT_DIR.parent.parent
    prior_path = args.prior or find_first([
        repo_root / "app" / "src" / "main" / "resources" / "asr_language" / "sna.json",
        Path("/mnt/f/Projects/02 Личное/08 Переводчик Шона/app/src/main/resources/asr_language/sna.json"),
    ])
    quality_json = args.quality_json or find_first([
        repo_root / "docs" / "quality" / "shona-asr.json",
        Path("/mnt/f/Projects/02 Личное/08 Переводчик Шона/docs/quality/shona-asr.json"),
    ])
    ref_json = args.ref_json or find_first([
        Path.cwd() / "asr_benchmark_ref.json",
        SCRIPT_DIR.parent / "asr_benchmark_ref.json",
        Path("/mnt/f/Projects/02 Личное/08 Переводчик Шона/training/asr_benchmark_ref.json"),
    ])
    car_audio_path = args.car_audio or find_first([
        work_dir / "tmp" / "car_audio_16k.wav",
        repo_root / "Примеры" / "WhatsApp Audio 2026-12-09 at 15.50.45.m4a",
        Path("/mnt/f/Projects/02 Личное/08 Переводчик Шона/Примеры/WhatsApp Audio 2026-12-09 at 15.50.45.m4a"),
    ])

    print(f"\n{'=' * 74}\n[1/3] {progress_bar(1, 3, 20)} Проверка базового ONNX-ствола OpenVoiceOS\n{'=' * 74}", flush=True)
    for fname, (url, sz, sha) in OVOS_FILES.items():
        download_verified(url, onnx_dir / fname, sz, sha)

    base_onnx = onnx_dir / "model.int8.onnx"
    base_npz = onnx_dir / "sna-base.npz"
    sna_base_onnx = onnx_dir / "sna-base.onnx"
    sna_v2_onnx = onnx_dir / "sna-v2.onnx"

    print(f"\n{'=' * 74}\n[2/3] {progress_bar(2, 3, 20)} Запекание sna-v2.onnx (~15 МБ) и проверка ORT\n{'=' * 74}", flush=True)
    base_info = bake_adapter_into_onnx(base_onnx, base_npz, sna_base_onnx)
    v2_info = bake_adapter_into_onnx(base_onnx, adapter_npz, sna_v2_onnx)
    rt_info = verify_onnx_runtime(sna_v2_onnx)

    meta_payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "file": "sna-v2.onnx",
        "bytes": v2_info["bytes"],
        "sha256": v2_info["sha256"],
        "shared_weights_file": "model.int8.onnx_data",
        "shared_weights_bytes": OVOS_FILES["model.int8.onnx_data"][1],
        "shared_weights_sha256": OVOS_FILES["model.int8.onnx_data"][2],
        "runtime_check": rt_info,
    }
    (out_dir / "sna-v2.meta.json").write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy2(sna_v2_onnx, out_dir / "sna-v2.onnx")
    print(
        f"  ✓ sna-v2.onnx готов: {v2_info['bytes'] / 1e6:.2f} МБ | SHA-256={v2_info['sha256'][:16]}... | "
        f"ORT={rt_info['ort_version']} | LogSoftmax sum=[{rt_info['logsoftmax_sum_min']}, {rt_info['logsoftmax_sum_max']}]",
        flush=True,
    )

    print(f"\n{'=' * 74}\n[3/3] {progress_bar(3, 3, 20)} Прод-оценка INT8 ONNX: sna-base vs sna-v2\n{'=' * 74}", flush=True)
    prior = CharacterPrior(prior_path) if prior_path else None
    manifests_dir = work_dir / "data" / "manifests"

    eval_out = {"meta": meta_payload, "fleurs_official": {}, "car_audio": {}}

    car_wav = None
    car_segments = []
    if car_audio_path and car_audio_path.is_file() and ref_json and ref_json.is_file():
        car_wav = load_audio_wav_or_any(car_audio_path)
        car_segments = json.loads(ref_json.read_text(encoding="utf-8")).get("segments", [])

    for label, onnx_path in [("base", sna_base_onnx), ("v2", sna_v2_onnx)]:
        print(f"  >>> Запускаю INT8 ONNX ({label}): {onnx_path.name}...", flush=True)
        sess = create_ort_session(onnx_path)
        if quality_json and quality_json.is_file():
            fl_res = eval_official_fleurs(sess, quality_json, manifests_dir, prior)
            eval_out["fleurs_official"][label] = fl_res
            for sp in ("dev", "test"):
                if sp in fl_res:
                    p = fl_res[sp]["prior"]
                    print(
                        f"      FLEURS official {sp} ({fl_res[sp]['clips']} кл.): "
                        f"WER={p['wer']:.2f}% ({p['word_errors']}/{p['ref_words']}) | "
                        f"CER={p['cer']:.2f}% ({p['char_errors']}/{p['ref_chars']})",
                        flush=True,
                    )
        if car_wav is not None and car_segments:
            seg0_path = (out_dir / "onnx_seg0_logprobs.npy") if label == "v2" else None
            car_res = eval_car_audio_onnx(sess, car_wav, car_segments, prior, save_seg0_path=seg0_path)
            eval_out["car_audio"][label] = car_res
            mp = car_res["prod"]["metrics"]
            mr = car_res["raw"]["metrics"]
            print(
                f"      Автозапись (12 сегм., {car_res['compute_s']}s): "
                f"prod WER={mp['wer']:.2f}% CER={mp['cer']:.2f}% | "
                f"raw WER={mr['wer']:.2f}% CER={mr['cer']:.2f}%",
                flush=True,
            )
        del sess

    (out_dir / "onnx_eval_results.json").write_text(
        json.dumps(eval_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n  ✓ Итоги INT8 ONNX сохранены в {out_dir / 'onnx_eval_results.json'}", flush=True)


if __name__ == "__main__":
    main()
