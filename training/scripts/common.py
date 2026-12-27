"""Общие настройки и функции для всех шагов дообучения шона -> русский.

Все скрипты запускаются из рабочей папки (например ~/shona-mt), где лежат папки data/, models/, out/.
"""
import gzip
import json
import re
import unicodedata
import warnings
from pathlib import Path

# Коды языков NLLB-200
SNA = "sna_Latn"
RUS = "rus_Cyrl"
ENG = "eng_Latn"

DATA = Path("data")
RAW = DATA / "raw"
CLEAN = DATA / "clean"
TRAIN = DATA / "train"
MODELS = Path("models")
PRETRAINED = Path("pretrained")
OUT = Path("out")


def resolve_model(name: str) -> str:
    """Если модель заранее скачана в pretrained/<имя>, возвращаем локальный путь (без интернета)."""
    p = Path(name)
    if p.exists():
        return str(p)
    tail = name.rstrip("/").split("/")[-1]
    local = PRETRAINED / tail
    if local.is_dir() and (local / "config.json").exists():
        return str(local)
    return name

CYRILLIC = re.compile(r"[А-Яа-яЁё]")
LATIN = re.compile(r"[A-Za-z]")
SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Единый вид текста: NFC, без управляющих символов, одинарные пробелы, одинаковые кавычки."""
    text = unicodedata.normalize("NFC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\t\n")
    text = text.replace(" ", " ").replace("​", "")
    text = text.replace("“", '"').replace("”", '"').replace("„", '"').replace("«", '"').replace("»", '"')
    text = text.replace("‘", "'").replace("’", "'")
    return SPACES.sub(" ", text).strip()


CTX_SEP = " ||| "


def format_with_context(prev: str, cur: str, max_prev_chars: int = 140) -> str:
    """Добавляет хвост предыдущей фразы перед разделителем ||| (сохраняя конец контекста)."""
    cur_clean = normalize(cur or "")
    prev_clean = normalize(prev or "")
    if not prev_clean or max_prev_chars <= 0:
        return cur_clean
    if len(prev_clean) > max_prev_chars:
        tail = prev_clean[-max_prev_chars:]
        sp = tail.find(" ")
        if sp > 0 and len(tail) - sp > 12:
            tail = tail[sp + 1 :].strip()
    else:
        tail = prev_clean
    if not tail:
        return cur_clean
    return f"{tail}{CTX_SEP}{cur_clean}"


def share(pattern: re.Pattern, text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if pattern.match(ch)) / len(letters)


def looks_like(lang: str, text: str) -> bool:
    """Грубая проверка алфавита: русский должен быть кириллицей, шона и английский латиницей."""
    if lang == RUS:
        return share(CYRILLIC, text) >= 0.8
    return share(LATIN, text) >= 0.9


def good_pair(src: str, tgt: str, min_chars=3, max_chars=400, max_ratio=3.0) -> bool:
    if not (min_chars <= len(src) <= max_chars and min_chars <= len(tgt) <= max_chars):
        return False
    ratio = max(len(src), len(tgt)) / max(1, min(len(src), len(tgt)))
    if ratio > max_ratio:
        return False
    if src == tgt:
        return False
    if "http" in src or "http" in tgt or "www." in src or "www." in tgt:
        return False
    return True


def read_tsv(path: Path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            yield parts


def write_tsv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write("\t".join(x.replace("\t", " ").replace("\n", " ") for x in row) + "\n")
            n += 1
    return n


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def benchmark_available(name: str, split: str = "devtest") -> bool:
    folder = RAW / name
    return all((folder / f"{split}.{lang}.txt").exists() for lang in (SNA, RUS, ENG))


def resolve_benchmark(source: str = "auto", split: str = "devtest") -> str:
    """Выбирает эталонный набор: сначала FLORES+, при отсутствии — NTREX-128 или FLEURS."""
    if source != "auto":
        return source
    for candidate in ("flores", "ntrex", "fleurs"):
        if benchmark_available(candidate, split):
            return candidate
    return "flores"


def benchmark(source: str, lang: str, split: str):
    """Строки эталонного набора (flores, ntrex, fleurs) для языка в одном порядке."""
    resolved = resolve_benchmark(source, split)
    path = RAW / resolved / f"{split}.{lang}.txt"
    if not path.exists():
        raise SystemExit(
            f"Нет файла {path}. Выполните шаг 01 (скачивание FLORES+ после `hf auth login`) "
            "или используйте `--benchmark ntrex` / `--benchmark fleurs`."
        )
    return path.read_text(encoding="utf-8").splitlines()


def flores(lang: str, split: str):
    """Строки FLORES+ для языка в одном порядке (dev или devtest)."""
    return benchmark("flores", lang, split)


def silence_hf_warnings(model=None):
    """Убирает повторяющиеся предупреждения transformers (например про max_new_tokens vs max_length)."""
    warnings.filterwarnings("ignore", message=".*max_new_tokens.*")
    warnings.filterwarnings("ignore", message=".*max_length.*")
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
    except Exception:
        pass
    if model is not None:
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None and getattr(gen_cfg, "max_length", None) is not None:
            gen_cfg.max_length = None


def progress_bar(done: int, total: int, width: int = 20) -> str:
    """Компактная текстовая шкала прогресса: [██████████░░░░░░░░░░]  50%."""
    pct = 100.0 * done / max(1, total)
    pct = max(0.0, min(100.0, pct))
    filled = int(round(width * pct / 100.0))
    return f"[{'█' * filled}{'░' * (width - filled)}] {pct:5.1f}%"


def translate_batch(model, tokenizer, texts, src_lang, tgt_lang, num_beams=4, max_new_tokens=256):
    """Перевод списка строк моделью NLLB (или её LoRA-версией)."""
    import torch

    silence_hf_warnings(model)
    tokenizer.src_lang = src_lang
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **enc,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(tgt_lang),
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
        )
    return tokenizer.batch_decode(out, skip_special_tokens=True)
