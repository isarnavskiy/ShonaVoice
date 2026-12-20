"""Подготовка аудиокорпусов шона для дообучения адаптера MMS-1B-all (sna).

Источники (все открытые, без закрытых репозиториев):
  1. google/WaxalNLP (config=sna_asr):
       - train (9 parquet, ~4.4 ГБ, 14 109 живых бытовых клипов)
       - validation (2 parquet, ~0.54 ГБ, 1 727 клипов) — ТОЛЬКО val
       - test (2 parquet, ~0.55 ГБ, 1 749 клипов) — ТОЛЬКО test
       - unlabeled (26.5 ГБ) СТРОГО ПРОПУСКАЕТСЯ!
  2. google/fleurs (sn_zw, ревизия 70bb2e84b976b7e960aa89f1c648e09c59f894dd):
       - train (~1.82 ГБ, 2 463 клипа с цифрами, годами, именами собственными) — weight=2
       - dev (~0.25 ГБ) и test (~0.61 ГБ) — СТРОГО eval/test (включая 32 клипа из docs/quality/shona-asr.json)
  3. Kittech/mixed_shona_dataset (2 parquet, ~0.61 ГБ, шонглиш — речь шона с английскими вставками).

Все данные, временные файлы и итоговые 16 кГц mono PCM16 FLAC + JSONL-манифесты
хранятся строго в --work-dir (по умолчанию /mnt/e/shona-asr), чтобы не занимать диск C:.

Запуск:
  python scripts/asr_01_prepare_data.py --work-dir /mnt/e/shona-asr
"""
import argparse
import csv
import io
import json
import math
import os
import re
import sys
import tarfile
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import progress_bar  # noqa: E402

SAMPLE_RATE = 16000
MMS_RECEPTIVE_FIELD = 400
MMS_STRIDE = 320

# Строго подмножество 65-токенного словаря facebook/mms-1b-all vocab["sna"]
# и CtcDecoder.kt SHONA = "abcdefghijklmnopqrstuvwxyz0123456789-'’"
MMS_SNA_ALLOWED = set("abcdefghijklmnopqrstuvwxyz0123456789-' ")

FLEURS_REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FLEURS_BASE_URL = f"https://huggingface.co/datasets/google/fleurs/resolve/{FLEURS_REV}/data/sn_zw"

WAXAL_FALLBACK = {
    "train": [
        f"https://huggingface.co/datasets/google/WaxalNLP/resolve/refs%2Fconvert%2Fparquet/sna_asr/train/{i:04d}.parquet"
        for i in range(9)
    ],
    "validation": [
        f"https://huggingface.co/datasets/google/WaxalNLP/resolve/refs%2Fconvert%2Fparquet/sna_asr/validation/{i:04d}.parquet"
        for i in range(2)
    ],
    "test": [
        f"https://huggingface.co/datasets/google/WaxalNLP/resolve/refs%2Fconvert%2Fparquet/sna_asr/test/{i:04d}.parquet"
        for i in range(2)
    ],
}

KITTECH_FALLBACK = [
    "https://huggingface.co/datasets/Kittech/mixed_shona_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
    "https://huggingface.co/datasets/Kittech/mixed_shona_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/0001.parquet",
]

_INTERNAL_APOS_HYPHEN_RE = re.compile(r"(?<![a-z0-9])['\-]+|['\-]+(?![a-z0-9])|['\-]{2,}")
_NON_ALLOWED_RE = re.compile(r"[^a-z0-9'\- ]+")
_SPACES_RE = re.compile(r"\s+")
_HAS_LETTER_RE = re.compile(r"[a-z]")


def clean_shona_transcript(text: str) -> str:
    """Нормализует транскрипт строго под 65-токенный словарь facebook/mms-1b-all (sna), 0 <unk>."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text)).lower()
    # Снимаем диакритику с редких латинских букв (á->a, é->e, ú->u, ü->u, ç->c, ã->a, ñ->n)
    s = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")
    s = s.replace("’", "'").replace("‘", "'").replace("ʼ", "'").replace("`", "'")
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")
    s = _NON_ALLOWED_RE.sub(" ", s)
    # Апострофы и дефисы оставляем только одиночными внутри слов (между буквами/цифрами)
    s = _INTERNAL_APOS_HYPHEN_RE.sub(" ", s)
    s = _SPACES_RE.sub(" ", s).strip()
    if len(s) < 2 or not _HAS_LETTER_RE.search(s):
        return ""
    # Гарантируем, что каждый символ входит в допустимый алфавит MMS sna
    if any(ch not in MMS_SNA_ALLOWED for ch in s):
        s = "".join(ch if ch in MMS_SNA_ALLOWED else " " for ch in s)
        s = _SPACES_RE.sub(" ", s).strip()
    return s if (len(s) >= 2 and _HAS_LETTER_RE.search(s)) else ""


def mms_frame_count(num_samples: int) -> int:
    if num_samples < MMS_RECEPTIVE_FIELD:
        return 0
    return 1 + (num_samples - MMS_RECEPTIVE_FIELD) // MMS_STRIDE


def banner(step: int, total: int, title: str):
    bar = progress_bar(step, total, width=22)
    ts = time.strftime("%H:%M:%S")
    print(f"\n{'=' * 74}\n[{step}/{total}] {bar} {title} ({ts})\n{'=' * 74}", flush=True)


def fetch_json(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "ShonaVoice-ASR-Prep/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dest: Path, label: str = "", retries: int = 4) -> Path:
    """Докачиваемое скачивание с атомарным переименованием .part → dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    tag = label or dest.name

    for attempt in range(1, retries + 1):
        try:
            existing = part.stat().st_size if part.is_file() else 0
            headers = {"User-Agent": "ShonaVoice-ASR-Prep/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if status == 200 and existing > 0:
                    existing = 0
                    part.unlink(missing_ok=True)
                clen = resp.headers.get("Content-Length")
                total = (existing + int(clen)) if clen and clen.isdigit() else 0

                mode = "ab" if (status == 206 and existing > 0) else "wb"
                done = existing if mode == "ab" else 0
                last_print = time.monotonic()

                with part.open(mode) as fout:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        fout.write(chunk)
                        done += len(chunk)
                        now = time.monotonic()
                        if now - last_print >= 4.0:
                            if total > 0:
                                pct = 100.0 * done / total
                                print(
                                    f"  ↓ {tag}: {done / 1e6:6.1f} / {total / 1e6:6.1f} МБ ({pct:5.1f}%)",
                                    flush=True,
                                )
                            else:
                                print(f"  ↓ {tag}: {done / 1e6:6.1f} МБ", flush=True)
                            last_print = now

            if total > 0 and part.stat().st_size < total:
                raise IOError(f"Неполная загрузка: {part.stat().st_size} < {total}")
            os.replace(part, dest)
            print(f"  ✓ {tag}: {dest.stat().st_size / 1e6:.1f} МБ", flush=True)
            return dest
        except Exception as e:
            if isinstance(e, urllib.error.HTTPError) and e.code == 416 and part.is_file():
                # Файл уже докачан полностью
                os.replace(part, dest)
                return dest
            print(f"  [!] Попытка {attempt}/{retries} не удалась для {tag}: {e}", flush=True)
            if attempt == retries:
                raise
            time.sleep(min(20, 3 * attempt))
    raise RuntimeError(f"Не удалось скачать {url}")


def decode_audio_bytes_to_16k(raw_bytes: bytes) -> tuple[np.ndarray, int]:
    """Декодирует аудио из байтов (FLAC/WAV/OGG/MP3/M4A) в mono float32 16 кГц."""
    import soundfile as sf
    from scipy.signal import resample_poly

    audio = None
    sr = None
    try:
        audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    except Exception:
        audio = None

    if audio is None:
        import av

        resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
        chunks = []
        with av.open(io.BytesIO(raw_bytes)) as container:
            stream = next(s for s in container.streams if s.type == "audio")
            for frame in container.decode(stream):
                for out_frame in resampler.resample(frame):
                    arr = out_frame.to_ndarray()
                    if arr.ndim == 2:
                        arr = arr[0]
                    chunks.append(arr.astype(np.float32, copy=False))
            for out_frame in resampler.resample(None):
                arr = out_frame.to_ndarray()
                if arr.ndim == 2:
                    arr = arr[0]
                chunks.append(arr.astype(np.float32, copy=False))
        if not chunks:
            raise ValueError("Пустой аудиопоток")
        return np.concatenate(chunks).astype(np.float32, copy=False), SAMPLE_RATE

    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = np.asarray(audio, dtype=np.float32)
    if sr != SAMPLE_RATE:
        g = math.gcd(int(sr), SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    return audio, SAMPLE_RATE


def save_flac_16k(wav: np.ndarray, out_path: Path):
    import soundfile as sf

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wav = np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0)
    tmp = out_path.with_suffix(".tmp.flac")
    sf.write(str(tmp), wav, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
    os.replace(tmp, out_path)


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "clip"


def discover_waxal_urls() -> dict[str, list[str]]:
    try:
        data = fetch_json("https://datasets-server.huggingface.co/parquet?dataset=google/WaxalNLP&config=sna_asr")
        by_split: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
        for f in data.get("parquet_files", []):
            sp = f.get("split")
            if sp in by_split and f.get("url"):
                by_split[sp].append(f["url"])
        if all(by_split.values()):
            for sp in by_split:
                by_split[sp].sort()
            return by_split
    except Exception as e:
        print(f"  [!] datasets-server недоступен для WaxalNLP ({e}), использую резервный список URL.", flush=True)
    return WAXAL_FALLBACK


def discover_kittech_urls() -> list[str]:
    try:
        data = fetch_json("https://datasets-server.huggingface.co/parquet?dataset=Kittech/mixed_shona_dataset")
        urls = [f["url"] for f in data.get("parquet_files", []) if f.get("split") == "train" and f.get("url")]
        if urls:
            urls.sort()
            return urls
    except Exception as e:
        print(f"  [!] datasets-server недоступен для Kittech ({e}), использую резервный список URL.", flush=True)
    return KITTECH_FALLBACK


def extract_parquet_shard(
    parquet_path: Path,
    audio_dir: Path,
    meta_jsonl: Path,
    source: str,
    split: str,
    shard_idx: int,
    text_col: str,
    id_col: str | None,
    speaker_col: str | None,
    batch_size: int = 128,
) -> dict:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    cols = ["audio", text_col]
    available = set(pf.schema_arrow.names)
    if id_col and id_col in available:
        cols.append(id_col)
    if speaker_col and speaker_col in available:
        cols.append(speaker_col)

    meta_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp_meta = meta_jsonl.with_suffix(".jsonl.tmp")
    stats = Counter()
    row_global = 0

    with tmp_meta.open("w", encoding="utf-8") as fout:
        for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
            py_batch = batch.to_pydict()
            n_rows = len(py_batch[text_col])
            for i in range(n_rows):
                row_global += 1
                raw_text = py_batch[text_col][i] or ""
                clean_text = clean_shona_transcript(raw_text)
                if not clean_text:
                    stats["skip_empty_text"] += 1
                    continue

                aud = py_batch["audio"][i]
                raw_bytes = aud.get("bytes") if isinstance(aud, dict) else None
                if not raw_bytes:
                    stats["skip_no_audio"] += 1
                    continue

                try:
                    wav, _ = decode_audio_bytes_to_16k(raw_bytes)
                except Exception:
                    stats["skip_decode_err"] += 1
                    continue

                if wav.size < MMS_RECEPTIVE_FIELD or not np.all(np.isfinite(wav)):
                    stats["skip_corrupt_audio"] += 1
                    continue

                clip_id = (
                    safe_filename(py_batch[id_col][i])
                    if (id_col and id_col in py_batch and py_batch[id_col][i])
                    else f"{source}_{split}_{shard_idx:02d}_{row_global:06d}"
                )
                spk = (
                    str(py_batch[speaker_col][i])
                    if (speaker_col and speaker_col in py_batch and py_batch[speaker_col][i])
                    else ""
                )

                out_flac = audio_dir / f"{clip_id}.flac"
                save_flac_16k(wav, out_flac)
                dur = round(wav.size / SAMPLE_RATE, 3)
                frames = mms_frame_count(wav.size)
                rec = {
                    "id": clip_id,
                    "audio": str(out_flac),
                    "text": clean_text,
                    "raw_text": str(raw_text).strip(),
                    "duration": dur,
                    "frames": frames,
                    "source": source,
                    "split": split,
                    "speaker_id": spk,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["extracted"] += 1

    os.replace(tmp_meta, meta_jsonl)
    return dict(stats)


def prepare_waxal(work_dir: Path, keep_raw: bool, force: bool) -> list[Path]:
    urls_by_split = discover_waxal_urls()
    raw_dir = work_dir / "raw" / "waxal"
    meta_dir = work_dir / "data" / "raw_meta"
    meta_files: list[Path] = []

    all_tasks = [(sp, idx, url) for sp in ("train", "validation", "test") for idx, url in enumerate(urls_by_split[sp])]
    for task_i, (split, idx, url) in enumerate(all_tasks, 1):
        meta_jsonl = meta_dir / f"waxal_{split}_{idx:02d}.jsonl"
        done_flag = meta_dir / f"waxal_{split}_{idx:02d}.done"
        meta_files.append(meta_jsonl)
        if done_flag.is_file() and meta_jsonl.is_file() and not force:
            print(f"  [пропуск {task_i}/{len(all_tasks)}] waxal/{split}/{idx:02d} уже извлечён.", flush=True)
            continue

        pq_path = raw_dir / split / f"{idx:04d}.parquet"
        download_file(url, pq_path, label=f"waxal/{split}/{idx:04d}.parquet ({task_i}/{len(all_tasks)})")
        audio_dir = work_dir / "data" / "audio" / "waxal" / split / f"{idx:02d}"
        st = extract_parquet_shard(
            pq_path,
            audio_dir,
            meta_jsonl,
            source="waxal",
            split=split,
            shard_idx=idx,
            text_col="transcription",
            id_col="id",
            speaker_col="speaker_id",
            batch_size=128,
        )
        done_flag.write_text(json.dumps(st), encoding="utf-8")
        print(
            f"  ✓ waxal/{split}/{idx:02d}: извлечено {st.get('extracted', 0)} клипов "
            f"(отброшено: {sum(v for k, v in st.items() if k != 'extracted')})",
            flush=True,
        )
        if not keep_raw:
            pq_path.unlink(missing_ok=True)

    return meta_files


def prepare_fleurs(work_dir: Path, keep_raw: bool, force: bool) -> list[Path]:
    raw_dir = work_dir / "raw" / "fleurs"
    meta_dir = work_dir / "data" / "raw_meta"
    meta_files: list[Path] = []

    for split in ("train", "dev", "test"):
        meta_jsonl = meta_dir / f"fleurs_{split}.jsonl"
        done_flag = meta_dir / f"fleurs_{split}.done"
        meta_files.append(meta_jsonl)
        if done_flag.is_file() and meta_jsonl.is_file() and not force:
            print(f"  [пропуск] fleurs/{split} уже извлечён.", flush=True)
            continue

        tsv_path = raw_dir / f"{split}.tsv"
        tar_path = raw_dir / f"{split}.tar.gz"
        download_file(f"{FLEURS_BASE_URL}/{split}.tsv", tsv_path, label=f"fleurs/{split}.tsv")
        download_file(f"{FLEURS_BASE_URL}/audio/{split}.tar.gz", tar_path, label=f"fleurs/{split}.tar.gz")

        # Формат FLEURS TSV: [utt_id, filename, raw_text, normalized_text, chars, num_samples, gender]
        rows_by_file: dict[str, tuple[str, str, str]] = {}
        with tsv_path.open("r", encoding="utf-8") as fin:
            for row in csv.reader(fin, delimiter="\t"):
                if len(row) < 4:
                    continue
                utt_id = row[0].strip()
                fname = Path(row[1].strip()).name
                norm_txt = row[3].strip() or row[2].strip()
                gender = row[6].strip() if len(row) > 6 else ""
                rows_by_file[fname] = (utt_id, norm_txt, gender)

        audio_dir = work_dir / "data" / "audio" / "fleurs" / split
        meta_jsonl.parent.mkdir(parents=True, exist_ok=True)
        tmp_meta = meta_jsonl.with_suffix(".jsonl.tmp")
        stats = Counter()

        with tarfile.open(tar_path, "r|gz") as tf, tmp_meta.open("w", encoding="utf-8") as fout:
            for member in tf:
                if not member.isfile():
                    continue
                fname = Path(member.name).name
                info = rows_by_file.get(fname)
                if info is None:
                    continue
                utt_id, raw_text, gender = info
                clean_text = clean_shona_transcript(raw_text)
                if not clean_text:
                    stats["skip_empty_text"] += 1
                    continue

                fobj = tf.extractfile(member)
                if fobj is None:
                    stats["skip_no_audio"] += 1
                    continue
                raw_bytes = fobj.read()
                try:
                    wav, _ = decode_audio_bytes_to_16k(raw_bytes)
                except Exception:
                    stats["skip_decode_err"] += 1
                    continue

                if wav.size < MMS_RECEPTIVE_FIELD or not np.all(np.isfinite(wav)):
                    stats["skip_corrupt_audio"] += 1
                    continue

                stem = Path(fname).stem
                out_flac = audio_dir / f"{utt_id}_{stem}.flac"
                save_flac_16k(wav, out_flac)
                dur = round(wav.size / SAMPLE_RATE, 3)
                frames = mms_frame_count(wav.size)
                rec = {
                    "id": f"fleurs_{split}_{utt_id}_{stem}",
                    "utt_id": utt_id,
                    "file": fname,
                    "audio": str(out_flac),
                    "text": clean_text,
                    "raw_text": raw_text,
                    "duration": dur,
                    "frames": frames,
                    "source": "fleurs",
                    "split": split,
                    "speaker_id": f"fleurs_{gender}_{stem[:8]}",
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["extracted"] += 1

        os.replace(tmp_meta, meta_jsonl)
        done_flag.write_text(json.dumps(dict(stats)), encoding="utf-8")
        print(
            f"  ✓ fleurs/{split}: извлечено {stats['extracted']} клипов "
            f"(отброшено: {sum(v for k, v in stats.items() if k != 'extracted')})",
            flush=True,
        )
        if not keep_raw:
            tar_path.unlink(missing_ok=True)

    return meta_files


def prepare_kittech(work_dir: Path, keep_raw: bool, force: bool) -> list[Path]:
    urls = discover_kittech_urls()
    raw_dir = work_dir / "raw" / "kittech"
    meta_dir = work_dir / "data" / "raw_meta"
    meta_files: list[Path] = []

    for idx, url in enumerate(urls):
        meta_jsonl = meta_dir / f"kittech_train_{idx:02d}.jsonl"
        done_flag = meta_dir / f"kittech_train_{idx:02d}.done"
        meta_files.append(meta_jsonl)
        if done_flag.is_file() and meta_jsonl.is_file() and not force:
            print(f"  [пропуск] kittech/train/{idx:02d} уже извлечён.", flush=True)
            continue

        pq_path = raw_dir / f"{idx:04d}.parquet"
        download_file(url, pq_path, label=f"kittech/train/{idx:04d}.parquet")
        audio_dir = work_dir / "data" / "audio" / "kittech" / "train" / f"{idx:02d}"
        st = extract_parquet_shard(
            pq_path,
            audio_dir,
            meta_jsonl,
            source="kittech",
            split="train",
            shard_idx=idx,
            text_col="transcription",
            id_col=None,
            speaker_col=None,
            batch_size=16,
        )
        done_flag.write_text(json.dumps(st), encoding="utf-8")
        print(f"  ✓ kittech/train/{idx:02d}: извлечено {st.get('extracted', 0)} клипов", flush=True)
        if not keep_raw:
            pq_path.unlink(missing_ok=True)

    return meta_files


def read_jsonl_list(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if line.strip():
                out.append(json.loads(line))
    return out


def write_jsonl_list(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def find_ref_json(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.is_file() else None
    candidates = [
        Path.cwd() / "asr_benchmark_ref.json",
        SCRIPT_DIR.parent / "asr_benchmark_ref.json",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def build_manifests(
    work_dir: Path,
    meta_files: list[Path],
    min_dur: float,
    max_dur: float,
    max_eval_dur: float,
    ref_json: Path | None,
) -> dict:
    all_rows = []
    for mf in meta_files:
        all_rows.extend(read_jsonl_list(mf))

    val_rows: list[dict] = []
    test_waxal_rows: list[dict] = []
    test_fleurs_rows: list[dict] = []
    raw_train_rows: list[dict] = []

    for r in all_rows:
        src = r["source"]
        sp = r["split"]
        if src == "waxal" and sp == "validation":
            if min_dur <= r["duration"] <= max_eval_dur:
                val_rows.append(r)
        elif src == "fleurs" and sp == "dev":
            if min_dur <= r["duration"] <= max_eval_dur:
                val_rows.append(r)
        elif src == "waxal" and sp == "test":
            test_waxal_rows.append(r)
        elif src == "fleurs" and sp == "test":
            test_fleurs_rows.append(r)
        elif sp == "train":
            raw_train_rows.append(r)

    # Строим множество eval_texts для гарантированной защиты от утечек (0 overlap)
    eval_texts: set[str] = set()
    for grp in (val_rows, test_waxal_rows, test_fleurs_rows):
        for r in grp:
            eval_texts.add(r["text"])

    if ref_json and ref_json.is_file():
        try:
            ref_data = json.loads(ref_json.read_text(encoding="utf-8"))
            for seg in ref_data.get("segments", []):
                t = clean_shona_transcript(seg.get("ref_sn", ""))
                if t:
                    eval_texts.add(t)
        except Exception:
            pass

    drop_stats = Counter()
    text_counts = Counter()
    seen_audio: set[str] = set()
    train_by_source: dict[str, list[dict]] = {"waxal": [], "fleurs": [], "kittech": []}

    for r in raw_train_rows:
        aud = r["audio"]
        if aud in seen_audio:
            drop_stats["dup_audio"] += 1
            continue
        seen_audio.add(aud)

        dur = r["duration"]
        if dur < min_dur:
            drop_stats[f"too_short_{r['source']}"] += 1
            continue
        if dur > max_dur:
            drop_stats[f"too_long_{r['source']}"] += 1
            continue

        txt = r["text"]
        if txt in eval_texts:
            drop_stats[f"eval_leak_{r['source']}"] += 1
            continue

        # Проверка CTC-выравниваемости: число кадров должно с запасом превышать число символов
        min_frames = max(10, int(len(txt) * 1.35))
        if r["frames"] < min_frames:
            drop_stats[f"ctc_too_dense_{r['source']}"] += 1
            continue

        if text_counts[txt] >= 4:
            drop_stats[f"dup_text_cap_{r['source']}"] += 1
            continue
        text_counts[txt] += 1

        train_by_source.setdefault(r["source"], []).append(r)

    # Назначаем веса источников: waxal=1, fleurs=2, kittech=2 (но не более 5% от эффективного train)
    train_rows: list[dict] = []
    for r in train_by_source.get("waxal", []):
        row = dict(r)
        row["weight"] = 1
        train_rows.append(row)
    for r in train_by_source.get("fleurs", []):
        row = dict(r)
        row["weight"] = 2
        train_rows.append(row)

    base_eff = len(train_by_source.get("waxal", [])) + 2 * len(train_by_source.get("fleurs", []))
    kittech_rows = train_by_source.get("kittech", [])
    if kittech_rows:
        max_kittech_eff = max(20, int(0.05 * max(1, base_eff)))
        k_weight = 2 if (len(kittech_rows) * 2 <= max_kittech_eff) else 1
        k_cap = max_kittech_eff // k_weight
        for r in kittech_rows[:k_cap]:
            row = dict(r)
            row["weight"] = k_weight
            train_rows.append(row)

    # Финальная проверка 0 утечек
    train_texts = {r["text"] for r in train_rows}
    leaks = len(train_texts & eval_texts)
    assert leaks == 0, f"Обнаружено {leaks} утечек между train и eval!"

    # Проверка алфавита
    bad_chars = set()
    for r in train_rows:
        for ch in r["text"]:
            if ch not in MMS_SNA_ALLOWED:
                bad_chars.add(ch)
    assert not bad_chars, f"Недопустимые символы в train.jsonl: {bad_chars}"

    manifests_dir = work_dir / "data" / "manifests"
    write_jsonl_list(manifests_dir / "train.jsonl", train_rows)
    write_jsonl_list(manifests_dir / "val.jsonl", val_rows)
    write_jsonl_list(manifests_dir / "test_waxal.jsonl", test_waxal_rows)
    write_jsonl_list(manifests_dir / "test_fleurs.jsonl", test_fleurs_rows)

    def summarize(rows: list[dict]) -> dict:
        by_src = {}
        for r in rows:
            s = r["source"]
            d = by_src.setdefault(s, {"clips": 0, "hours": 0.0, "weighted_clips": 0})
            d["clips"] += 1
            d["hours"] += r["duration"] / 3600.0
            d["weighted_clips"] += int(r.get("weight", 1))
        for d in by_src.values():
            d["hours"] = round(d["hours"], 2)
        return {
            "total_clips": len(rows),
            "weighted_clips": sum(int(r.get("weight", 1)) for r in rows),
            "total_hours": round(sum(r["duration"] for r in rows) / 3600.0, 2),
            "by_source": by_src,
        }

    prep_stats = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "work_dir": str(work_dir),
        "min_dur": min_dur,
        "max_dur": max_dur,
        "eval_leak_count": leaks,
        "train": summarize(train_rows),
        "val": summarize(val_rows),
        "test_waxal": summarize(test_waxal_rows),
        "test_fleurs": summarize(test_fleurs_rows),
        "dropped_train": dict(drop_stats),
    }
    (manifests_dir / "prep_stats.json").write_text(
        json.dumps(prep_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return prep_stats


def main():
    parser = argparse.ArgumentParser(description="Подготовка аудиоданных шона для дообучения MMS-1B-all (sna)")
    parser.add_argument("--work-dir", type=Path, default=Path("/mnt/e/shona-asr"), help="Рабочая папка на диске E:")
    parser.add_argument("--min-dur", type=float, default=0.5, help="Мин. длительность клипа (сек)")
    parser.add_argument("--max-dur", type=float, default=30.0, help="Макс. длительность train-клипа (сек)")
    parser.add_argument("--max-eval-dur", type=float, default=35.0, help="Макс. длительность val-клипа (сек)")
    parser.add_argument("--skip-kittech", action="store_true", help="Пропустить Kittech/mixed_shona_dataset")
    parser.add_argument("--keep-raw", action="store_true", help="Не удалять исходные parquet/tar.gz после извлечения")
    parser.add_argument("--force", action="store_true", help="Переизвлечь всё заново")
    parser.add_argument("--ref-json", type=str, default=None, help="Путь к asr_benchmark_ref.json")
    args = parser.parse_args()

    work_dir = args.work_dir.expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    total_steps = 3 if args.skip_kittech else 4
    step = 0

    meta_files: list[Path] = []

    step += 1
    banner(step, total_steps, "Загрузка и извлечение google/WaxalNLP (sna_asr, без unlabeled)")
    meta_files.extend(prepare_waxal(work_dir, keep_raw=args.keep_raw, force=args.force))

    step += 1
    banner(step, total_steps, "Загрузка и извлечение google/fleurs (sn_zw)")
    meta_files.extend(prepare_fleurs(work_dir, keep_raw=args.keep_raw, force=args.force))

    if not args.skip_kittech:
        step += 1
        banner(step, total_steps, "Загрузка и извлечение Kittech/mixed_shona_dataset (шонглиш)")
        meta_files.extend(prepare_kittech(work_dir, keep_raw=args.keep_raw, force=args.force))

    step += 1
    banner(step, total_steps, "Фильтрация, проверка 0 утечек и сборка манифестов")
    ref_json = find_ref_json(args.ref_json)
    stats = build_manifests(
        work_dir=work_dir,
        meta_files=meta_files,
        min_dur=args.min_dur,
        max_dur=args.max_dur,
        max_eval_dur=args.max_eval_dur,
        ref_json=ref_json,
    )

    tr = stats["train"]
    vl = stats["val"]
    tw = stats["test_waxal"]
    tf = stats["test_fleurs"]
    print(f"\n=== ИТОГИ ПОДГОТОВКИ ДАННЫХ ({work_dir / 'data/manifests'}) ===", flush=True)
    print(f"  train       : {tr['total_clips']:6d} клипов (с весами: {tr['weighted_clips']}), {tr['total_hours']:6.2f} ч | {tr['by_source']}", flush=True)
    print(f"  val         : {vl['total_clips']:6d} клипов, {vl['total_hours']:6.2f} ч | {vl['by_source']}", flush=True)
    print(f"  test_waxal  : {tw['total_clips']:6d} клипов, {tw['total_hours']:6.2f} ч", flush=True)
    print(f"  test_fleurs : {tf['total_clips']:6d} клипов, {tf['total_hours']:6.2f} ч", flush=True)
    print(f"  утечек eval : {stats['eval_leak_count']} (гарантировано 0)", flush=True)
    if stats["dropped_train"]:
        print(f"  отсеяно     : {stats['dropped_train']}", flush=True)


if __name__ == "__main__":
    main()
