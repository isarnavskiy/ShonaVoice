"""Сравнительный бенчмарк оффлайн-ASR моделей для шона (+ сквозной перевод через NLLB-1.3B v4) на RTX 5070.

Сравнивает на реальной разговорной записи шона (с английскими вставками и шумом автомобиля):
  1. mms-v2              facebook/mms-1b-all + наш дообученный адаптер sna-v2 (w=0.15 + fixShona v1.15.0)
                         (+ опция --gtcrn: A/B-тест шумоподавителя GTCRN 523 КБ против ФВЧ 100 Гц)
  2. mms                 базовый facebook/mms-1b-all (sna) — 4 режима (raw, prior, hp100, digits)
  3. w2v-bert-shona      badrex/w2v-bert-2.0-shona-asr (Wav2Vec2-BERT 2.0, ~72 ч шона)
  4. manassehzw-w2v-bert manassehzw/sna-w2v-bert-2.0-asr (Wav2Vec2-BERT 2.0, FLEURS WER 28.9%)
  5. whisper-small-shona Starsm91/whisper-small-shona (244M, WAXAL шона)
  6. steja-whisper       steja/whisper-small-shona (244M, FLEURS шона)
  7. manassehzw-whisper  manassehzw/sna-whisper-asr (merged whisper-large-v3-turbo для Shona+English!)
  8. whisper-v3-turbo    openai/whisper-large-v3-turbo (809M) — 2 режима: language="sn" и auto
  9. omniasr-1b-v2       Meta omniASR-CTC-1B-v2 INT8 (официальный пакет sherpa-onnx, совместим с APK!)
  10. gemma4-e2b / e4b   (опционально через --models / --include-e4b)

После распознавания все шона-выходы (и эталонная расшифровка oracle-ref) переводятся локальной
моделью NLLB-1.3B v4 (direct и pivot), считаются WER/CER, итоговый русский chrF++/BLEU, RTF и VRAM.

Запуск из ~/shona-mt:
  python scripts/10_benchmark_asr.py --gtcrn
  python scripts/10_benchmark_asr.py --models mms-v2,manassehzw-whisper,omniasr-1b-v2 --gtcrn
  python scripts/10_benchmark_asr.py --audio "/path/to/any.m4a"
"""
import argparse
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np

from common import ENG, MODELS, OUT, PRETRAINED, RUS, SNA, progress_bar, silence_hf_warnings

try:
    from asr_03_export_onnx import fix_shona
except Exception:
    def fix_shona(text: str) -> str:
        return text

DEFAULT_MODELS = (
    "mms-v2,w2v-bert-shona,manassehzw-w2v-bert,"
    "whisper-small-shona,steja-whisper,manassehzw-whisper,whisper-v3-turbo,omniasr-1b-v2"
)
GTCRN_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx"
OMNIASR_V2_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-omnilingual-asr-1600-languages-1B-ctc-v2-int8-2026-02-05.tar.bz2"
)
SAMPLE_RATE = 16000
SHONA_ALPHABET = set("abcdefghijklmnopqrstuvwxyz-'’")
NEG_INF = float("-inf")
THOUGHT_RE = re.compile(r"<(?:thought|think|\|thought\|)>.*?</(?:thought|think|\|thought\|)>", re.S | re.I)


# ---------------------------------------------------------------------------
# Утилиты: вывод, память, кеш, текст, метрики
# ---------------------------------------------------------------------------

def banner(step: int, total: int, title: str):
    bar = progress_bar(step, total, width=22)
    ts = time.strftime("%H:%M:%S")
    print(f"\n{'=' * 74}\n[{step}/{total}] {bar} {title} ({ts})\n{'=' * 74}", flush=True)


def cleanup_gpu():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def peak_vram_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def cleanup_hf_cache(repo: str):
    if os.environ.get("HF_HUB_CACHE"):
        hub_dir = Path(os.environ["HF_HUB_CACHE"])
    elif os.environ.get("HF_HOME"):
        hub_dir = Path(os.environ["HF_HOME"]) / "hub"
    else:
        hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    target = hub_dir / ("models--" + repo.replace("/", "--"))
    if target.exists():
        size_gb = sum(f.stat().st_size for f in target.rglob("*") if f.is_file()) / 1e9
        shutil.rmtree(target, ignore_errors=True)
        print(f"  [кеш] удалён {target.name} (освобождено {size_gb:.2f} ГБ)", flush=True)


def normalize_for_wer(text: str) -> str:
    """Нормализация идентична tools/verify_shona_asr.py: NFC, lowercase, пунктуация → пробел."""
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


def wer_cer(refs: list[str], hyps: list[str]) -> dict:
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


def score_ru(refs: list[str], hyps: list[str]) -> dict:
    try:
        import sacrebleu

        chrf_seg = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
        bleu_seg = sacrebleu.corpus_bleu(hyps, [refs]).score
        doc_hyp = [" ".join(h.strip() for h in hyps if h.strip())]
        doc_ref = [[" ".join(r.strip() for r in refs if r.strip())]]
        chrf_doc = sacrebleu.corpus_chrf(doc_hyp, doc_ref, word_order=2).score
        return {
            "chrf": round(chrf_seg, 2),
            "bleu": round(bleu_seg, 2),
            "chrf_doc": round(chrf_doc, 2),
        }
    except Exception as e:
        return {"chrf": 0.0, "bleu": 0.0, "chrf_doc": 0.0, "error": str(e)}


def clean_llm_output(text: str) -> str:
    text = THOUGHT_RE.sub("", text or "").strip()
    if "<|thought|>" in text:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("<|")]
        text = lines[-1] if lines else ""
    # Убираем возможные служебные префиксы вроде "Transcription:" / "Translation:"
    text = re.sub(r"^(?:transcription|translation|russian|english|shona|перевод|текст)\s*:\s*", "", text, flags=re.I)
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if parts:
        text = parts[0]
    text = " ".join(ln.strip() for ln in text.splitlines() if ln.strip()).strip()
    if len(text) >= 2 and (text[0], text[-1]) in (('"', '"'), ("'", "'"), ("«", "»"), ("“", "”")):
        text = text[1:-1].strip()
    return text


# ---------------------------------------------------------------------------
# Поиск путей: ref JSON, аудиофайл, sna.json prior, локальная NLLB v4
# ---------------------------------------------------------------------------

def candidate_roots() -> list[Path]:
    cwd = Path.cwd().resolve()
    script_dir = Path(__file__).resolve().parent
    roots = [cwd, cwd / "ShonaVoice", script_dir.parent, script_dir.parent.parent]
    src_marker = cwd / ".source_training_dir"
    if src_marker.is_file():
        src_tr = Path(src_marker.read_text(encoding="utf-8").strip())
        roots.extend([src_tr, src_tr.parent])
    seen = []
    for r in roots:
        if r not in seen and r.exists():
            seen.append(r)
    return seen


def find_file(explicit: str | None, rel_candidates: list[str]) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"Файл не найден: {p}")
    for root in candidate_roots():
        for rel in rel_candidates:
            p = root / rel
            if p.is_file():
                return p.resolve()
    return None


def find_nllb_dir(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser()
        return p.resolve() if p.is_dir() else None
    for rel in ("models/merged-1.3b-pruned", "models/merged-1.3b", "pretrained/nllb-200-distilled-1.3B"):
        for root in candidate_roots():
            p = root / rel
            if p.is_dir() and (p / "config.json").is_file():
                return p.resolve()
    return None


# ---------------------------------------------------------------------------
# Декодирование аудио и DSP (high-pass 100 Гц от гула машины)
# ---------------------------------------------------------------------------

def load_audio_16k(path: Path) -> np.ndarray:
    """Читает любой аудиофайл (.m4a/.ogg/.mp3/.wav) в mono float32 16 кГц."""
    errors = []

    # 1. PyAV (несёт встроенный FFmpeg — работает без sudo apt install ffmpeg)
    try:
        import av

        resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
        chunks = []
        with av.open(str(path)) as container:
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
        if chunks:
            return np.concatenate(chunks).astype(np.float32, copy=False)
    except Exception as e:
        errors.append(f"av: {e}")

    # 2. ffmpeg CLI → временный WAV
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        try:
            from scipy.io import wavfile

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_wav = Path(tmp.name)
            try:
                subprocess.run(
                    [ffmpeg, "-y", "-i", str(path), "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "wav", str(tmp_wav)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                sr, data = wavfile.read(tmp_wav)
                if data.dtype == np.int16:
                    arr = data.astype(np.float32) / 32768.0
                elif data.dtype == np.int32:
                    arr = data.astype(np.float32) / 2147483648.0
                else:
                    arr = data.astype(np.float32)
                if arr.ndim == 2:
                    arr = arr.mean(axis=1)
                return arr
            finally:
                tmp_wav.unlink(missing_ok=True)
        except Exception as e:
            errors.append(f"ffmpeg: {e}")

    # 3. librosa / soundfile
    try:
        import librosa

        arr, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
        return arr.astype(np.float32, copy=False)
    except Exception as e:
        errors.append(f"librosa: {e}")

    raise RuntimeError(f"Не удалось декодировать аудио {path}. Попытки: " + "; ".join(errors))


def highpass_100hz(audio: np.ndarray, sr: int = SAMPLE_RATE, cutoff_hz: float = 100.0) -> np.ndarray:
    """Убирает низкочастотный гул двигателя (<100 Гц) и мягко нормализует уровень."""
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
        # Мягкая нормализация: подтягиваем тихий сигнал, но не усиливаем шум выше ×6.
        gain = min(0.95 / peak, 6.0)
        x = np.clip(x * gain, -0.98, 0.98).astype(np.float32)
    return x


def slice_segments(audio: np.ndarray, segments: list[dict], sr: int = SAMPLE_RATE) -> list[np.ndarray]:
    out = []
    n = audio.size
    for seg in segments:
        s = max(0, min(n, int(round(seg["start"] * sr))))
        e = max(s, min(n, int(round(seg["end"] * sr))))
        out.append(audio[s:e].copy())
    return out


def auto_chunk_segments(duration_sec: float, chunk_sec: float = 20.0) -> list[dict]:
    segs = []
    t = 0.0
    idx = 1
    while t < duration_sec - 0.5:
        end = min(duration_sec, t + chunk_sec)
        segs.append({"id": idx, "start": round(t, 2), "end": round(end, 2), "ref_sn": "", "ref_ru": ""})
        t = end
        idx += 1
    return segs


# ---------------------------------------------------------------------------
# Точный порт CtcDecoder.kt (5-граммный словарь букв шона + prefix beam search)
# ---------------------------------------------------------------------------

def _log_add(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    larger = a if a >= b else b
    smaller = b if a >= b else a
    return larger + math.log1p(math.exp(smaller - larger))


class CharacterPrior:
    """Точный порт CtcDecoder.CharacterPrior из app/src/main/java/dev/nikita/voice/CtcDecoder.kt."""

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
    symbols: list[str],
    blank_id: int,
    skip_ids: set[int],
    prior: CharacterPrior | None = None,
    weight: float = 0.4,
    beam_width: int = 8,
    top_k: int = 8,
    threshold_gap: float = 10.0,
    allow_digits: bool = False,
) -> str:
    """Точный порт CtcDecoder.decodeAll из CtcDecoder.kt для шона (+ опция сохранения цифр)."""
    alphabet = SHONA_ALPHABET | set("0123456789") if allow_digits else SHONA_ALPHABET
    allowed = [all(ch == " " or ch in alphabet for ch in s.lower()) for s in symbols]
    beams: dict[str, list[float]] = {"": [0.0, NEG_INF]}  # [blank, character]

    for t in range(log_probs.shape[0]):
        frame = log_probs[t]
        k = min(top_k, frame.shape[0])
        top_idx = np.argpartition(frame, -k)[-k:]
        top_idx = top_idx[np.argsort(frame[top_idx])[::-1]]
        thresh = float(frame[top_idx[0]]) - threshold_gap
        candidates = [int(i) for i in top_idx if int(i) not in skip_ids and allowed[int(i)] and float(frame[i]) >= thresh]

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
                if prior is not None and weight > 0.0 and not sym.isdigit():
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


# ---------------------------------------------------------------------------
# Инференс кандидатов ASR
# ---------------------------------------------------------------------------

def run_mms(raw_chunks: list[np.ndarray], hp_chunks: list[np.ndarray], prior_path: Path | None) -> dict[str, dict]:
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    repo = "facebook/mms-1b-all"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Загружаю {repo} (адаптер sna, fp32 → {device})...", flush=True)
    proc = AutoProcessor.from_pretrained(repo, target_lang="sna")
    model = Wav2Vec2ForCTC.from_pretrained(repo, target_lang="sna", ignore_mismatched_sizes=True).to(device).eval()
    silence_hf_warnings(model)

    # Строим словарь символов, совместимый с CtcDecoder.kt
    tok = proc.tokenizer
    vocab = tok.get_vocab()
    vocab_size = max(vocab.values()) + 1
    delim = getattr(tok, "word_delimiter_token", "|") or "|"
    blank_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    special_ids = set(getattr(tok, "all_special_ids", []) or [])
    special_ids.add(blank_id)
    symbols = [""] * vocab_size
    for sym, idx in vocab.items():
        if idx < vocab_size:
            symbols[idx] = " " if sym == delim else sym
    # Пробел не должен считаться skip
    delim_id = vocab.get(delim)
    if delim_id is not None:
        special_ids.discard(delim_id)

    prior = CharacterPrior(prior_path) if prior_path else None
    if prior is None:
        print("  [!] sna.json не найден — режимы mms-prior / mms-hp100-prior пойдут без языкового prior.", flush=True)

    def infer_logits(chunks: list[np.ndarray]):
        all_lp = []
        t0 = time.perf_counter()
        for ch in chunks:
            inputs = proc(ch, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.inference_mode():
                logits = model(**inputs).logits[0]
                lp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
            all_lp.append(lp)
        return all_lp, time.perf_counter() - t0

    raw_lps, t_raw_nn = infer_logits(raw_chunks)
    hp_lps, t_hp_nn = infer_logits(hp_chunks)

    # 1) mms-raw (greedy)
    t0 = time.perf_counter()
    raw_texts = [proc.decode(np.argmax(lp, axis=-1)) for lp in raw_lps]
    t_raw = t_raw_nn + (time.perf_counter() - t0)

    # 2) mms-prior (сырой 16 кГц + CtcDecoder)
    t0 = time.perf_counter()
    prior_texts = [
        ctc_beam_decode(lp, symbols, blank_id, special_ids, prior=prior, weight=0.4 if prior else 0.0)
        for lp in raw_lps
    ]
    t_prior = t_raw_nn + (time.perf_counter() - t0)

    # 3) mms-hp100-prior (high-pass 100 Гц + CtcDecoder)
    t0 = time.perf_counter()
    hp_texts = [
        ctc_beam_decode(lp, symbols, blank_id, special_ids, prior=prior, weight=0.4 if prior else 0.0)
        for lp in hp_lps
    ]
    t_hp = t_hp_nn + (time.perf_counter() - t0)

    # 4) mms-hp100-digits (high-pass 100 Гц + CtcDecoder с сохранением цифр 0-9)
    t0 = time.perf_counter()
    hp_digits_texts = [
        ctc_beam_decode(lp, symbols, blank_id, special_ids, prior=prior, weight=0.4 if prior else 0.0, allow_digits=True)
        for lp in hp_lps
    ]
    t_hp_digits = t_hp_nn + (time.perf_counter() - t0)

    vram = peak_vram_mb()
    del model, proc
    return {
        "mms-raw": {"repo": repo, "kind": "asr", "texts": raw_texts, "compute_s": round(t_raw, 2), "vram_mb": vram},
        "mms-prior": {"repo": repo, "kind": "asr", "texts": prior_texts, "compute_s": round(t_prior, 2), "vram_mb": vram},
        "mms-hp100-prior": {"repo": repo, "kind": "asr", "texts": hp_texts, "compute_s": round(t_hp, 2), "vram_mb": vram},
        "mms-hp100-digits": {"repo": repo, "kind": "asr", "texts": hp_digits_texts, "compute_s": round(t_hp_digits, 2), "vram_mb": vram},
    }


def _sherpa_cache_dir(subdir: str) -> Path:
    base = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    d = base / "sherpa_cache" / subdir
    d.mkdir(parents=True, exist_ok=True)
    return d


def _download_file(url: str, dest: Path, label: str = "") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    tag = label or dest.name
    print(f"  ↓ Скачиваю {tag}...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ShonaVoice-Bench/1.15"})
    with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as fout:
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            fout.write(buf)
    os.replace(part, dest)
    print(f"  ✓ {tag} ({dest.stat().st_size / 1e6:.1f} МБ)", flush=True)
    return dest


def denoise_chunks_gtcrn(raw_chunks: list[np.ndarray]) -> list[np.ndarray]:
    """Прогоняет 16 кГц чанки через лёгкий ONNX шумоподавитель GTCRN (~523 КБ) из sherpa-onnx."""
    try:
        import sherpa_onnx
    except ImportError as e:
        raise ImportError("Для --gtcrn установите sherpa-onnx: pip install sherpa-onnx") from e

    model_path = _download_file(GTCRN_URL, _sherpa_cache_dir("gtcrn") / "gtcrn_simple.onnx", "gtcrn_simple.onnx")
    cfg = sherpa_onnx.OfflineSpeechDenoiserConfig(
        model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
            gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=str(model_path)),
            num_threads=4,
            provider="cpu",
        )
    )
    denoiser = sherpa_onnx.OfflineSpeechDenoiser(cfg)
    out = []
    for ch in raw_chunks:
        res = denoiser(ch.astype(np.float32, copy=False), SAMPLE_RATE)
        wav = np.asarray(res.samples, dtype=np.float32)
        if res.sample_rate != SAMPLE_RATE:
            from scipy.signal import resample_poly

            g = math.gcd(int(res.sample_rate), SAMPLE_RATE)
            wav = resample_poly(wav, SAMPLE_RATE // g, int(res.sample_rate) // g).astype(np.float32)
        out.append(wav)
    return out


def find_mms_v2_adapter(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser()
        return p.resolve() if p.is_file() else None
    candidates = [
        Path("/mnt/e/shona-asr/models/mms-sna-v2/best/adapter.sna.safetensors"),
        Path("/mnt/e/shona-asr/out/adapter.sna.safetensors"),
    ]
    for root in candidate_roots():
        candidates.append(root / "training" / "out" / "asr-v2" / "adapter.sna.safetensors")
        candidates.append(root / "out" / "asr-v2" / "adapter.sna.safetensors")
    for p in candidates:
        if p.is_file():
            return p.resolve()
    return None


def _build_mms_symbols(tok):
    vocab = tok.get_vocab()
    vocab_size = max(vocab.values()) + 1
    delim = getattr(tok, "word_delimiter_token", "|") or "|"
    blank_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    special_ids = set(getattr(tok, "all_special_ids", []) or [])
    special_ids.add(blank_id)
    symbols = [""] * vocab_size
    for sym, idx in vocab.items():
        if idx < vocab_size:
            symbols[idx] = " " if sym == delim else sym
    delim_id = vocab.get(delim)
    if delim_id is not None:
        special_ids.discard(delim_id)
    return symbols, blank_id, special_ids


def run_mms_v2(
    raw_chunks: list[np.ndarray],
    hp_chunks: list[np.ndarray],
    prior_path: Path | None,
    adapter_path: Path | None,
    use_gtcrn: bool = False,
) -> dict[str, dict]:
    """Боевой ShonaVoice v1.15.0: MMS-1B + адаптер sna-v2 (w=0.15 + digits + fixShona) и опц. A/B GTCRN."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    if adapter_path is None or not adapter_path.is_file():
        raise FileNotFoundError(
            "Не найден adapter.sna.safetensors (проверьте training/out/asr-v2/ или укажите --mms-v2-adapter)"
        )

    repo = "facebook/mms-1b-all"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Загружаю {repo} + адаптер {adapter_path.name} (fp32 → {device})...", flush=True)
    proc = AutoProcessor.from_pretrained(repo, target_lang="sna")
    model = Wav2Vec2ForCTC.from_pretrained(repo, target_lang="sna", ignore_mismatched_sizes=True)
    state = load_file(str(adapter_path))
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"  ✓ Загружено {len(state)} тензоров sna-v2 (unexpected={len(unexpected)})", flush=True)
    model = model.to(device).eval()
    silence_hf_warnings(model)

    symbols, blank_id, special_ids = _build_mms_symbols(proc.tokenizer)
    prior = CharacterPrior(prior_path) if prior_path else None

    def infer_and_decode(chunks: list[np.ndarray]) -> tuple[list[str], float]:
        t0 = time.perf_counter()
        texts = []
        for ch in chunks:
            inputs = proc(ch, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.inference_mode():
                logits = model(**inputs).logits[0]
                lp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
            decoded = ctc_beam_decode(
                lp, symbols, blank_id, special_ids, prior=prior, weight=0.15 if prior else 0.0, allow_digits=True
            )
            texts.append(fix_shona(decoded))
        return texts, time.perf_counter() - t0

    v2_texts, t_v2 = infer_and_decode(hp_chunks)
    out = {
        "mms-v2": {
            "repo": f"{repo}+{adapter_path.name}",
            "kind": "asr",
            "texts": v2_texts,
            "compute_s": round(t_v2, 2),
            "vram_mb": peak_vram_mb(),
        }
    }

    if use_gtcrn:
        print("  >>> Прогоняю GTCRN-шумоподавитель + MMS-v2 (A/B против ФВЧ 100 Гц)...", flush=True)
        t_dn = time.perf_counter()
        gtcrn_chunks = denoise_chunks_gtcrn(raw_chunks)
        dn_s = time.perf_counter() - t_dn
        gt_texts, t_gt = infer_and_decode(gtcrn_chunks)
        out["mms-v2-gtcrn"] = {
            "repo": f"gtcrn+{repo}+{adapter_path.name}",
            "kind": "asr",
            "texts": gt_texts,
            "compute_s": round(dn_s + t_gt, 2),
            "vram_mb": peak_vram_mb(),
        }

    del model, proc
    return out


def _run_w2v_bert(repo: str, key: str, hp_chunks: list[np.ndarray]) -> dict[str, dict]:
    import torch
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Загружаю {repo} (fp32 → {device})...", flush=True)
    proc = Wav2Vec2BertProcessor.from_pretrained(repo)
    model = Wav2Vec2BertForCTC.from_pretrained(repo).to(device).eval()
    silence_hf_warnings(model)

    texts = []
    t0 = time.perf_counter()
    for ch in hp_chunks:
        inputs = proc(ch, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
        ids = torch.argmax(logits, dim=-1)[0]
        texts.append(fix_shona(proc.decode(ids).strip()))
    elapsed = time.perf_counter() - t0
    vram = peak_vram_mb()
    del model, proc
    return {
        key: {"repo": repo, "kind": "asr", "texts": texts, "compute_s": round(elapsed, 2), "vram_mb": vram},
    }


def run_w2v_bert_shona(hp_chunks: list[np.ndarray]) -> dict[str, dict]:
    return _run_w2v_bert("badrex/w2v-bert-2.0-shona-asr", "w2v-bert-shona", hp_chunks)


def run_manassehzw_w2v_bert(hp_chunks: list[np.ndarray]) -> dict[str, dict]:
    return _run_w2v_bert("manassehzw/sna-w2v-bert-2.0-asr", "manassehzw-w2v-bert", hp_chunks)


def _whisper_transcribe(model, proc, chunks: list[np.ndarray], device: str, dtype, language: str | None) -> tuple[list[str], float]:
    import torch

    texts = []
    t0 = time.perf_counter()
    for ch in chunks:
        feats = proc.feature_extractor(ch, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        input_features = feats["input_features"].to(device=device, dtype=dtype)
        gen_kw = {"max_new_tokens": 220, "do_sample": False}
        if language is not None:
            gen_kw["language"] = language
            gen_kw["task"] = "transcribe"
        with torch.inference_mode():
            try:
                ids = model.generate(input_features, **gen_kw)
            except Exception:
                # Некоторые дообученные Whisper-чекпоинты не принимают явный language/task.
                ids = model.generate(input_features, max_new_tokens=220, do_sample=False)
        texts.append(proc.batch_decode(ids, skip_special_tokens=True)[0].strip())
    return texts, time.perf_counter() - t0


def _run_whisper_model(repo: str, key: str, hp_chunks: list[np.ndarray], language: str | None) -> dict[str, dict]:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"  Загружаю {repo} ({dtype} → {device})...", flush=True)
    proc = AutoProcessor.from_pretrained(repo)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(repo, dtype=dtype, low_cpu_mem_usage=True).to(device).eval()
    silence_hf_warnings(model)

    texts, elapsed = _whisper_transcribe(model, proc, hp_chunks, device, dtype, language=language)
    vram = peak_vram_mb()
    del model, proc
    return {
        key: {"repo": repo, "kind": "asr", "texts": texts, "compute_s": round(elapsed, 2), "vram_mb": vram},
    }


def run_whisper_small_shona(hp_chunks: list[np.ndarray]) -> dict[str, dict]:
    return _run_whisper_model("Starsm91/whisper-small-shona", "whisper-small-shona", hp_chunks, language="shona")


def run_steja_whisper(hp_chunks: list[np.ndarray]) -> dict[str, dict]:
    return _run_whisper_model("steja/whisper-small-shona", "steja-whisper", hp_chunks, language="shona")


def run_manassehzw_whisper(hp_chunks: list[np.ndarray]) -> dict[str, dict]:
    return _run_whisper_model("manassehzw/sna-whisper-asr", "manassehzw-whisper", hp_chunks, language=None)


def run_omniasr_1b_v2(hp_chunks: list[np.ndarray]) -> dict[str, dict]:
    """Meta omniASR-CTC-1B-v2 INT8 через sherpa-onnx (идентично OfflineOmnilingualAsrCtcModelConfig в APK)."""
    try:
        import sherpa_onnx
    except ImportError as e:
        raise ImportError("Для omniasr-1b-v2 установите sherpa-onnx: pip install sherpa-onnx") from e

    cache_dir = _sherpa_cache_dir("omniasr-1b-v2")
    model_files = list(cache_dir.rglob("model.int8.onnx"))
    token_files = list(cache_dir.rglob("tokens.txt"))
    if not model_files or not token_files:
        archive = _download_file(OMNIASR_V2_URL, cache_dir / "omniasr-1b-v2-int8.tar.bz2", "omniASR-CTC-1B-v2 INT8")
        print(f"  Распаковываю {archive.name}...", flush=True)
        with tarfile.open(archive, "r:bz2") as tf:
            tf.extractall(cache_dir)
        model_files = list(cache_dir.rglob("model.int8.onnx"))
        token_files = list(cache_dir.rglob("tokens.txt"))
    if not model_files or not token_files:
        raise FileNotFoundError(f"В архиве {cache_dir} не найдены model.int8.onnx и tokens.txt")

    recognizer = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
        model=str(model_files[0]),
        tokens=str(token_files[0]),
        num_threads=4,
        provider="cpu",
    )
    texts = []
    t0 = time.perf_counter()
    for ch in hp_chunks:
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, ch.astype(np.float32, copy=False))
        recognizer.decode_stream(stream)
        texts.append(fix_shona((stream.result.text or "").strip()))
    elapsed = time.perf_counter() - t0
    return {
        "omniasr-1b-v2": {
            "repo": "sherpa-onnx/omniASR-CTC-1B-v2-int8",
            "kind": "asr",
            "texts": texts,
            "compute_s": round(elapsed, 2),
            "vram_mb": 0.0,
        }
    }


def run_whisper_v3_turbo(hp_chunks: list[np.ndarray]) -> dict[str, dict]:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    repo = "openai/whisper-large-v3-turbo"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"  Загружаю {repo} ({dtype} → {device})...", flush=True)
    proc = AutoProcessor.from_pretrained(repo)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(repo, dtype=dtype, low_cpu_mem_usage=True).to(device).eval()
    silence_hf_warnings(model)

    texts_sn, t_sn = _whisper_transcribe(model, proc, hp_chunks, device, dtype, language="sn")
    texts_auto, t_auto = _whisper_transcribe(model, proc, hp_chunks, device, dtype, language=None)
    vram = peak_vram_mb()
    del model, proc
    return {
        "whisper-v3-turbo-sn": {"repo": repo, "kind": "asr", "texts": texts_sn, "compute_s": round(t_sn, 2), "vram_mb": vram},
        "whisper-v3-turbo-auto": {"repo": repo, "kind": "asr", "texts": texts_auto, "compute_s": round(t_auto, 2), "vram_mb": vram},
    }


def _build_gemma4_audio_inputs(proc, wav: np.ndarray, prompt_text: str):
    """Защищённый вызов Gemma4Processor для аудио-массива 16 кГц (работает в разных версиях transformers 5.x)."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": wav},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    # Вариант 1: apply_chat_template сразу с tokenize=True
    for extra in ({"enable_thinking": False}, {}):
        try:
            return proc.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                **extra,
            )
        except Exception:
            pass

    # Вариант 2: сначала текстовый шаблон, затем proc(text=..., audio=...) / proc(text=..., audios=...)
    prompt = None
    for extra in ({"enable_thinking": False}, {}):
        try:
            prompt = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **extra)
            break
        except Exception:
            pass
    if prompt is None:
        raise RuntimeError("Gemma4Processor.apply_chat_template не смог собрать промпт.")

    for audio_kw in ({"audio": [wav], "sampling_rate": SAMPLE_RATE}, {"audios": [wav], "sampling_rate": SAMPLE_RATE}, {"audio": wav}):
        try:
            return proc(text=prompt, return_tensors="pt", **audio_kw)
        except Exception:
            pass

    # Вариант 3: временный WAV-файл через "path"
    from scipy.io import wavfile

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)
    try:
        pcm16 = np.clip(np.rint(wav * 32767.0), -32768, 32767).astype(np.int16)
        wavfile.write(tmp_wav, SAMPLE_RATE, pcm16)
        msg_path = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "path": str(tmp_wav)},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        return proc.apply_chat_template(
            msg_path, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        )
    finally:
        tmp_wav.unlink(missing_ok=True)


def run_gemma4_audio(repo: str, prefix: str, hp_chunks: list[np.ndarray]) -> dict[str, dict]:
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Загружаю {repo} (4-bit NF4 → {device})...", flush=True)
    try:
        proc = AutoProcessor.from_pretrained(repo)
    except ImportError as e:
        raise ImportError(
            f"{e}. Установите torchvision с фиксацией текущей версии torch (это автоматически делает run_asr_benchmark.sh)."
        ) from e
    kw = {"low_cpu_mem_usage": True}
    if device == "cuda":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        kw["device_map"] = {"": 0}
    else:
        kw["dtype"] = torch.float32
    model = AutoModelForMultimodalLM.from_pretrained(repo, **kw).eval()
    silence_hf_warnings(model)

    modes = [
        (
            f"{prefix}-asr",
            "asr",
            "Transcribe the following speech segment in Shona exactly as spoken, preserving any English words, names, and numbers. Output ONLY the raw transcription without explanations or quotes.",
        ),
        (
            f"{prefix}-s2t-en",
            "s2t_en",
            "Listen carefully to this Shona speech (which may include English words, numbers, and names) and translate it into clear, accurate, natural English. Output ONLY the English translation without explanations or quotes.",
        ),
        (
            f"{prefix}-s2t-ru",
            "s2t_ru",
            "Listen carefully to this Shona speech (which may include English words, numbers, and names) and translate it directly into clear, accurate, natural Russian. Output ONLY the Russian translation without explanations or quotes.",
        ),
    ]

    results = {}
    float_dtype = torch.bfloat16 if device == "cuda" else torch.float32

    for name, kind, prompt_text in modes:
        outputs_text = []
        t0 = time.perf_counter()
        for ch in hp_chunks:
            inputs = _build_gemma4_audio_inputs(proc, ch, prompt_text)
            moved = {}
            for k, v in inputs.items():
                if hasattr(v, "is_floating_point") and v.is_floating_point():
                    moved[k] = v.to(device=device, dtype=float_dtype)
                elif hasattr(v, "to"):
                    moved[k] = v.to(device=device)
                else:
                    moved[k] = v
            in_len = moved["input_ids"].shape[-1]
            with torch.inference_mode():
                gen = model.generate(**moved, do_sample=False, max_new_tokens=220)
            raw = proc.decode(gen[0][in_len:], skip_special_tokens=True)
            outputs_text.append(clean_llm_output(raw))
        elapsed = time.perf_counter() - t0
        results[name] = {
            "repo": repo,
            "kind": kind,
            "texts": outputs_text,
            "compute_s": round(elapsed, 2),
            "vram_mb": peak_vram_mb(),
        }
        print(f"    {name}: {elapsed:.1f} с", flush=True)

    del model, proc
    return results


# ---------------------------------------------------------------------------
# Сквозной перевод через локальную NLLB-1.3B v4
# ---------------------------------------------------------------------------

def load_nllb_v4(explicit_dir: str | None):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    candidates = []
    if explicit_dir:
        candidates.append(Path(explicit_dir).expanduser().resolve())
    else:
        for rel in ("models/merged-1.3b-pruned", "models/merged-1.3b", "pretrained/nllb-200-distilled-1.3B"):
            for root in candidate_roots():
                p = root / rel
                if p.is_dir() and (p / "config.json").is_file() and p.resolve() not in candidates:
                    candidates.append(p.resolve())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    for path in candidates:
        try:
            tok = AutoTokenizer.from_pretrained(str(path))
            if tok.convert_tokens_to_ids(SNA) == tok.unk_token_id or tok.convert_tokens_to_ids(RUS) == tok.unk_token_id:
                print(f"  [пропуск] {path}: языковые коды не распознаны токенизатором, пробую следующий путь...", flush=True)
                continue
            print(f"  Загружаю NLLB ({path}, {dtype} → {device})...", flush=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(str(path), dtype=dtype, low_cpu_mem_usage=True).to(device).eval()
            silence_hf_warnings(model)
            return model, tok, str(path)
        except Exception as e:
            print(f"  [пропуск] {path}: {e}", flush=True)

    return None, None, None


def nllb_translate_list(model, tok, texts: list[str], src_lang: str, tgt_lang: str, beams: int = 4) -> list[str]:
    import torch

    out_texts = []
    for txt in texts:
        clean = (txt or "").strip()
        if not clean:
            out_texts.append("")
            continue
        tok.src_lang = src_lang
        enc = tok([clean], return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                forced_bos_token_id=tok.convert_tokens_to_ids(tgt_lang),
                num_beams=beams,
                max_new_tokens=220,
                no_repeat_ngram_size=4,
                repetition_penalty=1.15,
            )
        out_texts.append(tok.batch_decode(gen, skip_special_tokens=True)[0].strip())
    return out_texts


# ---------------------------------------------------------------------------
# Формирование отчётов (Markdown, JSON, TXT)
# ---------------------------------------------------------------------------

def build_reports(
    audio_path: Path,
    duration_s: float,
    segments: list[dict],
    nllb_used: str | None,
    entries: dict[str, dict],
) -> tuple[str, str]:
    has_ref_sn = any(s.get("ref_sn") for s in segments)
    has_ref_ru = any(s.get("ref_ru") for s in segments)

    md = []
    md.append("# Бенчмарк ASR-кандидатов для ShonaVoice (реальное аудио в машине + шонглиш)\n")
    md.append(f"- **Аудио:** `{audio_path.name}` ({duration_s:.1f} с, {len(segments)} сегментов)")
    md.append(f"- **Переводчик для сквозной оценки:** `{nllb_used or 'не найден'}`")
    md.append(f"- **Дата замера:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    md.append("## Сводная таблица\n")
    md.append("| Кандидат | Тип | WER ↓ | CER ↓ | Ru `chrF++` (direct) ↑ | Ru `chrF++` (pivot / S2T) ↑ | Doc `chrF++` ↑ | RTF ↓ | VRAM (МБ) | Статус |")
    md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")

    def fmt(val, suffix=""):
        return f"{val}{suffix}" if val is not None else "—"

    for name, data in entries.items():
        if data.get("error"):
            md.append(f"| `{name}` | — | — | — | — | — | — | — | — | ОШИБКА: `{data['error'][:70]}` |")
            continue
        asr_m = data.get("asr_metrics") or {}
        dir_m = data.get("ru_direct_metrics") or {}
        piv_m = data.get("ru_pivot_metrics") or {}
        s2t_m = data.get("ru_s2t_metrics") or {}
        best_piv = piv_m.get("chrf") if piv_m else s2t_m.get("chrf")
        best_doc = max(
            [v for v in (dir_m.get("chrf_doc"), piv_m.get("chrf_doc"), s2t_m.get("chrf_doc")) if v is not None],
            default=None,
        )
        md.append(
            f"| `{name}` | {data.get('kind', '')} | "
            f"{fmt(asr_m.get('wer'), '%')} | {fmt(asr_m.get('cer'), '%')} | "
            f"{fmt(dir_m.get('chrf'))} | {fmt(best_piv)} | {fmt(best_doc)} | "
            f"{fmt(data.get('rtf'))} | {fmt(data.get('vram_mb'))} | OK |"
        )

    md.append("\n## Пофразовое сравнение глазами\n")
    samples = []
    for idx, seg in enumerate(segments):
        hdr = f"### Фрагмент {seg['id']} [{seg['start']:.1f}–{seg['end']:.1f} с]"
        md.append(hdr)
        samples.append(f"\n{'=' * 74}\nФрагмент {seg['id']} [{seg['start']:.1f}–{seg['end']:.1f} с]")
        if has_ref_sn:
            md.append(f"- **REF SHONA:** {seg['ref_sn']}")
            samples.append(f"REF SN: {seg['ref_sn']}")
        if has_ref_ru:
            md.append(f"- **REF RU:** {seg['ref_ru']}")
            samples.append(f"REF RU: {seg['ref_ru']}")
        for name, data in entries.items():
            if data.get("error"):
                continue
            texts = data.get("texts") or []
            ru_dir = data.get("ru_direct") or []
            ru_piv = data.get("ru_pivot") or []
            ru_s2t = data.get("ru_s2t") or []
            src_txt = texts[idx] if idx < len(texts) else ""
            if data["kind"] == "s2t_ru":
                md.append(f"- **`{name}` (S2T→RU):** {src_txt}")
                samples.append(f"  {name:22s} [RU]: {src_txt}")
            elif data["kind"] == "s2t_en":
                ru_txt = ru_s2t[idx] if idx < len(ru_s2t) else ""
                md.append(f"- **`{name}` (EN):** {src_txt}\n  - **→ NLLB RU:** {ru_txt}")
                samples.append(f"  {name:22s} [EN]: {src_txt}")
                if ru_txt:
                    samples.append(f"  {'':22s} [RU]: {ru_txt}")
            else:
                line = f"- **`{name}` (ASR):** {src_txt}"
                if idx < len(ru_piv) and ru_piv[idx]:
                    line += f"\n  - **NLLB pivot:** {ru_piv[idx]}"
                if idx < len(ru_dir) and ru_dir[idx]:
                    line += f"\n  - **NLLB direct:** {ru_dir[idx]}"
                md.append(line)
                samples.append(f"  {name:22s} [SN]: {src_txt}")
                if idx < len(ru_piv) and ru_piv[idx]:
                    samples.append(f"  {'':22s} [PIV]: {ru_piv[idx]}")
                if idx < len(ru_dir) and ru_dir[idx]:
                    samples.append(f"  {'':22s} [DIR]: {ru_dir[idx]}")
        md.append("")

    return "\n".join(md) + "\n", "\n".join(samples) + "\n"


def save_outputs(
    audio_path: Path,
    duration_s: float,
    segments: list[dict],
    nllb_used: str | None,
    entries: dict[str, dict],
) -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    report_md, samples_txt = build_reports(audio_path, duration_s, segments, nllb_used, entries)
    (OUT / "asr-bench-report.md").write_text(report_md, encoding="utf-8")
    (OUT / "asr-bench-samples.txt").write_text(samples_txt, encoding="utf-8")
    (OUT / "asr-bench-results.json").write_text(
        json.dumps(
            {
                "audio": str(audio_path),
                "duration_s": round(duration_s, 2),
                "nllb_dir": nllb_used,
                "segments": segments,
                "results": entries,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return report_md


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    silence_hf_warnings()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", default=None, help="Путь к аудиофайлу (.m4a/.wav/.ogg/.mp3)")
    parser.add_argument("--ref", default=None, help="Путь к asr_benchmark_ref.json")
    parser.add_argument("--prior", default=None, help="Путь к app/src/main/resources/asr_language/sna.json")
    parser.add_argument("--nllb-dir", default=None, help="Путь к локальной NLLB v4 для сквозного перевода")
    parser.add_argument("--models", default=DEFAULT_MODELS, help="Список кандидатов через запятую")
    parser.add_argument("--mms-v2-adapter", default=None, help="Путь к adapter.sna.safetensors (для mms-v2)")
    parser.add_argument("--gtcrn", action="store_true", help="Добавить A/B-тест шумоподавителя GTCRN (mms-v2-gtcrn)")
    parser.add_argument("--include-e4b", action="store_true", help="Добавить google/gemma-4-E4B-it (4-bit)")
    parser.add_argument("--keep-cache", action="store_true", help="Не удалять скачанный кеш HF после замера")
    parser.add_argument("--skip-nllb", action="store_true", help="Пропустить стадию сквозного перевода NLLB")
    args = parser.parse_args()

    ref_path = find_file(args.ref, ["asr_benchmark_ref.json", "training/asr_benchmark_ref.json"])
    ref_data = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path else None

    audio_rel = ref_data["audio_relpath"] if ref_data else "Примеры/WhatsApp Audio 2026-12-09 at 15.50.45.m4a"
    audio_path = find_file(
        args.audio,
        [audio_rel, Path(audio_rel).name, f"../{audio_rel}"],
    )
    if audio_path is None:
        raise SystemExit(
            f"Не найден аудиофайл `{audio_rel}`. Передайте путь флагом --audio /путь/к/файлу.m4a"
        )

    prior_path = find_file(args.prior, ["app/src/main/resources/asr_language/sna.json", "asr_language/sna.json"])

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.include_e4b and "gemma4-e4b" not in models:
        models.append("gemma4-e4b")

    total_steps = len(models) + (1 if not args.skip_nllb else 0) + 1
    step = 0

    step += 1
    banner(step, total_steps, f"Загрузка и подготовка аудио ({audio_path.name})")
    raw_audio = load_audio_16k(audio_path)
    duration_s = raw_audio.size / float(SAMPLE_RATE)
    hp_audio = highpass_100hz(raw_audio, SAMPLE_RATE)
    print(f"  Длительность: {duration_s:.2f} с ({raw_audio.size:,} отсчётов @ 16 кГц)", flush=True)
    print(f"  Prior sna.json: {prior_path or 'не найден'}", flush=True)

    use_ref = bool(ref_data) and (args.audio is None or Path(args.audio).name == Path(audio_rel).name)
    segments = ref_data["segments"] if use_ref else auto_chunk_segments(duration_s)
    print(f"  Сегментов: {len(segments)} ({'эталонная разметка' if use_ref else 'автонарезка по 20 с'})", flush=True)

    raw_chunks = slice_segments(raw_audio, segments)
    hp_chunks = slice_segments(hp_audio, segments)
    total_chunk_s = sum(c.size for c in raw_chunks) / float(SAMPLE_RATE)

    entries: dict[str, dict] = {}
    if use_ref:
        entries["oracle-ref"] = {
            "repo": "human-ref",
            "kind": "oracle",
            "texts": [s["ref_sn"] for s in segments],
            "compute_s": 0.0,
            "rtf": 0.0,
            "vram_mb": 0.0,
        }

    mms_v2_adapter = find_mms_v2_adapter(args.mms_v2_adapter)
    runner_map = {
        "mms-v2": (
            "facebook/mms-1b-all+sna-v2",
            lambda: run_mms_v2(raw_chunks, hp_chunks, prior_path, mms_v2_adapter, use_gtcrn=args.gtcrn),
        ),
        "mms": ("facebook/mms-1b-all", lambda: run_mms(raw_chunks, hp_chunks, prior_path)),
        "w2v-bert-shona": ("badrex/w2v-bert-2.0-shona-asr", lambda: run_w2v_bert_shona(hp_chunks)),
        "manassehzw-w2v-bert": ("manassehzw/sna-w2v-bert-2.0-asr", lambda: run_manassehzw_w2v_bert(hp_chunks)),
        "whisper-small-shona": ("Starsm91/whisper-small-shona", lambda: run_whisper_small_shona(hp_chunks)),
        "steja-whisper": ("steja/whisper-small-shona", lambda: run_steja_whisper(hp_chunks)),
        "manassehzw-whisper": ("manassehzw/sna-whisper-asr", lambda: run_manassehzw_whisper(hp_chunks)),
        "whisper-v3-turbo": ("openai/whisper-large-v3-turbo", lambda: run_whisper_v3_turbo(hp_chunks)),
        "omniasr-1b-v2": ("sherpa-onnx/omniASR-CTC-1B-v2-int8", lambda: run_omniasr_1b_v2(hp_chunks)),
        "gemma4-e2b": ("google/gemma-4-E2B-it", lambda: run_gemma4_audio("google/gemma-4-E2B-it", "gemma4-e2b", hp_chunks)),
        "gemma4-e4b": ("google/gemma-4-E4B-it", lambda: run_gemma4_audio("google/gemma-4-E4B-it", "gemma4-e4b", hp_chunks)),
    }

    ref_sn_list = [s.get("ref_sn", "") for s in segments]
    ref_ru_list = [s.get("ref_ru", "") for s in segments]

    for m in models:
        step += 1
        if m not in runner_map:
            banner(step, total_steps, f"Пропуск неизвестной модели: {m}")
            entries[m] = {"error": f"неизвестный кандидат: {m}"}
            continue
        repo, fn = runner_map[m]
        banner(step, total_steps, f"ASR-кандидат: {m} ({repo})")
        cleanup_gpu()
        try:
            sub = fn()
            for name, rec in sub.items():
                rec["rtf"] = round(rec["compute_s"] / max(0.1, total_chunk_s), 3)
                if use_ref and rec["kind"] == "asr":
                    rec["asr_metrics"] = wer_cer(ref_sn_list, rec["texts"])
                    print(
                        f"  ✓ {name:22s} | WER={rec['asr_metrics']['wer']:5.1f}% | "
                        f"CER={rec['asr_metrics']['cer']:5.1f}% | RTF={rec['rtf']:.3f} | VRAM={rec['vram_mb']} МБ",
                        flush=True,
                    )
                elif use_ref and rec["kind"] == "s2t_ru":
                    rec["ru_s2t_metrics"] = score_ru(ref_ru_list, rec["texts"])
                    print(
                        f"  ✓ {name:22s} | S2T→RU chrF++={rec['ru_s2t_metrics']['chrf']:.2f} "
                        f"(doc={rec['ru_s2t_metrics']['chrf_doc']:.2f}) | RTF={rec['rtf']:.3f}",
                        flush=True,
                    )
                else:
                    print(f"  ✓ {name:22s} | RTF={rec['rtf']:.3f} | VRAM={rec['vram_mb']} МБ", flush=True)
                entries[name] = rec
        except Exception as e:
            print(f"  ✗ Ошибка для {m}: {e}", flush=True)
            traceback.print_exc()
            entries[m] = {"repo": repo, "error": str(e)}
        finally:
            cleanup_gpu()
            if not args.keep_cache:
                cleanup_hf_cache(repo)
            try:
                save_outputs(audio_path, duration_s, segments, None, entries)
            except Exception as save_err:
                print(f"  [!] Не удалось промежуточно сохранить отчёт: {save_err}", flush=True)

    nllb_used = None
    if not args.skip_nllb:
        step += 1
        banner(step, total_steps, "Сквозной перевод всех ASR-выходов через NLLB-1.3B v4")
        cleanup_gpu()
        try:
            nllb_model, nllb_tok, nllb_used = load_nllb_v4(args.nllb_dir)
            if nllb_model is None:
                print("  [!] Локальная модель NLLB не найдена — пропускаю стадию перевода.", flush=True)
            else:
                for name, rec in entries.items():
                    if rec.get("error"):
                        continue
                    kind = rec.get("kind")
                    texts = rec.get("texts") or []
                    if kind in ("asr", "oracle"):
                        ru_dir = nllb_translate_list(nllb_model, nllb_tok, texts, SNA, RUS)
                        en_mid = nllb_translate_list(nllb_model, nllb_tok, texts, SNA, ENG)
                        ru_piv = nllb_translate_list(nllb_model, nllb_tok, en_mid, ENG, RUS)
                        rec["ru_direct"] = ru_dir
                        rec["en_pivot"] = en_mid
                        rec["ru_pivot"] = ru_piv
                        if use_ref:
                            rec["ru_direct_metrics"] = score_ru(ref_ru_list, ru_dir)
                            rec["ru_pivot_metrics"] = score_ru(ref_ru_list, ru_piv)
                            print(
                                f"  → {name:22s} | direct chrF++={rec['ru_direct_metrics']['chrf']:5.2f} | "
                                f"pivot chrF++={rec['ru_pivot_metrics']['chrf']:5.2f} "
                                f"(doc={rec['ru_pivot_metrics']['chrf_doc']:5.2f})",
                                flush=True,
                            )
                    elif kind == "s2t_en":
                        ru_s2t = nllb_translate_list(nllb_model, nllb_tok, texts, ENG, RUS)
                        rec["ru_s2t"] = ru_s2t
                        if use_ref:
                            rec["ru_s2t_metrics"] = score_ru(ref_ru_list, ru_s2t)
                            print(
                                f"  → {name:22s} | EN→NLLB→RU chrF++={rec['ru_s2t_metrics']['chrf']:5.2f} "
                                f"(doc={rec['ru_s2t_metrics']['chrf_doc']:5.2f})",
                                flush=True,
                            )
                del nllb_model, nllb_tok
                cleanup_gpu()
        except Exception as e:
            print(f"  ✗ Ошибка стадии NLLB (ASR-результаты сохранены): {e}", flush=True)
            traceback.print_exc()

    report_md = save_outputs(audio_path, duration_s, segments, nllb_used, entries)

    print("\n" + report_md.split("## Пофразовое сравнение глазами")[0].strip(), flush=True)
    print(f"\nОтчёты сохранены:\n  - {OUT / 'asr-bench-report.md'}\n  - {OUT / 'asr-bench-samples.txt'}\n  - {OUT / 'asr-bench-results.json'}", flush=True)


if __name__ == "__main__":
    main()
