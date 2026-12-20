"""Дообучение Shona-адаптера facebook/mms-1b-all (290 тензоров, 2.23M параметров) на RTX 5070 12 ГБ.

Ключевые свойства:
  - Замораживает весь 1B-ствол (линейные слои энкодера в bfloat16 для экономии VRAM) и обучает
    ТОЛЬКО 290 тензоров адаптера sna + lm_head в float32 (мастер-веса для AdamW).
  - Стартует с уже обученного адаптера Meta (facebook/mms-1b-all, target_lang="sna").
  - На лету применяет реалистичные мобильные/автомобильные аугментации:
    гул двигателя/дороги (35–340 Гц), фоновый шум помещения, изменение скорости (0.90–1.12x),
    эффект телефонного/WhatsApp-канала и продакшн-ФВЧ 100 Гц (как в MmsAsr.kt).
  - Использует динамический батчинг по длительности (LengthBucketBatchSampler) без OOM
    даже на 25–30 сек клипах WaxalNLP, и явный float32 CTC loss с защитой от NaN/Inf.
  - Выбирает лучший чекпоинт СТРОГО по 0.5 * val_waxal_cer + 0.5 * val_fleurs_cer
    (без утечек с test и реальной автозаписью) и сохраняет адаптер сразу в двух форматах:
      * adapter.sna.safetensors (Hugging Face / PyTorch)
      * adapter.sna.npz         (OpenVoiceOS / ONNX baker для asr_03_export_onnx.py)

Запуск:
  python scripts/asr_02_train_mms.py --work-dir /mnt/e/shona-asr --epochs 4
  python scripts/asr_02_train_mms.py --work-dir /mnt/e/shona-asr --epochs 4 --resume
"""
import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import progress_bar, silence_hf_warnings  # noqa: E402

SAMPLE_RATE = 16000
MMS_RECEPTIVE_FIELD = 400
MMS_STRIDE = 320
MMS_REPO = "facebook/mms-1b-all"


# ---------------------------------------------------------------------------
# Метрики (идентичны tools/verify_shona_asr.py и 10_benchmark_asr.py)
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


def mms_frame_count(num_samples: int) -> int:
    if num_samples < MMS_RECEPTIVE_FIELD:
        return 0
    return 1 + (num_samples - MMS_RECEPTIVE_FIELD) // MMS_STRIDE


# ---------------------------------------------------------------------------
# Чистые numpy/scipy аудио-аугментации (реалистичный автомобиль / телефон / WhatsApp)
# ---------------------------------------------------------------------------

def apply_hp100(wav: np.ndarray, sr: int = SAMPLE_RATE, cutoff_hz: float = 100.0) -> np.ndarray:
    """Точный 4-й порядок Butterworth ФВЧ 100 Гц + мягкая нормализация (как в MmsAsr.kt)."""
    x = np.asarray(wav, dtype=np.float32)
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


def _mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    sig_rms = float(np.sqrt(np.mean(signal * signal))) + 1e-8
    noi_rms = float(np.sqrt(np.mean(noise * noise))) + 1e-8
    target_noi_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    return (signal + noise * (target_noi_rms / noi_rms)).astype(np.float32)


def apply_speed_perturb(wav: np.ndarray, rng: np.random.Generator, low: float = 0.90, high: float = 1.12) -> np.ndarray:
    """Ускорение/замедление речи 0.90x–1.12x (быстрые живые носители шона)."""
    x = np.asarray(wav, dtype=np.float32)
    if x.size < MMS_RECEPTIVE_FIELD:
        return x
    speed = float(rng.uniform(low, high))
    if abs(speed - 1.0) < 0.015:
        return x
    new_len = max(MMS_RECEPTIVE_FIELD, int(round(x.size / speed)))
    old_idx = np.linspace(0.0, x.size - 1, num=new_len, dtype=np.float64)
    out = np.interp(old_idx, np.arange(x.size, dtype=np.float64), x.astype(np.float64))
    return out.astype(np.float32)


def add_car_rumble(wav: np.ndarray, rng: np.random.Generator, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Синтетический низкочастотный гул салона автомобиля/дороги (35–340 Гц + гармоники)."""
    x = np.asarray(wav, dtype=np.float32)
    n = x.size
    if n < 64:
        return x
    white = rng.standard_normal(n).astype(np.float32)
    # Brown/low-pass шум дороги + салона
    rumble = np.cumsum(white).astype(np.float32)
    rumble = rumble - float(np.mean(rumble))
    try:
        from scipy.signal import butter, sosfilt

        lp_hz = float(rng.uniform(220.0, 340.0))
        hp_hz = float(rng.uniform(30.0, 55.0))
        sos = butter(3, [hp_hz, lp_hz], btype="bandpass", fs=sr, output="sos")
        rumble = sosfilt(sos, rumble).astype(np.float32)
    except Exception:
        pass

    # 1–2 гармоники двигателя (55–135 Гц)
    t = np.arange(n, dtype=np.float32) / float(sr)
    f0 = float(rng.uniform(55.0, 120.0))
    phase1 = float(rng.uniform(0.0, 2.0 * math.pi))
    phase2 = float(rng.uniform(0.0, 2.0 * math.pi))
    engine = np.sin(2.0 * math.pi * f0 * t + phase1) + 0.45 * np.sin(4.0 * math.pi * f0 * t + phase2)
    rumble_std = float(np.std(rumble)) + 1e-8
    noise = (rumble / rumble_std) + float(rng.uniform(0.15, 0.45)) * engine.astype(np.float32)
    snr_db = float(rng.uniform(6.0, 24.0))
    return _mix_at_snr(x, noise, snr_db)


def add_ambient_noise(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Широкополосный/розовый шум помещения или микрофона (SNR 12–30 дБ)."""
    x = np.asarray(wav, dtype=np.float32)
    n = x.size
    if n < 32:
        return x
    white = rng.standard_normal(n).astype(np.float32)
    if rng.random() < 0.6:
        # Приближённый розовый шум (1/f спад в частотной области)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
        scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
        noise = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    else:
        noise = white
    snr_db = float(rng.uniform(12.0, 30.0))
    return _mix_at_snr(x, noise, snr_db)


def apply_channel_effect(wav: np.ndarray, rng: np.random.Generator, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Имитация телефонного/WhatsApp-канала: срез верхов 3.4–6.0 кГц + gain + мягкий клиппинг."""
    x = np.asarray(wav, dtype=np.float32)
    if x.size < 64:
        return x
    try:
        from scipy.signal import butter, sosfilt

        lp_hz = float(rng.uniform(3400.0, 6200.0))
        sos = butter(4, lp_hz, btype="lowpass", fs=sr, output="sos")
        x = sosfilt(sos, x).astype(np.float32)
    except Exception:
        pass
    gain = float(rng.uniform(0.25, 1.25))
    x = x * gain
    if rng.random() < 0.35:
        drive = float(rng.uniform(1.1, 1.8))
        x = (np.tanh(x * drive) / math.tanh(drive)).astype(np.float32)
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def augment_audio(wav: np.ndarray, text_len: int, rng: np.random.Generator) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    if rng.random() < 0.35:
        cand = apply_speed_perturb(x, rng)
        if mms_frame_count(cand.size) >= max(10, int(text_len * 1.25)):
            x = cand
    if rng.random() < 0.45:
        x = add_car_rumble(x, rng)
    if rng.random() < 0.35:
        x = add_ambient_noise(x, rng)
    if rng.random() < 0.30:
        x = apply_channel_effect(x, rng)
    if rng.random() < 0.75:
        x = apply_hp100(x)
    if not np.all(np.isfinite(x)):
        return np.asarray(wav, dtype=np.float32)
    return x


def normalize_waveform(wav: np.ndarray) -> np.ndarray:
    """Нормализация (x - mean) / sqrt(var + 1e-7) — 1-в-1 как Wav2Vec2FeatureExtractor и OpenVoiceOS ONNX."""
    x = np.asarray(wav, dtype=np.float32)
    mean = float(np.mean(x))
    var = float(np.var(x))
    return ((x - mean) / math.sqrt(var + 1e-7)).astype(np.float32)


# ---------------------------------------------------------------------------
# Динамический батчинг по длительности (LengthBucketBatchSampler)
# ---------------------------------------------------------------------------

class LengthBucketBatchSampler:
    """Группирует клипы по длительности с джиттером и пакует батчи по бюджету секунд."""

    def __init__(
        self,
        durations: list[float],
        max_batch_sec: float = 32.0,
        max_batch_size: int = 4,
        jitter: float = 0.12,
        seed: int = 42,
    ):
        self.durations = list(durations)
        self.max_batch_sec = float(max_batch_sec)
        self.max_batch_size = int(max_batch_size)
        self.jitter = float(jitter)
        self.seed = int(seed)
        self.epoch = 0
        self._cached_batches = self._build_batches(seed)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)
        self._cached_batches = self._build_batches(self.seed + self.epoch * 1009)

    def _build_batches(self, seed: int) -> list[list[int]]:
        rng = random.Random(seed)
        order = sorted(
            range(len(self.durations)),
            key=lambda i: self.durations[i] * rng.uniform(1.0 - self.jitter, 1.0 + self.jitter),
        )
        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max_dur = 0.0
        for idx in order:
            d = float(self.durations[idx])
            next_max = max(cur_max_dur, d)
            if cur and (len(cur) >= self.max_batch_size or next_max * (len(cur) + 1) > self.max_batch_sec):
                batches.append(cur)
                cur = [idx]
                cur_max_dur = d
            else:
                cur.append(idx)
                cur_max_dur = next_max
        if cur:
            batches.append(cur)
        rng.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self._cached_batches)

    def __len__(self) -> int:
        return len(self._cached_batches)


# ---------------------------------------------------------------------------
# Загрузка манифестов, Dataset и Collate
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_flac_or_audio(path: str | Path) -> np.ndarray:
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        from scipy.signal import resample_poly

        g = math.gcd(int(sr), SAMPLE_RATE)
        wav = resample_poly(wav, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    return np.asarray(wav, dtype=np.float32)


def build_char_maps(tokenizer) -> tuple[dict[str, int], list[str], int]:
    vocab = tokenizer.get_vocab()
    vocab_size = max(vocab.values()) + 1
    delim = getattr(tokenizer, "word_delimiter_token", "|") or "|"
    blank_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    char_to_id: dict[str, int] = {}
    id_to_char = [""] * vocab_size
    for sym, idx in vocab.items():
        ch = " " if sym == delim else sym
        if idx < vocab_size:
            id_to_char[idx] = ch
        if len(ch) == 1:
            char_to_id[ch] = idx
    return char_to_id, id_to_char, int(blank_id)


def encode_text(text: str, char_to_id: dict[str, int]) -> list[int]:
    ids = []
    for ch in text:
        cid = char_to_id.get(ch)
        if cid is not None:
            ids.append(cid)
    return ids


def greedy_ctc_decode(pred_ids: np.ndarray, id_to_char: list[str], blank_id: int = 0) -> str:
    out = []
    prev = -1
    special = {blank_id, 1, 2, 3}
    for idx in pred_ids:
        i = int(idx)
        if i != prev and i not in special and 0 <= i < len(id_to_char):
            out.append(id_to_char[i])
        prev = i
    return re.sub(r" +", " ", "".join(out).strip())


def make_dataset_and_collate(rows: list[dict], char_to_id: dict[str, int], augment: bool, base_seed: int):
    import torch
    from torch.utils.data import Dataset

    class ShonaAsrDataset(Dataset):
        def __init__(self):
            self.rows = rows
            self.augment = augment

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, idx: int):
            r = self.rows[idx]
            wav = load_flac_or_audio(r["audio"])
            txt = r["text"]
            if self.augment:
                rng = np.random.default_rng((base_seed + idx * 1000003 + os.getpid() * 97 + random.randint(0, 10**9)) & 0xFFFFFFFF)
                wav = augment_audio(wav, len(txt), rng)
            wav = normalize_waveform(wav)
            target_ids = encode_text(txt, char_to_id)
            return wav, target_ids, txt, r["source"]

    def collate_fn(batch):
        max_len = max(item[0].size for item in batch)
        bs = len(batch)
        input_values = torch.zeros((bs, max_len), dtype=torch.float32)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        targets_flat: list[int] = []
        target_lengths: list[int] = []
        texts: list[str] = []
        sources: list[str] = []
        for i, (wav, tids, txt, src) in enumerate(batch):
            n = wav.size
            input_values[i, :n] = torch.from_numpy(wav)
            attention_mask[i, :n] = 1
            targets_flat.extend(tids)
            target_lengths.append(len(tids))
            texts.append(txt)
            sources.append(src)
        return {
            "input_values": input_values,
            "attention_mask": attention_mask,
            "targets": torch.tensor(targets_flat, dtype=torch.long),
            "target_lengths": torch.tensor(target_lengths, dtype=torch.long),
            "texts": texts,
            "sources": sources,
        }

    return ShonaAsrDataset(), collate_fn


# ---------------------------------------------------------------------------
# Модель, сохранение адаптера, валидация
# ---------------------------------------------------------------------------

def load_mms_for_training(device: str):
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    print(f"  Загружаю {MMS_REPO} (стартовый адаптер sna → {device})...", flush=True)
    processor = AutoProcessor.from_pretrained(MMS_REPO, target_lang="sna")
    processor.tokenizer.set_target_lang("sna")
    model = Wav2Vec2ForCTC.from_pretrained(MMS_REPO, target_lang="sna", ignore_mismatched_sizes=True)
    silence_hf_warnings(model)

    # Настройки регуляризации и CTC
    model.config.ctc_zero_infinity = True
    model.config.ctc_loss_reduction = "mean"
    model.config.mask_time_prob = 0.05
    model.config.mask_time_length = 10
    model.config.mask_feature_prob = 0.04
    model.config.mask_feature_length = 10
    model.config.attention_dropout = 0.0
    model.config.hidden_dropout = 0.05
    model.config.feat_proj_dropout = 0.05
    model.config.final_dropout = 0.05
    model.config.layerdrop = 0.0

    # Явная заморозка всего ствола и разморозка ТОЛЬКО 290 тензоров адаптера + lm_head
    for p in model.parameters():
        p.requires_grad = False

    trainable: list[tuple[str, torch.nn.Parameter]] = []
    for name, p in model.named_parameters():
        if "adapter_layer" in name or name.startswith("lm_head."):
            p.requires_grad = True
            trainable.append((name, p))

    assert len(trainable) == 290, f"Ожидалось 290 обучаемых тензоров адаптера, получено {len(trainable)}"
    total_trainable = sum(p.numel() for _, p in trainable)
    assert 2_200_000 <= total_trainable <= 2_300_000, f"Неожиданное число обучаемых параметров: {total_trainable}"

    # Переносим на GPU: тяжёлые замороженные проекции энкодера в bfloat16 (экономия ~1.9 ГБ VRAM),
    # а нормы, feature_extractor и все 290 обучаемых параметров оставляем в float32.
    model.to(device)
    if device == "cuda":
        for name, p in model.named_parameters():
            if not p.requires_grad and name.startswith("wav2vec2.encoder.layers.") and ".layer_norm." not in name and ".final_layer_norm." not in name:
                p.data = p.data.to(torch.bfloat16)

    # Включаем gradient checkpointing + гарантируем requires_grad на входе энкодера
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def _ensure_grad_hook(_module, _inp, output):
        if not model.training:
            return output
        if isinstance(output, tuple):
            h = output[0]
            if isinstance(h, torch.Tensor) and not h.requires_grad:
                h = h.detach().requires_grad_(True)
                return (h,) + output[1:]
        elif isinstance(output, torch.Tensor) and not output.requires_grad:
            return output.detach().requires_grad_(True)
        return output

    model.wav2vec2.feature_projection.register_forward_hook(_ensure_grad_hook)

    print(
        f"  ✓ Заморожено: {sum(p.numel() for p in model.parameters() if not p.requires_grad) / 1e6:.1f}M | "
        f"Обучается: {total_trainable / 1e6:.2f}M ({len(trainable)} тензоров)",
        flush=True,
    )
    return model, processor, trainable


def extract_adapter_state_dict(model) -> dict:
    """Извлекает ровно 290 float32 CPU-тензоров адаптера sna + lm_head."""
    state = {}
    for name, p in model.named_parameters():
        if "adapter_layer" in name or name.startswith("lm_head."):
            state[name] = p.detach().to("cpu", dtype=__import__("torch").float32).contiguous()
    assert len(state) == 290, f"Ожидалось 290 тензоров адаптера, получено {len(state)}"
    return state


def save_adapter(model, out_dir: Path, meta: dict):
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    state = extract_adapter_state_dict(model)

    st_tmp = out_dir / "adapter.sna.safetensors.tmp"
    st_dst = out_dir / "adapter.sna.safetensors"
    save_file(state, str(st_tmp))
    os.replace(st_tmp, st_dst)

    npz_dict = {k: v.numpy().astype(np.float32, copy=False) for k, v in state.items()}
    npz_dict["vocab_size"] = np.array(65, dtype=np.int64)
    npz_tmp = out_dir / "adapter.sna.tmp.npz"
    npz_dst = out_dir / "adapter.sna.npz"
    np.savez(str(npz_tmp), **npz_dict)
    os.replace(npz_tmp, npz_dst)

    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluate_val(model, val_rows: list[dict], id_to_char: list[str], blank_id: int, device: str) -> dict:
    import torch

    model.eval()
    refs_by_src: dict[str, list[str]] = {}
    hyps_by_src: dict[str, list[str]] = {}

    with torch.inference_mode():
        for r in val_rows:
            wav = normalize_waveform(load_flac_or_audio(r["audio"]))
            iv = torch.from_numpy(wav).unsqueeze(0).to(device)
            am = torch.ones_like(iv, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(input_values=iv, attention_mask=am).logits[0]
            pred_ids = torch.argmax(logits.float(), dim=-1).cpu().numpy()
            hyp = greedy_ctc_decode(pred_ids, id_to_char, blank_id=blank_id)
            src = r["source"]
            refs_by_src.setdefault(src, []).append(r["text"])
            hyps_by_src.setdefault(src, []).append(hyp)

    res = {}
    for src in sorted(refs_by_src.keys()):
        res[src] = compute_wer_cer(refs_by_src[src], hyps_by_src[src])
    wax_cer = res.get("waxal", {}).get("cer", 100.0)
    flr_cer = res.get("fleurs", {}).get("cer", wax_cer)
    res["composite_cer"] = round(0.5 * wax_cer + 0.5 * flr_cer, 3)
    return res


def load_car_audio_segments(car_audio_path: Path | None, ref_json_path: Path | None) -> list[tuple[np.ndarray, str]]:
    if not car_audio_path or not car_audio_path.is_file() or not ref_json_path or not ref_json_path.is_file():
        return []
    from importlib.util import module_from_spec, spec_from_file_location

    # Используем load_audio_16k из 10_benchmark_asr.py (поддерживает .m4a через PyAV/ffmpeg)
    bench_py = SCRIPT_DIR / "10_benchmark_asr.py"
    if bench_py.is_file():
        spec = spec_from_file_location("_bench_asr_helper", str(bench_py))
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        audio = mod.load_audio_16k(car_audio_path)
    else:
        audio = load_flac_or_audio(car_audio_path)

    ref_data = json.loads(ref_json_path.read_text(encoding="utf-8"))
    segs = []
    for s in ref_data.get("segments", []):
        st = max(0, int(round(s["start"] * SAMPLE_RATE)))
        en = min(audio.size, int(round(s["end"] * SAMPLE_RATE)))
        if en > st + MMS_RECEPTIVE_FIELD and s.get("ref_sn"):
            segs.append((apply_hp100(audio[st:en]), s["ref_sn"]))
    return segs


def evaluate_car_diagnostic(model, car_segs: list[tuple[np.ndarray, str]], id_to_char: list[str], blank_id: int, device: str) -> dict | None:
    if not car_segs:
        return None
    import torch

    model.eval()
    refs, hyps = [], []
    with torch.inference_mode():
        for wav, ref in car_segs:
            iv = torch.from_numpy(normalize_waveform(wav)).unsqueeze(0).to(device)
            am = torch.ones_like(iv, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(input_values=iv, attention_mask=am).logits[0]
            pred_ids = torch.argmax(logits.float(), dim=-1).cpu().numpy()
            hyps.append(greedy_ctc_decode(pred_ids, id_to_char, blank_id=blank_id))
            refs.append(ref)
    return compute_wer_cer(refs, hyps)


def find_default_file(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.is_file():
            return p
    return None


def ensure_linux_tmpdir():
    """Защита для WSL2: AF_UNIX-сокеты PyTorch DataLoader не работают на /mnt/* (NTFS/9p → Errno 95)."""
    import tempfile

    tmpdir = os.environ.get("TMPDIR", "")
    if tmpdir.startswith("/mnt/"):
        os.environ.pop("TMPDIR", None)
        tempfile.tempdir = None


def main():
    ensure_linux_tmpdir()
    parser = argparse.ArgumentParser(description="Дообучение Shona-адаптера facebook/mms-1b-all")
    parser.add_argument("--work-dir", type=Path, default=Path("/mnt/e/shona-asr"), help="Рабочая папка на диске E:")
    parser.add_argument("--epochs", type=int, default=4, help="Число эпох (по умолчанию 4)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Пиковый learning rate для AdamW")
    parser.add_argument("--min-lr", type=float, default=1e-5, help="Минимальный learning rate")
    parser.add_argument("--warmup-ratio", type=float, default=0.08, help="Доля шагов warmup")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--effective-batch", type=int, default=32, help="Эффективный размер батча (клипов)")
    parser.add_argument("--max-batch-sec", type=float, default=32.0, help="Бюджет секунд аудио в одном микробатче")
    parser.add_argument("--max-batch-size", type=int, default=4, help="Макс. клипов в микробатче")
    parser.add_argument("--eval-per-epoch", type=int, default=2, help="Сколько раз за эпоху запускать валидацию")
    parser.add_argument("--num-workers", type=int, default=2, help="Воркеры DataLoader")
    parser.add_argument("--seed", type=int, default=42, help="Seed")
    parser.add_argument("--resume", action="store_true", help="Продолжить с последнего чекпоинта last/last_state.pt")
    parser.add_argument("--car-audio", type=str, default=None, help="Путь к реальной автозаписи (только диагностика)")
    parser.add_argument("--ref-json", type=str, default=None, help="Путь к asr_benchmark_ref.json")
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    work_dir = args.work_dir.expanduser().resolve()
    manifests_dir = work_dir / "data" / "manifests"
    model_dir = work_dir / "models" / "mms-sna-v2"
    best_dir = model_dir / "best"
    last_dir = model_dir / "last"
    model_dir.mkdir(parents=True, exist_ok=True)

    train_manifest = manifests_dir / "train.jsonl"
    val_manifest = manifests_dir / "val.jsonl"
    if not train_manifest.is_file() or not val_manifest.is_file():
        raise SystemExit(f"Нет манифестов в {manifests_dir}. Сначала запустите asr_01_prepare_data.py")

    raw_train = read_jsonl(train_manifest)
    val_rows = read_jsonl(val_manifest)

    # Раскрываем веса источников (fleurs x2, kittech x2)
    expanded_train: list[dict] = []
    for r in raw_train:
        w = max(1, int(r.get("weight", 1)))
        for _ in range(w):
            expanded_train.append(r)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Дообучение MMS-1B-all (адаптер sna) | device={device} ===", flush=True)
    print(
        f"  train: {len(raw_train)} уник. ({len(expanded_train)} с весами), "
        f"{sum(r['duration'] for r in expanded_train) / 3600.0:.2f} ч/эпоху | "
        f"val: {len(val_rows)} клипов",
        flush=True,
    )

    model, processor, trainable_named = load_mms_for_training(device)
    trainable_params = [p for _, p in trainable_named]
    char_to_id, id_to_char, blank_id = build_char_maps(processor.tokenizer)

    # Диагностическая автозапись (не используется при выборе best!)
    repo_root = SCRIPT_DIR.parent.parent
    car_audio = Path(args.car_audio) if args.car_audio else find_default_file([
        repo_root / "Примеры" / "WhatsApp Audio 2026-12-09 at 15.50.45.m4a",
        Path("/mnt/f/Projects/02 Личное/08 Переводчик Шона/Примеры/WhatsApp Audio 2026-12-09 at 15.50.45.m4a"),
    ])
    ref_json = Path(args.ref_json) if args.ref_json else find_default_file([
        Path.cwd() / "asr_benchmark_ref.json",
        SCRIPT_DIR.parent / "asr_benchmark_ref.json",
    ])
    car_segs = load_car_audio_segments(car_audio, ref_json)
    if car_segs:
        print(f"  Диагностика автозаписи: подключено {len(car_segs)} сегментов ({car_audio.name})", flush=True)

    train_ds, collate_fn = make_dataset_and_collate(expanded_train, char_to_id, augment=True, base_seed=args.seed)
    durations = [float(r["duration"]) for r in expanded_train]
    batch_sampler = LengthBucketBatchSampler(
        durations=durations,
        max_batch_sec=args.max_batch_sec,
        max_batch_size=args.max_batch_size,
        seed=args.seed,
    )

    est_steps_per_epoch = max(1, int(math.ceil(len(expanded_train) / args.effective_batch)))
    total_opt_steps = est_steps_per_epoch * args.epochs
    warmup_steps = max(10, int(total_opt_steps * args.warmup_ratio))

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(0.05, float(step + 1) / float(warmup_steps))
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
        cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
        min_ratio = args.min_lr / args.lr
        return min_ratio + (1.0 - min_ratio) * cos_val

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 0
    global_step = 0
    best_score = float("inf")
    history: list[dict] = []
    t_start = time.monotonic()

    last_ckpt = last_dir / "last_state.pt"
    if args.resume and last_ckpt.is_file():
        print(f"  Восстанавливаю состояние из {last_ckpt}...", flush=True)
        ckpt = torch.load(str(last_ckpt), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["adapter"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        best_score = float(ckpt.get("best_score", float("inf")))
        history = list(ckpt.get("history", []))
        print(f"  ✓ Продолжаем с эпохи {start_epoch + 1}/{args.epochs}, step={global_step}, best_cer={best_score:.2f}%", flush=True)

    def run_eval_and_save(tag: str, epoch_float: float, epoch_idx: int, train_loss: float | None):
        nonlocal best_score
        ev_t0 = time.monotonic()
        val_metrics = evaluate_val(model, val_rows, id_to_char, blank_id, device)
        car_metrics = evaluate_car_diagnostic(model, car_segs, id_to_char, blank_id, device)
        ev_s = round(time.monotonic() - ev_t0, 1)

        score = val_metrics["composite_cer"]
        improved = score < best_score
        if improved:
            best_score = score
            save_adapter(
                model,
                best_dir,
                {
                    "tag": tag,
                    "epoch": round(epoch_float, 2),
                    "global_step": global_step,
                    "val_metrics": val_metrics,
                    "car_diagnostic": car_metrics,
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
            )

        rec = {
            "tag": tag,
            "epoch": round(epoch_float, 2),
            "global_step": global_step,
            "lr": round(scheduler.get_last_lr()[0], 7),
            "train_loss": round(train_loss, 4) if train_loss is not None else None,
            "val": val_metrics,
            "car_diagnostic": car_metrics,
            "is_best": improved,
            "eval_sec": ev_s,
            "elapsed_min": round((time.monotonic() - t_start) / 60.0, 1),
        }
        history.append(rec)

        wax = val_metrics.get("waxal", {})
        flr = val_metrics.get("fleurs", {})
        car_str = (
            f" | car(diag) WER={car_metrics['wer']:.1f}% CER={car_metrics['cer']:.1f}%"
            if car_metrics
            else ""
        )
        star = " ★ NEW BEST" if improved else ""
        print(
            f"  [EVAL {tag}] waxal WER={wax.get('wer', 0):.2f}% CER={wax.get('cer', 0):.2f}% | "
            f"fleurs WER={flr.get('wer', 0):.2f}% CER={flr.get('cer', 0):.2f}% | "
            f"comp_CER={score:.2f}%{car_str} ({ev_s}s){star}",
            flush=True,
        )

        # Сохраняем last_state.pt и статистику
        last_dir.mkdir(parents=True, exist_ok=True)
        tmp_pt = last_dir / "last_state.pt.tmp"
        torch.save(
            {
                "adapter": extract_adapter_state_dict(model),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch_idx,
                "global_step": global_step,
                "best_score": best_score,
                "history": history,
            },
            str(tmp_pt),
        )
        os.replace(tmp_pt, last_ckpt)

        peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device == "cuda" else 0.0
        stats_payload = {
            "model": MMS_REPO,
            "epochs": args.epochs,
            "lr": args.lr,
            "effective_batch": args.effective_batch,
            "best_composite_cer": best_score,
            "peak_vram_mb": peak_vram,
            "elapsed_min": round((time.monotonic() - t_start) / 60.0, 1),
            "history": history,
        }
        (model_dir / "train_stats.json").write_text(
            json.dumps(stats_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        model.train()

    # Baseline до обучения (если не --resume)
    if start_epoch == 0 and global_step == 0:
        print("\n>>> Оценка базового адаптера (Epoch 0, до обучения)...", flush=True)
        run_eval_and_save("epoch-0.0", 0.0, 0, None)

    for epoch in range(start_epoch, args.epochs):
        batch_sampler.set_epoch(epoch)
        loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            pin_memory=(device == "cuda"),
            collate_fn=collate_fn,
            persistent_workers=False,
        )
        total_mb = len(loader)
        eval_points = set()
        if args.eval_per_epoch >= 2:
            for k in range(1, args.eval_per_epoch):
                eval_points.add(int(round(total_mb * k / args.eval_per_epoch)))

        model.train()
        optimizer.zero_grad(set_to_none=True)
        accum_samples = 0
        running_loss = 0.0
        running_count = 0
        skipped_batches = 0
        ep_t0 = time.monotonic()
        last_log_t = ep_t0

        print(f"\n--- Эпоха {epoch + 1}/{args.epochs} ({total_mb} микробатчей) ---", flush=True)
        for mb_idx, batch in enumerate(loader, 1):
            iv = batch["input_values"].to(device, non_blocking=True)
            am = batch["attention_mask"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device, non_blocking=True)
            bs = iv.size(0)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(input_values=iv, attention_mask=am).logits

            # Явный float32 CTC loss (максимальная численная стабильность)
            log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
            input_lengths = model._get_feat_extract_output_lengths(am.sum(dim=-1)).to(torch.long)

            if torch.any(input_lengths < target_lengths) or torch.any(target_lengths <= 0):
                skipped_batches += 1
                continue

            loss = F.ctc_loss(
                log_probs,
                targets,
                input_lengths,
                target_lengths,
                blank=blank_id,
                reduction="mean",
                zero_infinity=True,
            )
            if not torch.isfinite(loss) or loss.item() <= 0.0:
                skipped_batches += 1
                continue

            scaled_loss = loss * (float(bs) / float(args.effective_batch))
            scaled_loss.backward()

            running_loss += loss.item() * bs
            running_count += bs
            accum_samples += bs

            if accum_samples >= args.effective_batch or mb_idx == total_mb:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_samples = 0
                global_step += 1

            now = time.monotonic()
            if (now - last_log_t >= 20.0) or mb_idx == total_mb:
                avg_loss = running_loss / max(1, running_count)
                lr_now = scheduler.get_last_lr()[0]
                bar = progress_bar(mb_idx, total_mb, width=18)
                el_m = (now - ep_t0) / 60.0
                eta_m = el_m * (total_mb - mb_idx) / max(1, mb_idx)
                print(
                    f"  ep {epoch + 1}/{args.epochs} {bar} step={global_step:4d} "
                    f"loss={avg_loss:.4f} lr={lr_now:.2e} skip={skipped_batches} "
                    f"({el_m:.1f}m, ETA {eta_m:.1f}m)",
                    flush=True,
                )
                last_log_t = now

            if mb_idx in eval_points:
                ep_frac = epoch + (mb_idx / float(total_mb))
                avg_loss = running_loss / max(1, running_count)
                run_eval_and_save(f"epoch-{ep_frac:.2f}", ep_frac, epoch, avg_loss)

        avg_loss = running_loss / max(1, running_count)
        run_eval_and_save(f"epoch-{epoch + 1}.0", float(epoch + 1), epoch + 1, avg_loss)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"\n=== ОБУЧЕНИЕ ЗАВЕРШЕНО! Лучший адаптер сохранён в {best_dir} (comp_CER={best_score:.2f}%) ===", flush=True)


if __name__ == "__main__":
    main()
