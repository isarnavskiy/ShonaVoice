"""Контрольная проверка Meta omniASR-CTC v2 INT8 (1B vs 300M) против боевого MMS-1B v2.

Запускается в ~/venvs/train на домашнем ПК (WSL2, ~8–10 минут):
  1. Проверяет omniASR-1B-v2 INT8 (750 МБ архив) и omniASR-300M-v2 INT8 (278 МБ архив)
     на одних и тех же независимых сплитах против mms-v2:
       - Официальный FLEURS test (32 клипа из docs/quality/shona-asr.json);
       - Выборка FLEURS test (по умолчанию 200 клипов, seed=42; --max-fleurs 0 для всех 925);
       - Выборка WaxalNLP test (по умолчанию 200 клипов, seed=42; --max-waxal 0 для всех 1 749).
  2. На реальной шумной автозаписи WhatsApp (12 сегментов) сравнивает:
       - Предобработку: raw vs HP100 vs GTCRN (523 КБ);
       - Постобработку: raw-выход vs fix_shona_omni (2 wo -> two, 5 ive -> five, kurasia -> kuRussia и др.);
       - Сквозной перевод через локальную NLLB-1.3B v4 (direct и pivot: chrF++, Doc chrF++, BLEU).
  3. Печатает точный размер распакованных model.int8.onnx + tokens.txt и CPU RTF для Android.

Отчёты сохраняются в $WORK_DIR/out/ и копируются в training/out/omniasr-eval/.

Запуск из ~/shona-mt:
  python scripts/asr_06_eval_omniasr.py --work-dir /mnt/e/shona-asr
"""
import argparse
import gc
import importlib.util
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from asr_03_export_onnx import (  # noqa: E402
    CharacterPrior,
    SAMPLE_RATE,
    compute_wer_cer,
    ctc_beam_decode,
    fix_shona,
    highpass_100hz,
    load_audio_wav_or_any,
)
from common import ENG, RUS, SNA, format_with_context, progress_bar, silence_hf_warnings  # noqa: E402

OMNIASR_SPECS = {
    "1b": {
        "label": "omniASR-1B-v2",
        "cache_subdir": "omniasr-1b-v2",
        "archive_name": "omniasr-1b-v2-int8.tar.bz2",
        "url": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
            "sherpa-onnx-omnilingual-asr-1600-languages-1B-ctc-v2-int8-2026-02-05.tar.bz2"
        ),
    },
    "300m": {
        "label": "omniASR-300M-v2",
        "cache_subdir": "omniasr-300m-v2",
        "archive_name": "omniasr-300m-v2-int8.tar.bz2",
        "url": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
            "sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-v2-int8-2026-02-05.tar.bz2"
        ),
    },
}

GTCRN_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx"

# Точечные бесколлизионные правки артефактов omniASR (проверяются на автозаписи и FLEURS/Waxal)
_OMNI_TWO = re.compile(r"(?<![A-Za-z])2\s+wo(?![A-Za-z])", re.IGNORECASE)
_OMNI_FIVE = re.compile(r"(?<![A-Za-z])5\s+ive(?![A-Za-z])", re.IGNORECASE)
_OMNI_OPIC = re.compile(r"(?<![A-Za-z])(zveku|neku|ku|mu|pa)?opic(?![A-Za-z])", re.IGNORECASE)
_OMNI_RASIA = re.compile(r"(?<![A-Za-z])(zveku|neku|ku|mu|pa)?rasia(?![A-Za-z])", re.IGNORECASE)
_OMNI_MO_PLACE = re.compile(r"(?<![A-Za-z])mo(harare|rusape|kadoma|zimbabwe)(?![A-Za-z])", re.IGNORECASE)
_OMNI_KUKO_PLACE = re.compile(r"(?<![A-Za-z])kuko(harare|rusape|kadoma|opc)(?![A-Za-z])", re.IGNORECASE)
_PLACE_CASE = {
    "harare": "Harare",
    "rusape": "Rusape",
    "kadoma": "Kadoma",
    "zimbabwe": "Zimbabwe",
    "opc": "OPC",
}


def fix_shona_omni(text: str) -> str:
    """fix_shona v1.15.0 + аккуратная чистка характерных артефактов omniASR."""
    s = fix_shona(text)
    s = _OMNI_TWO.sub("two", s)
    s = _OMNI_FIVE.sub("five", s)
    s = _OMNI_OPIC.sub(lambda m: (m.group(1) or "") + "OPC", s)
    s = _OMNI_RASIA.sub(lambda m: (m.group(1) or "") + "Russia", s)
    s = _OMNI_MO_PLACE.sub(lambda m: "mu" + _PLACE_CASE[m.group(1).lower()], s)
    s = _OMNI_KUKO_PLACE.sub(lambda m: "ku" + _PLACE_CASE[m.group(1).lower()], s)
    return fix_shona(s)


def _load_bench_module():
    bench_path = SCRIPT_DIR / "10_benchmark_asr.py"
    spec = importlib.util.spec_from_file_location("_bench10", str(bench_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
    req = urllib.request.Request(url, headers={"User-Agent": "ShonaVoice-OmniEval/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, part.open("wb") as fout:
        clen = resp.headers.get("Content-Length")
        total = int(clen) if clen and clen.isdigit() else 0
        done = 0
        last_t = time.monotonic()
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            fout.write(buf)
            done += len(buf)
            now = time.monotonic()
            if now - last_t >= 4.0:
                if total > 0:
                    print(f"    {tag}: {done / 1e6:6.1f} / {total / 1e6:6.1f} МБ ({100.0 * done / total:5.1f}%)", flush=True)
                else:
                    print(f"    {tag}: {done / 1e6:6.1f} МБ", flush=True)
                last_t = now
    os.replace(part, dest)
    print(f"  ✓ {tag}: {dest.stat().st_size / 1e6:.1f} МБ", flush=True)
    return dest


def ensure_omniasr_model(key: str) -> tuple[Path, Path, dict]:
    spec = OMNIASR_SPECS[key]
    cache_dir = _sherpa_cache_dir(spec["cache_subdir"])
    model_files = list(cache_dir.rglob("model.int8.onnx"))
    token_files = list(cache_dir.rglob("tokens.txt"))
    if not model_files or not token_files:
        archive = _download_file(spec["url"], cache_dir / spec["archive_name"], spec["label"])
        print(f"  Распаковываю {archive.name}...", flush=True)
        with tarfile.open(archive, "r:bz2") as tf:
            tf.extractall(cache_dir)
        model_files = list(cache_dir.rglob("model.int8.onnx"))
        token_files = list(cache_dir.rglob("tokens.txt"))
    if not model_files or not token_files:
        raise FileNotFoundError(f"В {cache_dir} не найдены model.int8.onnx и tokens.txt")
    m_path, t_path = model_files[0], token_files[0]
    info = {
        "model_path": str(m_path),
        "tokens_path": str(t_path),
        "model_bytes": m_path.stat().st_size,
        "tokens_bytes": t_path.stat().st_size,
        "total_mb": round((m_path.stat().st_size + t_path.stat().st_size) / (1024 * 1024), 1),
    }
    return m_path, t_path, info


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def find_repo_root() -> Path:
    candidates = [
        SCRIPT_DIR.parent.parent,
        Path.cwd() / "ShonaVoice",
        Path("/mnt/f/Projects/02 Личное/08 Переводчик Шона"),
    ]
    for c in candidates:
        if (c / "docs" / "quality" / "shona-asr.json").is_file():
            return c.resolve()
    return SCRIPT_DIR.parent.parent.resolve()


def normalize_waveform(wav: np.ndarray) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    mean = float(np.mean(x))
    var = float(np.var(x))
    return ((x - mean) / math.sqrt(var + 1e-7)).astype(np.float32)


def eval_omniasr_rows(recognizer, rows: list[dict], label: str) -> dict:
    refs, hyps_raw, hyps_fix = [], [], []
    total_audio_s = 0.0
    t0 = time.perf_counter()
    n = len(rows)
    for i, r in enumerate(rows, 1):
        wav = load_audio_wav_or_any(Path(r["audio"]))
        total_audio_s += wav.size / float(SAMPLE_RATE)
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, wav.astype(np.float32, copy=False))
        recognizer.decode_stream(stream)
        txt = (stream.result.text or "").strip()
        refs.append(r.get("raw_text") or r["text"])
        hyps_raw.append(txt)
        hyps_fix.append(fix_shona_omni(txt))
        if i % 50 == 0 or i == n:
            el = time.perf_counter() - t0
            rtf = el / max(0.1, total_audio_s)
            print(f"    {label}: {progress_bar(i, n, 16)} ({i}/{n}, RTF={rtf:.3f})", flush=True)
    elapsed = time.perf_counter() - t0
    m_raw = compute_wer_cer(refs, hyps_raw)
    m_fix = compute_wer_cer(refs, hyps_fix)
    return {
        "clips": n,
        "audio_s": round(total_audio_s, 1),
        "compute_s": round(elapsed, 1),
        "rtf": round(elapsed / max(0.1, total_audio_s), 3),
        "raw": m_raw,
        "fixed": m_fix,
    }


def eval_mms_v2_all(
    bench_mod,
    fleurs32: list[dict],
    fleurs_sub: list[dict],
    waxal_sub: list[dict],
    car_hp_chunks: list[np.ndarray],
    car_refs: list[str],
    prior_path: Path | None,
    adapter_path: Path | None,
) -> dict:
    import torch
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    if adapter_path is None or not adapter_path.is_file():
        print("  [!] adapter.sna.safetensors не найден — пропускаю mms-v2.", flush=True)
        return {}

    repo = "facebook/mms-1b-all"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Загружаю {repo} + {adapter_path.name} ({device})...", flush=True)
    proc = AutoProcessor.from_pretrained(repo, target_lang="sna")
    model = Wav2Vec2ForCTC.from_pretrained(repo, target_lang="sna", ignore_mismatched_sizes=True)
    model.load_state_dict(load_file(str(adapter_path)), strict=False)
    model = model.to(device).eval()
    silence_hf_warnings(model)

    symbols, blank_id, special_ids = bench_mod._build_mms_symbols(proc.tokenizer)
    prior = CharacterPrior(prior_path) if prior_path else None

    def run_rows(rows: list[dict], use_beam: bool, label: str) -> dict:
        refs, hyps = [], []
        total_audio_s = 0.0
        t0 = time.perf_counter()
        for i, r in enumerate(rows, 1):
            wav = load_audio_wav_or_any(Path(r["audio"]))
            total_audio_s += wav.size / float(SAMPLE_RATE)
            iv = torch.from_numpy(normalize_waveform(wav)).unsqueeze(0).to(device)
            am = torch.ones_like(iv, dtype=torch.long)
            with torch.inference_mode():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    logits = model(input_values=iv, attention_mask=am).logits[0]
                lp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
            if use_beam:
                txt = ctc_beam_decode(lp, symbols, blank_id, special_ids, prior=prior, weight=0.15 if prior else 0.0)
            else:
                ids = np.argmax(lp, axis=-1)
                out_c, prev = [], -1
                for idx in ids:
                    ii = int(idx)
                    if ii != prev and ii not in special_ids and 0 <= ii < len(symbols):
                        out_c.append(symbols[ii])
                    prev = ii
                txt = re.sub(r" +", " ", "".join(out_c).strip())
            refs.append(r.get("raw_text") or r["text"])
            hyps.append(txt)
            if i % 100 == 0 or i == len(rows):
                print(f"    mms-v2 {label}: {progress_bar(i, len(rows), 14)} ({i}/{len(rows)})", flush=True)
        elapsed = time.perf_counter() - t0
        m = compute_wer_cer(refs, hyps)
        return {
            "clips": len(rows),
            "audio_s": round(total_audio_s, 1),
            "compute_s": round(elapsed, 1),
            "rtf": round(elapsed / max(0.1, total_audio_s), 3),
            "raw": m,
            "fixed": m,
        }

    res = {}
    if fleurs32:
        res["fleurs_32"] = run_rows(fleurs32, use_beam=True, label="fleurs32")
    if fleurs_sub:
        res["fleurs_sub"] = run_rows(fleurs_sub, use_beam=False, label="fleurs_sub")
    if waxal_sub:
        res["waxal_sub"] = run_rows(waxal_sub, use_beam=False, label="waxal_sub")

    # Car segments (production w=0.15 + fix_shona)
    car_texts = []
    t0 = time.perf_counter()
    for ch in car_hp_chunks:
        iv = torch.from_numpy(normalize_waveform(ch)).unsqueeze(0).to(device)
        am = torch.ones_like(iv, dtype=torch.long)
        with torch.inference_mode():
            logits = model(input_values=iv, attention_mask=am).logits[0]
            lp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
        dec = ctc_beam_decode(lp, symbols, blank_id, special_ids, prior=prior, weight=0.15 if prior else 0.0)
        car_texts.append(fix_shona(dec))
    car_s = time.perf_counter() - t0
    res["car_hp100"] = {
        "texts": car_texts,
        "asr": compute_wer_cer(car_refs, car_texts),
        "compute_s": round(car_s, 2),
    }

    del model, proc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def denoise_gtcrn(raw_chunks: list[np.ndarray]) -> list[np.ndarray]:
    import sherpa_onnx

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


def main():
    if os.environ.get("TMPDIR", "").startswith("/mnt/"):
        os.environ.pop("TMPDIR", None)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("/mnt/e/shona-asr"))
    parser.add_argument("--models", default="1b,300m", help="Варианты omniASR через запятую: 1b,300m")
    parser.add_argument("--max-waxal", type=int, default=200, help="Сколько клипов WaxalNLP test (0 = все 1749)")
    parser.add_argument("--max-fleurs", type=int, default=200, help="Сколько клипов FLEURS test (0 = все 925)")
    parser.add_argument("--threads", type=int, default=4, help="Потоков CPU для sherpa-onnx (как на телефоне)")
    parser.add_argument("--nllb-dir", default=None, help="Путь к локальной NLLB-1.3B v4")
    parser.add_argument("--mms-v2-adapter", default=None, help="Путь к adapter.sna.safetensors")
    parser.add_argument("--skip-mms-v2", action="store_true")
    parser.add_argument("--skip-gtcrn", action="store_true")
    parser.add_argument("--car-only", action="store_true", help="Пропустить FLEURS/WaxalNLP и прогнать только 12 сегментов автозаписи")
    parser.add_argument("--context", action="store_true", help="Также оценить последовательный контекстный перевод (prev_ru ||| cur_sn)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        import sherpa_onnx
    except ImportError as e:
        raise SystemExit("Установите sherpa-onnx: ~/venvs/train/bin/pip install -q sherpa-onnx") from e

    bench_mod = _load_bench_module()
    work_dir = args.work_dir.expanduser().resolve()
    repo_root = find_repo_root()
    manifests_dir = work_dir / "data" / "manifests"
    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Загружаем тестовые манифесты
    fleurs_all = [] if args.car_only else load_jsonl(manifests_dir / "test_fleurs.jsonl")
    waxal_all = [] if args.car_only else load_jsonl(manifests_dir / "test_waxal.jsonl")

    quality_json = repo_root / "docs" / "quality" / "shona-asr.json"
    fleurs32 = []
    if quality_json.is_file() and fleurs_all:
        by_file = {r.get("file"): r for r in fleurs_all if r.get("file")}
        qdata = json.loads(quality_json.read_text(encoding="utf-8"))
        for rec in qdata.get("splits", {}).get("test", {}).get("recordings", []):
            row = by_file.get(rec["file"])
            if row and Path(row["audio"]).is_file():
                fleurs32.append(row)

    rng = random.Random(args.seed)
    fleurs_valid = [r for r in fleurs_all if Path(r["audio"]).is_file()]
    waxal_valid = [r for r in waxal_all if Path(r["audio"]).is_file()]
    if args.max_fleurs > 0 and len(fleurs_valid) > args.max_fleurs:
        fleurs_sub = rng.sample(fleurs_valid, args.max_fleurs)
    else:
        fleurs_sub = fleurs_valid
    if args.max_waxal > 0 and len(waxal_valid) > args.max_waxal:
        waxal_sub = rng.sample(waxal_valid, args.max_waxal)
    else:
        waxal_sub = waxal_valid

    print(
        f"=== Контрольная проверка omniASR v2 INT8 | threads={args.threads} ===\n"
        f"  FLEURS official: {len(fleurs32)} клипов\n"
        f"  FLEURS test    : {len(fleurs_sub)} / {len(fleurs_valid)} клипов\n"
        f"  WaxalNLP test  : {len(waxal_sub)} / {len(waxal_valid)} клипов",
        flush=True,
    )

    # 2. Загружаем реальную автозапись
    ref_json = repo_root / "training" / "asr_benchmark_ref.json"
    car_audio_path = (
        (work_dir / "tmp" / "car_audio_16k.wav")
        if (work_dir / "tmp" / "car_audio_16k.wav").is_file()
        else (repo_root / "Примеры" / "WhatsApp Audio 2026-12-09 at 15.50.45.m4a")
    )
    car_segments = json.loads(ref_json.read_text(encoding="utf-8"))["segments"]
    car_refs_sn = [s["ref_sn"] for s in car_segments]
    car_refs_ru = [s["ref_ru"] for s in car_segments]
    car_raw_wav = bench_mod.load_audio_16k(car_audio_path)
    car_hp_wav = highpass_100hz(car_raw_wav, SAMPLE_RATE)
    car_raw_chunks = bench_mod.slice_segments(car_raw_wav, car_segments)
    car_hp_chunks = bench_mod.slice_segments(car_hp_wav, car_segments)
    car_total_s = sum(c.size for c in car_raw_chunks) / float(SAMPLE_RATE)
    car_gtcrn_chunks = None
    if not args.skip_gtcrn:
        print("  >>> Готовлю GTCRN-версию сегментов автозаписи...", flush=True)
        car_gtcrn_chunks = denoise_gtcrn(car_raw_chunks)

    prior_path = repo_root / "app" / "src" / "main" / "resources" / "asr_language" / "sna.json"
    adapter_path = bench_mod.find_mms_v2_adapter(args.mms_v2_adapter)

    clean_summary: dict[str, dict] = {}
    model_sizes: dict[str, dict] = {}
    car_configs: dict[str, dict] = {
        "oracle-ref": {"texts": car_refs_sn, "asr": None, "rtf": 0.0},
    }

    # 3. База mms-v2 на тех же сплитах
    if not args.skip_mms_v2:
        print("\n[1] База mms-v2 (v1.15.0)...", flush=True)
        mms_res = eval_mms_v2_all(
            bench_mod, fleurs32, fleurs_sub, waxal_sub, car_hp_chunks, car_refs_sn, prior_path, adapter_path
        )
        if mms_res:
            clean_summary["mms-v2"] = {k: v for k, v in mms_res.items() if k != "car_hp100"}
            car_configs["mms-v2 (HP100 + fixShona)"] = {
                "texts": mms_res["car_hp100"]["texts"],
                "asr": mms_res["car_hp100"]["asr"],
                "rtf": round(mms_res["car_hp100"]["compute_s"] / max(0.1, car_total_s), 3),
            }

    # 4. Оценка omniASR вариантов
    selected = [m.strip().lower() for m in args.models.split(",") if m.strip() in OMNIASR_SPECS]
    for idx_m, key in enumerate(selected, 2):
        label = OMNIASR_SPECS[key]["label"]
        print(f"\n[{idx_m}] {label} (sherpa-onnx INT8 CPU, {args.threads} потока)...", flush=True)
        m_path, t_path, info = ensure_omniasr_model(key)
        model_sizes[label] = info
        print(f"  ✓ Распакованный размер: {info['total_mb']} МБ ({m_path.name})", flush=True)

        recognizer = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
            model=str(m_path),
            tokens=str(t_path),
            num_threads=args.threads,
            provider="cpu",
        )
        clean_summary[label] = {}
        if fleurs32:
            clean_summary[label]["fleurs_32"] = eval_omniasr_rows(recognizer, fleurs32, f"{label} FL32")
        if fleurs_sub:
            clean_summary[label]["fleurs_sub"] = eval_omniasr_rows(recognizer, fleurs_sub, f"{label} FL")
        if waxal_sub:
            clean_summary[label]["waxal_sub"] = eval_omniasr_rows(recognizer, waxal_sub, f"{label} WX")

        def run_car_mode(chunks: list[np.ndarray], mode_name: str):
            raw_t, fix_t = [], []
            t0 = time.perf_counter()
            for ch in chunks:
                st = recognizer.create_stream()
                st.accept_waveform(SAMPLE_RATE, ch.astype(np.float32, copy=False))
                recognizer.decode_stream(st)
                txt = (st.result.text or "").strip()
                raw_t.append(txt)
                fix_t.append(fix_shona_omni(txt))
            el = time.perf_counter() - t0
            rtf = round(el / max(0.1, car_total_s), 3)
            car_configs[f"{label} ({mode_name}, raw)"] = {
                "texts": raw_t,
                "asr": compute_wer_cer(car_refs_sn, raw_t),
                "rtf": rtf,
            }
            car_configs[f"{label} ({mode_name} + fixOmni)"] = {
                "texts": fix_t,
                "asr": compute_wer_cer(car_refs_sn, fix_t),
                "rtf": rtf,
            }

        run_car_mode(car_raw_chunks, "raw")
        run_car_mode(car_hp_chunks, "HP100")
        if car_gtcrn_chunks is not None:
            run_car_mode(car_gtcrn_chunks, "GTCRN")

        del recognizer
        gc.collect()

    # 5. Сквозной перевод автозаписи через NLLB
    print("\n>>> Сквозной перевод всех вариантов автозаписи через NLLB...", flush=True)
    nllb_model, nllb_tok, nllb_used = bench_mod.load_nllb_v4(args.nllb_dir)
    if nllb_model is not None:
        for name, cfg in car_configs.items():
            texts = cfg["texts"]
            ru_dir = bench_mod.nllb_translate_list(nllb_model, nllb_tok, texts, SNA, RUS, beams=3)
            en_mid = bench_mod.nllb_translate_list(nllb_model, nllb_tok, texts, SNA, ENG, beams=3)
            ru_piv = bench_mod.nllb_translate_list(nllb_model, nllb_tok, en_mid, ENG, RUS, beams=3)
            cfg["ru_direct"] = ru_dir
            cfg["ru_pivot"] = ru_piv
            cfg["m_dir"] = bench_mod.score_ru(car_refs_ru, ru_dir)
            cfg["m_piv"] = bench_mod.score_ru(car_refs_ru, ru_piv)
            ctx_info = ""
            if args.context:
                ru_ctx = []
                prev_ru = ""
                for txt in texts:
                    inp = format_with_context(prev_ru, txt) if prev_ru else txt
                    pred = bench_mod.nllb_translate_list(nllb_model, nllb_tok, [inp], SNA, RUS, beams=3)[0]
                    ru_ctx.append(pred)
                    prev_ru = pred
                cfg["ru_ctx"] = ru_ctx
                cfg["m_ctx"] = bench_mod.score_ru(car_refs_ru, ru_ctx)
                ctx_info = f" | ctx={cfg['m_ctx']['chrf']:5.2f} (doc={cfg['m_ctx']['chrf_doc']:5.2f})"
            asr_s = f"WER={cfg['asr']['wer']:5.2f}% CER={cfg['asr']['cer']:5.2f}%" if cfg["asr"] else "oracle"
            print(
                f"  {name:34s} | {asr_s:23s} | dir={cfg['m_dir']['chrf']:5.2f} "
                f"(doc={cfg['m_dir']['chrf_doc']:5.2f}) | piv={cfg['m_piv']['chrf']:5.2f} "
                f"(doc={cfg['m_piv']['chrf_doc']:5.2f}){ctx_info}",
                flush=True,
            )
        del nllb_model, nllb_tok
        bench_mod.cleanup_gpu()

    # 6. Формируем Markdown отчёт и samples
    md = ["# Контрольная оценка `Meta omniASR-CTC v2 INT8` (1B vs 300M) против `MMS-1B v2`\n"]
    md.append(f"- **Дата:** {time.strftime('%Y-%m-%d %H:%M:%S')}")
    md.append(f"- **Потоки CPU (`sherpa-onnx`):** `{args.threads}`")
    md.append(f"- **Переводчик NLLB:** `{nllb_used or 'не найден'}`\n")

    if model_sizes:
        md.append("## 1. Размер моделей на телефоне (распакованные INT8 файлы)\n")
        md.append("| Модель | `model.int8.onnx` + `tokens.txt` | Примечание |")
        md.append("| --- | ---: | --- |")
        for lbl, inf in model_sizes.items():
            md.append(f"| **`{lbl}`** | **{inf['total_mb']} МБ** | Работает напрямую в `sherpa-onnx v1.12.29` (уже в APK) |")
        md.append("")

    md.append("## 2. Чистая и живая речь шона (`FLEURS` + `WaxalNLP`, одинаковые клипы)\n")
    md.append(
        f"| Модель | FLEURS-32 (офиц.) WER / CER ↓ | FLEURS ({len(fleurs_sub)} кл.) WER / CER ↓ | "
        f"WaxalNLP ({len(waxal_sub)} кл.) WER / CER ↓ | CPU RTF ↓ |"
    )
    md.append("| --- | ---: | ---: | ---: | ---: |")
    for lbl, splits in clean_summary.items():
        def fmt_sp(k):
            d = splits.get(k)
            if not d:
                return "—"
            m = d["raw"]
            return f"{m['wer']:.2f}% / {m['cer']:.2f}%"
        rtf_vals = [splits[k]["rtf"] for k in ("fleurs_32", "fleurs_sub", "waxal_sub") if k in splits]
        rtf_s = f"{sum(rtf_vals)/len(rtf_vals):.3f}" if rtf_vals else "—"
        md.append(f"| `{lbl}` | {fmt_sp('fleurs_32')} | {fmt_sp('fleurs_sub')} | {fmt_sp('waxal_sub')} | {rtf_s} |")
    md.append("")

    md.append("## 3. Реальная шумная автозапись WhatsApp (12 сегментов + NLLB)\n")
    if args.context:
        md.append("| Конфигурация | WER ↓ | CER ↓ | Ru `chrF++` (dir) ↑ | Doc `chrF++` (dir) ↑ | Ru `chrF++` (dir+ctx) ↑ | Doc `chrF++` (dir+ctx) ↑ | BLEU (dir/ctx) ↑ | RTF ↓ |")
        md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for name, cfg in car_configs.items():
            w = f"{cfg['asr']['wer']:.2f}%" if cfg["asr"] else "—"
            c = f"{cfg['asr']['cer']:.2f}%" if cfg["asr"] else "—"
            md_d = cfg.get("m_dir") or {}
            md_c = cfg.get("m_ctx") or {}
            b_s = f"{md_d.get('bleu', 0):.2f} / {md_c.get('bleu', 0):.2f}" if md_d else "—"
            md.append(
                f"| `{name}` | {w} | {c} | {md_d.get('chrf', '—')} | {md_d.get('chrf_doc', '—')} | "
                f"{md_c.get('chrf', '—')} | {md_c.get('chrf_doc', '—')} | {b_s} | {cfg['rtf']} |"
            )
    else:
        md.append("| Конфигурация | WER ↓ | CER ↓ | Ru `chrF++` (direct) ↑ | Doc `chrF++` (dir) ↑ | Ru `chrF++` (pivot) ↑ | Doc `chrF++` (piv) ↑ | BLEU (dir/piv) ↑ | RTF ↓ |")
        md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for name, cfg in car_configs.items():
            w = f"{cfg['asr']['wer']:.2f}%" if cfg["asr"] else "—"
            c = f"{cfg['asr']['cer']:.2f}%" if cfg["asr"] else "—"
            md_d = cfg.get("m_dir") or {}
            md_p = cfg.get("m_piv") or {}
            b_s = f"{md_d.get('bleu', 0):.2f} / {md_p.get('bleu', 0):.2f}" if md_d else "—"
            md.append(
                f"| `{name}` | {w} | {c} | {md_d.get('chrf', '—')} | {md_d.get('chrf_doc', '—')} | "
                f"{md_p.get('chrf', '—')} | {md_p.get('chrf_doc', '—')} | {b_s} | {cfg['rtf']} |"
            )
    md.append("")
    report_md = "\n".join(md) + "\n"

    samp = ["=== СРАВНЕНИЕ 12 СЕГМЕНТОВ АВТОЗАПИСИ (omniASR 1B vs 300M vs MMS-v2) ===\n"]
    for idx, seg in enumerate(car_segments):
        samp.append(f"\n{'=' * 74}\nСегмент #{seg['id']} [{seg['start']:.1f}–{seg['end']:.1f} с]")
        samp.append(f"REF SN: {seg['ref_sn']}")
        samp.append(f"REF RU: {seg['ref_ru']}")
        for name, cfg in car_configs.items():
            if name == "oracle-ref":
                if "ru_ctx" in cfg:
                    samp.append(f"  {name:34s} [DIR]: {cfg['ru_direct'][idx]}")
                    samp.append(f"  {'':34s} [CTX]: {cfg['ru_ctx'][idx]}")
                continue
            if "(raw)" in name:
                continue
            samp.append(f"  {name:34s} [SN ]: {cfg['texts'][idx]}")
            if "ru_direct" in cfg:
                samp.append(f"  {'':34s} [DIR]: {cfg['ru_direct'][idx]}")
            if "ru_ctx" in cfg:
                samp.append(f"  {'':34s} [CTX]: {cfg['ru_ctx'][idx]}")
            if "ru_pivot" in cfg:
                samp.append(f"  {'':34s} [PIV]: {cfg['ru_pivot'][idx]}")
    samp_txt = "\n".join(samp) + "\n"

    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "threads": args.threads,
        "model_sizes": model_sizes,
        "clean_summary": clean_summary,
        "car_configs": car_configs,
    }

    for dest_dir in (out_dir, repo_root / "training" / "out" / "omniasr-eval"):
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / "omniasr-eval-report.md").write_text(report_md, encoding="utf-8")
        (dest_dir / "omniasr-eval-samples.txt").write_text(samp_txt, encoding="utf-8")
        (dest_dir / "omniasr-eval-results.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print("\n" + report_md, flush=True)
    print(f"=== ГОТОВО! Отчёты скопированы в {repo_root / 'training/out/omniasr-eval'} ===", flush=True)


if __name__ == "__main__":
    main()
