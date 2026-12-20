"""Полная GPU-оценка дообученного адаптера MMS-1B-all (sna-v2) и сквозной перевод через NLLB-1.3B v4.

Запускается в ~/venvs/train (PyTorch CUDA) после asr_03_export_onnx.py.

Что измеряет:
  1. Полный WaxalNLP test (1 749 клипов): WER / CER — базовый MMS vs дообученный v2.
  2. Полный FLEURS sn_zw test (925 клипов): WER / CER — базовый MMS vs дообученный v2.
  3. Официальные 12 dev / 32 test клипы docs/quality/shona-asr.json (данные INT8 ONNX из шага 3).
  4. Реальная автозапись WhatsApp Audio 2026-12-09 (12 сегментов):
       - паритет PyTorch vs INT8 ONNX (сегмент 0),
       - сквозной русский перевод через локальную NLLB-1.3B v4 (direct chrF++, BLEU, Doc chrF++).
  5. Генерирует отчёты:
       - out/asr-v2-report.md
       - out/asr-v2-samples.txt
       - out/asr-v2-results.json

Запуск:
  python scripts/asr_04_eval_e2e.py --work-dir /mnt/e/shona-asr
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from asr_02_train_mms import (  # noqa: E402
    MMS_REPO,
    SAMPLE_RATE,
    apply_hp100,
    build_char_maps,
    compute_wer_cer,
    greedy_ctc_decode,
    load_flac_or_audio,
    normalize_waveform,
    read_jsonl,
)
from asr_03_export_onnx import (  # noqa: E402
    CharacterPrior,
    ctc_beam_decode,
    fix_shona,
    greedy_decode_logprobs,
)
from common import RUS, SNA, progress_bar, silence_hf_warnings  # noqa: E402


def cleanup_gpu():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def score_ru(refs: list[str], hyps: list[str]) -> dict:
    try:
        import sacrebleu

        chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
        bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
        doc_hyp = [" ".join(h.strip() for h in hyps if h.strip())]
        doc_ref = [[" ".join(r.strip() for r in refs if r.strip())]]
        doc_chrf = sacrebleu.corpus_chrf(doc_hyp, doc_ref, word_order=2).score
        return {"chrf": round(chrf, 2), "bleu": round(bleu, 2), "chrf_doc": round(doc_chrf, 2)}
    except Exception as e:
        return {"chrf": 0.0, "bleu": 0.0, "chrf_doc": 0.0, "error": str(e)}


def eval_manifest_gpu(model, rows: list[dict], id_to_char: list[str], blank_id: int, device: str, label: str) -> dict:
    import torch

    model.eval()
    refs, hyps = [], []
    t0 = time.monotonic()
    total = len(rows)
    with torch.inference_mode():
        for i, r in enumerate(rows, 1):
            wav = normalize_waveform(load_flac_or_audio(r["audio"]))
            iv = torch.from_numpy(wav).unsqueeze(0).to(device)
            am = torch.ones_like(iv, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(input_values=iv, attention_mask=am).logits[0]
            pred_ids = torch.argmax(logits.float(), dim=-1).cpu().numpy()
            hyps.append(greedy_ctc_decode(pred_ids, id_to_char, blank_id=blank_id))
            refs.append(r["text"])
            if i % 400 == 0 or i == total:
                print(f"    {label}: {progress_bar(i, total, 16)} ({i}/{total})", flush=True)
    m = compute_wer_cer(refs, hyps)
    m["clips"] = total
    m["compute_s"] = round(time.monotonic() - t0, 1)
    return m


def load_car_audio(path: Path) -> np.ndarray:
    try:
        from importlib.util import module_from_spec, spec_from_file_location

        bench_py = SCRIPT_DIR / "10_benchmark_asr.py"
        if bench_py.is_file():
            spec = spec_from_file_location("_bench_asr_loader", str(bench_py))
            mod = module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.load_audio_16k(path)
    except Exception:
        pass
    return load_flac_or_audio(path)


def eval_car_pytorch(
    model,
    car_audio: np.ndarray,
    segments: list[dict],
    prior: CharacterPrior | None,
    device: str,
) -> tuple[dict, np.ndarray | None]:
    import torch

    model.eval()
    refs, raw_texts, prod_texts = [], [], []
    seg0_lp = None
    t0 = time.monotonic()
    with torch.inference_mode():
        for idx, seg in enumerate(segments):
            s = max(0, int(round(seg["start"] * SAMPLE_RATE)))
            e = min(car_audio.size, int(round(seg["end"] * SAMPLE_RATE)))
            chunk = apply_hp100(car_audio[s:e])
            iv = torch.from_numpy(normalize_waveform(chunk)).unsqueeze(0).to(device)
            am = torch.ones_like(iv, dtype=torch.long)
            logits = model(input_values=iv, attention_mask=am).logits[0]
            lp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
            if idx == 0:
                seg0_lp = lp
            raw_txt = greedy_decode_logprobs(lp)
            beam_txt = ctc_beam_decode(lp, prior=prior, weight=0.4 if prior else 0.0)
            prod_txt = fix_shona(beam_txt)
            refs.append(seg.get("ref_sn", ""))
            raw_texts.append(raw_txt)
            prod_texts.append(prod_txt)
    return (
        {
            "compute_s": round(time.monotonic() - t0, 2),
            "raw": {"metrics": compute_wer_cer(refs, raw_texts), "texts": raw_texts},
            "prod": {"metrics": compute_wer_cer(refs, prod_texts), "texts": prod_texts},
        },
        seg0_lp,
    )


def compute_parity(pt_lp: np.ndarray | None, onnx_lp_path: Path) -> dict | None:
    if pt_lp is None or not onnx_lp_path.is_file():
        return None
    onnx_lp = np.load(str(onnx_lp_path))
    n = min(pt_lp.shape[0], onnx_lp.shape[0])
    if n == 0 or pt_lp.shape[1] != onnx_lp.shape[1]:
        return {"error": f"shape mismatch: pt={pt_lp.shape} vs onnx={onnx_lp.shape}"}
    a = pt_lp[:n].reshape(-1).astype(np.float64)
    b = onnx_lp[:n].reshape(-1).astype(np.float64)
    cos = float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))
    pt_txt = greedy_decode_logprobs(pt_lp[:n])
    ox_txt = greedy_decode_logprobs(onnx_lp[:n])
    diff = compute_wer_cer([pt_txt], [ox_txt])
    return {
        "frames_compared": int(n),
        "logprob_cosine_sim": round(cos, 5),
        "greedy_wer_diff_pct": diff["wer"],
        "greedy_cer_diff_pct": diff["cer"],
        "pt_seg0": pt_txt,
        "onnx_seg0": ox_txt,
    }


def load_nllb_local(explicit_dir: str | None):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    candidates = []
    if explicit_dir:
        candidates.append(Path(explicit_dir).expanduser().resolve())
    home_mt = Path.home() / "shona-mt"
    for root in (Path.cwd(), home_mt, SCRIPT_DIR.parent):
        for rel in ("models/merged-1.3b-pruned", "models/merged-1.3b", "pretrained/nllb-200-distilled-1.3B"):
            p = (root / rel).resolve()
            if p.is_dir() and (p / "config.json").is_file() and p not in candidates:
                candidates.append(p)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    for path in candidates:
        try:
            tok = AutoTokenizer.from_pretrained(str(path))
            if tok.convert_tokens_to_ids(SNA) == tok.unk_token_id or tok.convert_tokens_to_ids(RUS) == tok.unk_token_id:
                continue
            print(f"  Загружаю NLLB v4 ({path}, {dtype} → {device})...", flush=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(str(path), dtype=dtype, low_cpu_mem_usage=True).to(device).eval()
            silence_hf_warnings(model)
            return model, tok, str(path)
        except Exception as e:
            print(f"  [пропуск NLLB] {path}: {e}", flush=True)
    return None, None, None


def translate_sn_ru(model, tok, texts: list[str], beams: int = 3) -> list[str]:
    import torch

    out = []
    for txt in texts:
        clean = (txt or "").strip()
        if not clean:
            out.append("")
            continue
        tok.src_lang = SNA
        enc = tok([clean], return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                forced_bos_token_id=tok.convert_tokens_to_ids(RUS),
                num_beams=beams,
                max_new_tokens=220,
                no_repeat_ngram_size=4,
                repetition_penalty=1.15,
            )
        out.append(tok.batch_decode(gen, skip_special_tokens=True)[0].strip())
    return out


def find_first(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.is_file():
            return p
    return None


def build_markdown_and_samples(results: dict, segments: list[dict]) -> tuple[str, str]:
    md = []
    md.append("# Отчёт о дообучении ASR адаптера MMS-1B-all (Shona `sna-v2`)\n")
    md.append(f"- **Дата:** {results['created_at']}")
    meta = results.get("onnx_meta") or {}
    if meta:
        md.append(f"- **Файл для Android:** `sna-v2.onnx` (`{meta.get('bytes', 0) / 1e6:.2f} МБ`, SHA-256 `{meta.get('sha256', '')}`)")
        md.append(f"- **Совместимость со стволом APK (`model.int8.onnx_data`):** подтверждена (`ORT {meta.get('runtime_check', {}).get('ort_version', '')}`)")
    if results.get("nllb_used"):
        md.append(f"- **Переводчик для сквозного замера:** `{results['nllb_used']}`")
    md.append("")

    # 1. Полные тестовые корпуса (PyTorch GPU)
    md.append("## 1. Независимые тестовые корпуса (PyTorch GPU, greedy CTC)\n")
    md.append("| Корпус | Клипов | Base WER ↓ | v2 WER ↓ | Δ WER | Base CER ↓ | v2 CER ↓ | Δ CER |")
    md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    gpu = results.get("gpu_tests", {})
    for key, title in [("waxal_test", "WaxalNLP test (живая речь)"), ("fleurs_test", "FLEURS sn_zw test (новости/цифры)")]:
        b = gpu.get("base", {}).get(key)
        v = gpu.get("v2", {}).get(key)
        if b and v:
            md.append(
                f"| {title} | {b['clips']} | {b['wer']:.2f}% | **{v['wer']:.2f}%** | "
                f"{v['wer'] - b['wer']:+.2f} п.п. | {b['cer']:.2f}% | **{v['cer']:.2f}%** | {v['cer'] - b['cer']:+.2f} п.п. |"
            )
    md.append("")

    # 2. Официальные клипы ShonaVoice (INT8 ONNX + CtcDecoder.kt)
    fo = results.get("onnx_fleurs_official", {})
    if fo.get("base") and fo.get("v2"):
        md.append("## 2. Официальный бенчмарк ShonaVoice `docs/quality/shona-asr.json` (INT8 ONNX + `CtcDecoder.kt`)\n")
        md.append("| Набор | Клипов | Base WER ↓ | v2 WER ↓ | Δ WER | Base CER ↓ | v2 CER ↓ | Δ CER |")
        md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for sp, title in [("dev", "FLEURS dev (12 кл.)"), ("test", "FLEURS test (32 кл.)")]:
            b = fo["base"].get(sp, {}).get("prior")
            v = fo["v2"].get(sp, {}).get("prior")
            if b and v:
                md.append(
                    f"| {title} | {fo['v2'][sp]['clips']} | {b['wer']:.2f}% | **{v['wer']:.2f}%** | "
                    f"{v['wer'] - b['wer']:+.2f} п.п. | {b['cer']:.2f}% | **{v['cer']:.2f}%** | {v['cer'] - b['cer']:+.2f} п.п. |"
                )
        md.append("")

    # 3. Реальная автозапись + сквозной перевод NLLB v4
    e2e = results.get("car_e2e", {})
    if e2e:
        md.append("## 3. Реальная автозапись WhatsApp (шум машины + шонглиш, 12 сегментов + NLLB v4)\n")
        md.append("| Кандидат | WER ↓ | CER ↓ | Ru `chrF++` (direct) ↑ | Ru `Doc chrF++` ↑ | Ru `BLEU` ↑ |")
        md.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        order = ["oracle-ref", "onnx-base-prod", "onnx-v2-prod", "onnx-v2-raw", "pt-v2-prod"]
        for k in order:
            if k not in e2e:
                continue
            item = e2e[k]
            asr = item.get("asr_metrics")
            ru = item.get("ru_metrics") or {}
            wer_s = f"{asr['wer']:.2f}%" if asr else "—"
            cer_s = f"{asr['cer']:.2f}%" if asr else "—"
            chrf_s = f"{ru.get('chrf', 0.0):.2f}" if ru else "—"
            doc_s = f"{ru.get('chrf_doc', 0.0):.2f}" if ru else "—"
            bleu_s = f"{ru.get('bleu', 0.0):.2f}" if ru else "—"
            md.append(f"| `{k}` | {wer_s} | {cer_s} | {chrf_s} | {doc_s} | {bleu_s} |")
        md.append("")

    # 4. Паритет PyTorch vs INT8 ONNX
    par = results.get("parity_seg0")
    if par and "logprob_cosine_sim" in par:
        md.append("## 4. Паритет PyTorch ↔ INT8 ONNX (`sna-v2.onnx`, сегмент 0)\n")
        md.append(f"- Косинусное сходство log-probs: **`{par['logprob_cosine_sim']}`** (на `{par['frames_compared']}` кадрах)")
        md.append(f"- Расхождение greedy-текста PyTorch vs INT8 ONNX: WER `{par['greedy_wer_diff_pct']}%`, CER `{par['greedy_cer_diff_pct']}%`")
        md.append("")

    # 5. Честный вердикт
    md.append("## 5. Вердикт\n")
    verdicts = []
    bw = gpu.get("base", {}).get("waxal_test", {}).get("cer")
    vw = gpu.get("v2", {}).get("waxal_test", {}).get("cer")
    if bw is not None and vw is not None:
        verdicts.append(f"- **WaxalNLP test CER:** `{bw:.2f}% → {vw:.2f}%` (`{vw - bw:+.2f}` п.п.)")
    bf = gpu.get("base", {}).get("fleurs_test", {}).get("cer")
    vf = gpu.get("v2", {}).get("fleurs_test", {}).get("cer")
    if bf is not None and vf is not None:
        verdicts.append(f"- **FLEURS test CER:** `{bf:.2f}% → {vf:.2f}%` (`{vf - bf:+.2f}` п.п.)")
    ob = e2e.get("onnx-base-prod", {})
    ov = e2e.get("onnx-v2-prod", {})
    if ob.get("asr_metrics") and ov.get("asr_metrics"):
        verdicts.append(
            f"- **Реальная автозапись (INT8 ONNX):** WER `{ob['asr_metrics']['wer']:.2f}% → {ov['asr_metrics']['wer']:.2f}%`, "
            f"CER `{ob['asr_metrics']['cer']:.2f}% → {ov['asr_metrics']['cer']:.2f}%`"
        )
    if ob.get("ru_metrics") and ov.get("ru_metrics"):
        verdicts.append(
            f"- **Итоговый русский перевод (NLLB v4):** `chrF++ {ob['ru_metrics']['chrf']:.2f} → {ov['ru_metrics']['chrf']:.2f}`, "
            f"`Doc chrF++ {ob['ru_metrics']['chrf_doc']:.2f} → {ov['ru_metrics']['chrf_doc']:.2f}`"
        )
    good = (vw is not None and bw is not None and vw < bw) and (
        not (ob.get("asr_metrics") and ov.get("asr_metrics"))
        or ov["asr_metrics"]["cer"] <= ob["asr_metrics"]["cer"] + 0.5
    )
    verdicts.append(
        "- **Итог:** "
        + (
            "РЕКОМЕНДОВАНО к интеграции в ShonaVoice `v1.13.0` (`sna-v2.onnx`, ~11 МБ)."
            if good
            else "НУЖЕН АНАЛИЗ перед выпуском — проверьте метрики по корпусам выше."
        )
    )
    md.extend(verdicts)
    md.append("")

    # Посегментный файл samples.txt
    samp = ["=== ПОСЕГМЕНТНОЕ СРАВНЕНИЕ НА РЕАЛЬНОЙ АВТОЗАПИСИ (12 СЕГМЕНТОВ) ===\n"]
    for idx, seg in enumerate(segments):
        samp.append(f"\n--- Сегмент #{seg.get('id', idx + 1)} [{seg['start']:.1f}s – {seg['end']:.1f}s] ---")
        samp.append(f"REF SN : {seg.get('ref_sn', '')}")
        samp.append(f"REF RU : {seg.get('ref_ru', '')}")
        for key, lbl in [
            ("onnx-base-prod", "BASE INT8"),
            ("onnx-v2-prod", "V2   INT8"),
            ("pt-v2-prod", "V2   PT  "),
        ]:
            if key in e2e:
                sn_list = e2e[key].get("sn_texts") or []
                ru_list = e2e[key].get("ru_texts") or []
                if idx < len(sn_list):
                    samp.append(f"{lbl} SN: {sn_list[idx]}")
                if idx < len(ru_list):
                    samp.append(f"{lbl} RU: {ru_list[idx]}")
    return "\n".join(md) + "\n", "\n".join(samp) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Полная GPU-оценка MMS sna-v2 + сквозной NLLB v4")
    parser.add_argument("--work-dir", type=Path, default=Path("/mnt/e/shona-asr"), help="Рабочая папка на диске E:")
    parser.add_argument("--adapter-st", type=Path, default=None, help="Путь к best/adapter.sna.safetensors")
    parser.add_argument("--car-audio", type=Path, default=None, help="Путь к реальной автозаписи")
    parser.add_argument("--ref-json", type=Path, default=None, help="Путь к asr_benchmark_ref.json")
    parser.add_argument("--prior", type=Path, default=None, help="Путь к sna.json")
    parser.add_argument("--nllb-dir", type=str, default=None, help="Путь к локальной NLLB-1.3B v4")
    parser.add_argument("--max-test", type=int, default=0, help="Ограничить число test-клипов (0 = все)")
    args = parser.parse_args()

    import torch
    from safetensors.torch import load_file
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    work_dir = args.work_dir.expanduser().resolve()
    manifests_dir = work_dir / "data" / "manifests"
    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter_st = args.adapter_st or (work_dir / "models" / "mms-sna-v2" / "best" / "adapter.sna.safetensors")
    if not adapter_st.is_file():
        raise SystemExit(f"Не найден файл адаптера: {adapter_st}")

    repo_root = SCRIPT_DIR.parent.parent
    prior_path = args.prior or find_first([
        repo_root / "app" / "src" / "main" / "resources" / "asr_language" / "sna.json",
        Path("/mnt/f/Projects/02 Личное/08 Переводчик Шона/app/src/main/resources/asr_language/sna.json"),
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

    waxal_test = read_jsonl(manifests_dir / "test_waxal.jsonl") if (manifests_dir / "test_waxal.jsonl").is_file() else []
    fleurs_test = read_jsonl(manifests_dir / "test_fleurs.jsonl") if (manifests_dir / "test_fleurs.jsonl").is_file() else []
    if args.max_test > 0:
        waxal_test = waxal_test[: args.max_test]
        fleurs_test = fleurs_test[: args.max_test]

    onnx_eval_path = out_dir / "onnx_eval_results.json"
    onnx_eval = json.loads(onnx_eval_path.read_text(encoding="utf-8")) if onnx_eval_path.is_file() else {}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'=' * 74}\n[1/3] {progress_bar(1, 3, 20)} Полная GPU-оценка Base vs v2 (WaxalNLP + FLEURS)\n{'=' * 74}", flush=True)
    processor = AutoProcessor.from_pretrained(MMS_REPO, target_lang="sna")
    processor.tokenizer.set_target_lang("sna")
    _, id_to_char, blank_id = build_char_maps(processor.tokenizer)

    model = Wav2Vec2ForCTC.from_pretrained(MMS_REPO, target_lang="sna", ignore_mismatched_sizes=True).to(device).eval()
    silence_hf_warnings(model)

    gpu_tests = {"base": {}, "v2": {}}
    if waxal_test:
        gpu_tests["base"]["waxal_test"] = eval_manifest_gpu(model, waxal_test, id_to_char, blank_id, device, "base/waxal")
    if fleurs_test:
        gpu_tests["base"]["fleurs_test"] = eval_manifest_gpu(model, fleurs_test, id_to_char, blank_id, device, "base/fleurs")

    # Загружаем дообученные 290 тензоров адаптера v2 поверх той же модели
    print(f"  >>> Загружаю обученный адаптер {adapter_st.name}...", flush=True)
    adapter_weights = load_file(str(adapter_st))
    missing, unexpected = model.load_state_dict(adapter_weights, strict=False)
    assert not unexpected, f"Лишние ключи в адаптере: {unexpected[:5]}"

    if waxal_test:
        gpu_tests["v2"]["waxal_test"] = eval_manifest_gpu(model, waxal_test, id_to_char, blank_id, device, "v2/waxal")
    if fleurs_test:
        gpu_tests["v2"]["fleurs_test"] = eval_manifest_gpu(model, fleurs_test, id_to_char, blank_id, device, "v2/fleurs")

    print(f"\n{'=' * 74}\n[2/3] {progress_bar(2, 3, 20)} Автозапись PyTorch + проверка паритета с INT8 ONNX\n{'=' * 74}", flush=True)
    prior = CharacterPrior(prior_path) if prior_path else None
    segments = json.loads(ref_json.read_text(encoding="utf-8")).get("segments", []) if ref_json else []
    pt_car = None
    parity_seg0 = None
    if car_audio_path and segments:
        car_wav = load_car_audio(car_audio_path)
        pt_car, seg0_lp = eval_car_pytorch(model, car_wav, segments, prior, device)
        parity_seg0 = compute_parity(seg0_lp, out_dir / "onnx_seg0_logprobs.npy")
        if parity_seg0 and "logprob_cosine_sim" in parity_seg0:
            print(
                f"  ✓ Паритет PyTorch ↔ INT8 ONNX (сегм. 0): cos={parity_seg0['logprob_cosine_sim']} | "
                f"WER_diff={parity_seg0['greedy_wer_diff_pct']}% CER_diff={parity_seg0['greedy_cer_diff_pct']}%",
                flush=True,
            )

    del model, processor
    cleanup_gpu()

    print(f"\n{'=' * 74}\n[3/3] {progress_bar(3, 3, 20)} Сквозной перевод автозаписи через NLLB-1.3B v4\n{'=' * 74}", flush=True)
    car_e2e: dict[str, dict] = {}
    ref_sn = [s.get("ref_sn", "") for s in segments]
    ref_ru = [s.get("ref_ru", "") for s in segments]

    if segments:
        car_e2e["oracle-ref"] = {"sn_texts": ref_sn, "asr_metrics": None}
        onnx_car = onnx_eval.get("car_audio", {})
        if onnx_car.get("base", {}).get("prod"):
            car_e2e["onnx-base-prod"] = {
                "sn_texts": onnx_car["base"]["prod"]["texts"],
                "asr_metrics": onnx_car["base"]["prod"]["metrics"],
            }
        if onnx_car.get("v2", {}).get("prod"):
            car_e2e["onnx-v2-prod"] = {
                "sn_texts": onnx_car["v2"]["prod"]["texts"],
                "asr_metrics": onnx_car["v2"]["prod"]["metrics"],
            }
        if onnx_car.get("v2", {}).get("raw"):
            car_e2e["onnx-v2-raw"] = {
                "sn_texts": onnx_car["v2"]["raw"]["texts"],
                "asr_metrics": onnx_car["v2"]["raw"]["metrics"],
            }
        if pt_car and pt_car.get("prod"):
            car_e2e["pt-v2-prod"] = {
                "sn_texts": pt_car["prod"]["texts"],
                "asr_metrics": pt_car["prod"]["metrics"],
            }

    nllb_model, nllb_tok, nllb_used = load_nllb_local(args.nllb_dir)
    if nllb_model is not None and segments:
        for k, entry in car_e2e.items():
            ru_hyps = translate_sn_ru(nllb_model, nllb_tok, entry["sn_texts"], beams=3)
            entry["ru_texts"] = ru_hyps
            entry["ru_metrics"] = score_ru(ref_ru, ru_hyps)
            rm = entry["ru_metrics"]
            print(f"  ✓ {k:16s} → Ru chrF++={rm['chrf']:5.2f} | Doc chrF++={rm['chrf_doc']:5.2f} | BLEU={rm['bleu']:5.2f}", flush=True)
        del nllb_model, nllb_tok
        cleanup_gpu()
    else:
        print("  [!] Локальная NLLB v4 не найдена — пропуск сквозного русского перевода.", flush=True)

    results = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "work_dir": str(work_dir),
        "onnx_meta": onnx_eval.get("meta"),
        "gpu_tests": gpu_tests,
        "onnx_fleurs_official": onnx_eval.get("fleurs_official", {}),
        "parity_seg0": parity_seg0,
        "nllb_used": nllb_used,
        "car_e2e": car_e2e,
    }

    md_text, samples_text = build_markdown_and_samples(results, segments)
    (out_dir / "asr-v2-results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "asr-v2-report.md").write_text(md_text, encoding="utf-8")
    (out_dir / "asr-v2-samples.txt").write_text(samples_text, encoding="utf-8")

    print("\n" + md_text, flush=True)
    print(f"Отчёты сохранены в {out_dir}: asr-v2-report.md, asr-v2-samples.txt, asr-v2-results.json", flush=True)


if __name__ == "__main__":
    main()
