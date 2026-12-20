"""Сравнение кандидатов для офлайн-перевода шона ↔ русский на RTX 5070 (12 ГБ VRAM).

Сравнивает современные открытые модели на одних и тех же предложениях NTREX-128 / FLORES+
(и на 10 бытовых разговорных фразах) рядом с уже замеренными NLLB-1.3B base и NLLB-1.3B v2:
  - nllb-3.3b          facebook/nllb-200-3.3B       (bf16, ~6.7 ГБ VRAM, открытая)
  - madlad-3b          google/madlad400-3b-mt       (bf16, ~5.9 ГБ VRAM, открытая)
  - gemma4-e4b         google/gemma-4-E4B-it        (4-bit NF4, ~6.5 ГБ VRAM, Apache 2.0)
  - translategemma-4b  google/translategemma-4b-it  (4-bit NF4, ~3.5 ГБ VRAM, gated HF)
  (дополнительно доступны: gemma4-e2b, translategemma-12b)

По умолчанию после оценки каждой модели удаляется её временный кеш из ~/.cache/huggingface/hub,
чтобы на диске не копилось 50+ ГБ (для сохранения кеша передайте --keep-cache).

Запуск:
  python scripts/09_benchmark_candidates.py
  python scripts/09_benchmark_candidates.py --limit 300 --models nllb-3.3b,madlad-3b,gemma4-e4b
  python scripts/09_benchmark_candidates.py --models translategemma-4b
  python scripts/09_benchmark_candidates.py --summary-only
"""
import argparse
import gc
import json
import os
import re
import shutil
import time
from pathlib import Path

from common import ENG, OUT, RUS, SNA, benchmark, resolve_benchmark
from compare_evals import score_corpus

CANDIDATES = {
    "nllb-3.3b": {
        "repo": "facebook/nllb-200-3.3B",
        "kind": "nllb",
        "load": "bf16",
        "batch_size": 16,
        "beams": 4,
        "note": "NLLB-200 3.3B (bf16, ~6.7 ГБ VRAM)",
    },
    "madlad-3b": {
        "repo": "google/madlad400-3b-mt",
        "kind": "madlad",
        "load": "bf16",
        "batch_size": 16,
        "beams": 4,
        "note": "MADLAD-400 3B (bf16, ~5.9 ГБ VRAM)",
    },
    "gemma4-e4b": {
        "repo": "google/gemma-4-E4B-it",
        "kind": "gemma4",
        "load": "4bit",
        "batch_size": 8,
        "beams": 1,
        "note": "Gemma 4 E4B (4-bit NF4, ~6.5 ГБ VRAM)",
    },
    "gemma4-e2b": {
        "repo": "google/gemma-4-E2B-it",
        "kind": "gemma4",
        "load": "4bit",
        "batch_size": 8,
        "beams": 1,
        "note": "Gemma 4 E2B (4-bit NF4, ~4.5 ГБ VRAM)",
    },
    "translategemma-4b": {
        "repo": "google/translategemma-4b-it",
        "kind": "translategemma",
        "load": "4bit",
        "batch_size": 8,
        "beams": 1,
        "note": "TranslateGemma 4B (4-bit NF4, gated HF)",
    },
    "translategemma-12b": {
        "repo": "google/translategemma-12b-it",
        "kind": "translategemma",
        "load": "4bit",
        "batch_size": 4,
        "beams": 1,
        "note": "TranslateGemma 12B (4-bit NF4, gated HF)",
    },
}

DEFAULT_MODELS = "nllb-3.3b,madlad-3b,gemma4-e4b,translategemma-4b"

LANG_INFO = {
    SNA: ("sn", "Shona", "<2sn>"),
    RUS: ("ru", "Russian", "<2ru>"),
    ENG: ("en", "English", "<2en>"),
}

DIRECTIONS = [
    (f"{SNA}-{RUS}", RUS, "шона → русский"),
    (f"{RUS}-{SNA}", SNA, "русский → шона"),
    (f"{SNA}-{ENG}", ENG, "шона → английский"),
    (f"{ENG}-{RUS}", RUS, "английский → русский"),
    ("sna-eng-rus", RUS, "шона → русский через английский"),
]

EVERYDAY_SN = [
    "mangwanani akanaka muri sei nhasi",
    "mhoro makadii",
    "Zita rako ndiani? Ndinokutendai zvikuru.",
    "Ndiri kuenda kumusika mangwana mangwanani.",
    "Mvura haina kunaya gore rino saka goho rakanga rakaipa.",
    "bhegi iri remukoroni rinodhura zvakadini",
]

EVERYDAY_RU = [
    "Доброе утро, как у вас сегодня дела?",
    "Сколько стоит этот мешок кукурузы?",
    "Моя мать больна и лежит в больнице.",
    "Пожалуйста, позвоните мне, когда приедете в город.",
]

THOUGHT_RE = re.compile(r"<(?:thought|think|\|thought\|)>.*?</(?:thought|think|\|thought\|)>", re.S | re.I)


def clean_llm_output(text: str, source: str) -> str:
    text = THOUGHT_RE.sub("", text).strip()
    if "<|thought|>" in text:
        # Если блок мыслей не закрылся стандартным тегом, берём последнюю строку.
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("<|")]
        text = lines[-1] if lines else ""
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if parts:
        text = parts[0]
    text = " ".join(ln.strip() for ln in text.splitlines() if ln.strip()).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'", "«"):
        if not (source and source.strip()[:1] in ('"', "'", "«")):
            text = text[1:-1].strip()
    return text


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
        print(f"  [кеш] удалён {target} (освобождено {size_gb:.1f} ГБ)", flush=True)


def make_4bit_config():
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_text_tokenizer(repo: str):
    """Загружает только текстовый токенизатор (без image processor / Pillow) и подтягивает chat_template.jinja."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo)
    tok.padding_side = "left"
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    if not getattr(tok, "chat_template", None):
        try:
            from huggingface_hub import hf_hub_download

            tpl = hf_hub_download(repo, "chat_template.jinja")
            tok.chat_template = Path(tpl).read_text(encoding="utf-8")
        except Exception:
            pass
    return tok


def load_candidate(spec: dict):
    import torch

    repo = spec["repo"]
    kind = spec["kind"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if kind in ("nllb", "madlad"):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForSeq2SeqLM.from_pretrained(repo, dtype=dtype, low_cpu_mem_usage=True).to(device).eval()
        return model, tok, None

    if kind == "gemma4":
        from transformers import AutoModelForMultimodalLM

        tok = load_text_tokenizer(repo)
        kw = {"low_cpu_mem_usage": True}
        if device == "cuda":
            kw["quantization_config"] = make_4bit_config()
            kw["device_map"] = {"": 0}
        else:
            kw["dtype"] = torch.float32
        model = AutoModelForMultimodalLM.from_pretrained(repo, **kw).eval()
        return model, tok, None

    if kind == "translategemma":
        from transformers import AutoModelForImageTextToText

        tok = load_text_tokenizer(repo)
        kw = {"low_cpu_mem_usage": True}
        if device == "cuda":
            kw["quantization_config"] = make_4bit_config()
            kw["device_map"] = {"": 0}
        else:
            kw["dtype"] = torch.float32
        model = AutoModelForImageTextToText.from_pretrained(repo, **kw).eval()
        return model, tok, None

    raise ValueError(f"Неизвестный тип модели: {kind}")


def build_tg_prompt(proc, tok, text: str, src_lang: str, tgt_lang: str) -> str:
    src_iso, src_name, _ = LANG_INFO[src_lang]
    tgt_iso, tgt_name, _ = LANG_INFO[tgt_lang]
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "source_lang_code": src_iso,
                    "target_lang_code": tgt_iso,
                    "text": text,
                }
            ],
        }
    ]
    templater = proc if (proc is not None and hasattr(proc, "apply_chat_template")) else tok
    try:
        return templater.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return (
            f"<start_of_turn>user\n"
            f"You are a professional {src_name} ({src_iso}) to {tgt_name} ({tgt_iso}) translator. "
            f"Your goal is to accurately convey the meaning and nuances of the original {src_name} text "
            f"while adhering to {tgt_name} grammar, vocabulary, and cultural sensitivities.\n"
            f"Produce only the {tgt_name} translation, without any additional explanations or commentary. "
            f"Please translate the following {src_name} text into {tgt_name}:\n\n\n"
            f"{text}<end_of_turn>\n<start_of_turn>model\n"
        )


def build_gemma4_prompt(proc, tok, text: str, src_lang: str, tgt_lang: str) -> str:
    _, src_name, _ = LANG_INFO[src_lang]
    _, tgt_name, _ = LANG_INFO[tgt_lang]
    messages = [
        {
            "role": "user",
            "content": (
                f"Translate the following {src_name} text into natural {tgt_name}. "
                f"Output ONLY the translation, with no explanations, quotes, or extra text.\n\n{text}"
            ),
        }
    ]
    templater = proc if (proc is not None and hasattr(proc, "apply_chat_template")) else tok
    try:
        return templater.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return templater.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def translate_list(model, tok, proc, spec: dict, texts: list, src_lang: str, tgt_lang: str) -> list:
    import torch

    kind = spec["kind"]
    batch_size = spec["batch_size"]
    beams = spec["beams"]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    result = [""] * len(texts)
    device = model.device if hasattr(model, "device") else ("cuda" if torch.cuda.is_available() else "cpu")

    for start in range(0, len(order), batch_size):
        ids = order[start : start + batch_size]
        batch_texts = [texts[i] for i in ids]

        if kind == "nllb":
            tok.src_lang = src_lang
            enc = tok(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    forced_bos_token_id=tok.convert_tokens_to_ids(tgt_lang),
                    num_beams=beams,
                    max_new_tokens=200,
                )
            decoded = tok.batch_decode(out, skip_special_tokens=True)

        elif kind == "madlad":
            _, _, tag = LANG_INFO[tgt_lang]
            prefixed = [f"{tag} {t}" for t in batch_texts]
            enc = tok(prefixed, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
            with torch.inference_mode():
                out = model.generate(**enc, num_beams=beams, max_new_tokens=200)
            decoded = tok.batch_decode(out, skip_special_tokens=True)

        elif kind in ("gemma4", "translategemma"):
            if kind == "gemma4":
                prompts = [build_gemma4_prompt(proc, tok, t, src_lang, tgt_lang) for t in batch_texts]
            else:
                prompts = [build_tg_prompt(proc, tok, t, src_lang, tgt_lang) for t in batch_texts]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    do_sample=False,
                    max_new_tokens=200,
                    pad_token_id=tok.pad_token_id,
                )
            raw_dec = tok.batch_decode(out[:, in_len:], skip_special_tokens=True)
            decoded = [clean_llm_output(d, src) for d, src in zip(raw_dec, batch_texts)]
        else:
            raise ValueError(kind)

        for i, hyp in zip(ids, decoded):
            result[i] = hyp.strip()

    return result


def evaluate_candidate(key: str, spec: dict, data: dict, bench: str, split: str, keep_cache: bool):
    import torch

    out_path = OUT / f"bench-{key}.json"
    print(f"\n================================================================", flush=True)
    print(f" Кандидат: {key}  ({spec['note']})", flush=True)
    print(f" Репозиторий: {spec['repo']}", flush=True)
    print(f"================================================================", flush=True)

    started = time.time()
    try:
        model, tok, proc = load_candidate(spec)
    except Exception as e:
        msg = str(e)
        if any(w in msg.lower() for w in ("401", "403", "gated", "unauthorized", "access to model")):
            print(
                f"  [ПРОПУЩЕНО] {key}: закрытый репозиторий Hugging Face.\n"
                f"    Чтобы включить эту модель:\n"
                f"      1) Примите лицензию на https://huggingface.co/{spec['repo']}\n"
                f"      2) Выполните: hf auth login\n"
                f"      3) Дозапустите: python scripts/09_benchmark_candidates.py --models {key}",
                flush=True,
            )
        else:
            print(f"  [ОШИБКА] Не удалось загрузить {key}: {e}", flush=True)
        return None

    load_sec = time.time() - started
    print(f"  Загружено за {load_sec:.1f} с. Перевожу {len(data[SNA])} предложений ({bench.upper()} {split})...", flush=True)

    t0 = time.time()
    outputs = {}
    scores = []
    total_sents = 0
    try:
        for src, tgt in ((SNA, RUS), (RUS, SNA), (SNA, ENG), (ENG, RUS)):
            hyp = translate_list(model, tok, proc, spec, data[src], src, tgt)
            outputs[f"{src}-{tgt}"] = hyp
            total_sents += len(hyp)
            c, b = score_corpus(hyp, data[tgt])
            label = dict((k, lbl) for k, _, lbl in DIRECTIONS)[f"{src}-{tgt}"]
            scores.append({"direction": label, "chrF++": round(c, 2), "BLEU": round(b, 2) if b is not None else None})
            b_str = f"{b:5.1f}" if b is not None else "  n/a"
            print(f"  {label:<36} chrF++ {c:5.1f}   BLEU {b_str}", flush=True)

        # Pivot через собственный перевод sn -> en -> ru
        pivot_hyp = translate_list(model, tok, proc, spec, outputs[f"{SNA}-{ENG}"], ENG, RUS)
        outputs["sna-eng-rus"] = pivot_hyp
        total_sents += len(pivot_hyp)
        c, b = score_corpus(pivot_hyp, data[RUS])
        scores.append({
            "direction": "шона → русский через английский",
            "chrF++": round(c, 2),
            "BLEU": round(b, 2) if b is not None else None,
        })
        b_str = f"{b:5.1f}" if b is not None else "  n/a"
        print(f"  {'шона → русский через английский':<36} chrF++ {c:5.1f}   BLEU {b_str}", flush=True)

        # Бытовые фразы для визуальной проверки глазами
        ev_sn_ru = translate_list(model, tok, proc, spec, EVERYDAY_SN, SNA, RUS)
        ev_sn_en = translate_list(model, tok, proc, spec, EVERYDAY_SN, SNA, ENG)
        ev_sn_piv = translate_list(model, tok, proc, spec, ev_sn_en, ENG, RUS)
        ev_ru_sn = translate_list(model, tok, proc, spec, EVERYDAY_RU, RUS, SNA)
    except Exception as e:
        print(f"  [ОШИБКА инференса] {key}: {e}", flush=True)
        return None
    finally:
        del model, tok, proc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    infer_sec = time.time() - t0
    sps = total_sents / max(1e-6, infer_sec)

    OUT.mkdir(exist_ok=True)
    payload = {
        "key": key,
        "repo": spec["repo"],
        "note": spec["note"],
        "benchmark": bench,
        "split": split,
        "n": len(data[SNA]),
        "load_sec": round(load_sec, 1),
        "infer_sec": round(infer_sec, 1),
        "sents_per_sec": round(sps, 2),
        "scores": scores,
        "translations": outputs,
        "everyday": {
            "sn_src": EVERYDAY_SN,
            "sn_ru_direct": ev_sn_ru,
            "sn_ru_pivot": ev_sn_piv,
            "ru_src": EVERYDAY_RU,
            "ru_sn": ev_ru_sn,
        },
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  Готово за {infer_sec / 60:.1f} мин ({sps:.1f} фраз/с) → {out_path}", flush=True)

    if not keep_cache:
        cleanup_hf_cache(spec["repo"])
    return payload


def score_record_on_slice(record: dict, data: dict, n: int) -> dict:
    """Пересчитывает метрики любого eval/bench JSON на ровно тех же первых n фразах."""
    trans = record.get("translations", {})
    by_dir = {}
    for key, tgt, label in DIRECTIONS:
        if key not in trans or len(trans[key]) < n:
            continue
        c, b = score_corpus(trans[key][:n], data[tgt][:n])
        by_dir[label] = (round(c, 2), round(b, 2) if b is not None else None)
    return by_dir


def build_summary(data: dict, bench: str, split: str):
    n = len(data[SNA])
    rows = []
    loaded_records = []

    # Добавляем базовые ориентиры из прошлых прогонов (NLLB-1.3B base и NLLB-1.3B v2)
    for label, fname in (("NLLB-1.3B base (app)", "eval-base.json"), ("NLLB-1.3B v2 (LoRA)", "eval-lora.json")):
        p = OUT / fname
        if not p.exists():
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("benchmark", bench) != bench or rec.get("split", split) != split:
            continue
        if rec.get("n", 0) < n:
            continue
        sc = score_record_on_slice(rec, data, n)
        if sc:
            rows.append((label, sc, None))
            loaded_records.append((label, rec))

    # Добавляем всех замеренных кандидатов out/bench-*.json
    for p in sorted(OUT.glob("bench-*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("benchmark") != bench or rec.get("split") != split:
            continue
        if rec.get("n", 0) < n:
            continue
        sc = score_record_on_slice(rec, data, n)
        if sc:
            rows.append((rec.get("key", p.stem), sc, rec.get("sents_per_sec")))
            loaded_records.append((rec.get("key", p.stem), rec))

    rows.sort(key=lambda r: r[1].get("шона → русский", (0.0, None))[0], reverse=True)

    lines = [
        f"=== СВОДНАЯ ТАБЛИЦА КАНДИДАТОВ ({bench.upper()} {split}, n={n}, chrF++ ↑) ===",
        f"{'Модель':<24} {'sn→ru':>7} {'pivot':>7} {'ru→sn':>7} {'sn→en':>7} {'en→ru':>7} {'фр/с':>7}",
        "-" * 74,
    ]
    for name, sc, sps in rows:
        fmt = lambda lbl: f"{sc[lbl][0]:7.2f}" if lbl in sc else f"{'—':>7}"
        sps_s = f"{sps:7.1f}" if sps is not None else f"{'—':>7}"
        lines.append(
            f"{name:<24}"
            f" {fmt('шона → русский')}"
            f" {fmt('шона → русский через английский')}"
            f" {fmt('русский → шона')}"
            f" {fmt('шона → английский')}"
            f" {fmt('английский → русский')}"
            f" {sps_s}"
        )
    if rows:
        best_dir = max(rows, key=lambda r: r[1].get("шона → русский", (0.0, None))[0])
        best_piv = max(rows, key=lambda r: r[1].get("шона → русский через английский", (0.0, None))[0])
        best_rusn = max(rows, key=lambda r: r[1].get("русский → шона", (0.0, None))[0])
        lines.append("-" * 74)
        lines.append(f"Лучший прямой sn→ru:  {best_dir[0]} ({best_dir[1]['шона → русский'][0]:.2f} chrF++)")
        if "шона → русский через английский" in best_piv[1]:
            lines.append(
                f"Лучший pivot sn→en→ru: {best_piv[0]} "
                f"({best_piv[1]['шона → русский через английский'][0]:.2f} chrF++)"
            )
        if "русский → шона" in best_rusn[1]:
            lines.append(f"Лучший ru→sn:          {best_rusn[0]} ({best_rusn[1]['русский → шона'][0]:.2f} chrF++)")

    summary_text = "\n".join(lines) + "\n"
    OUT.mkdir(exist_ok=True)
    (OUT / "bench-summary.txt").write_text(summary_text, encoding="utf-8")

    # Примеры переводов для сравнения глазами
    sample_lines = [f"=== ПРИМЕРЫ ПЕРЕВОДОВ ({bench.upper()} {split}) ===\n"]
    # 1. Бытовые фразы (у кандидатов с полем everyday)
    ev_models = [(lbl, rec["everyday"]) for lbl, rec in loaded_records if "everyday" in rec]
    if ev_models:
        sample_lines.append("--- Бытовые фразы (шона → русский напрямую) ---")
        for i, src in enumerate(EVERYDAY_SN):
            sample_lines.append(f"\nSN: {src}")
            for lbl, ev in ev_models:
                sample_lines.append(f"  {lbl:<22} direct: {ev['sn_ru_direct'][i]}")
                sample_lines.append(f"  {'':<22} pivot:  {ev['sn_ru_pivot'][i]}")
        sample_lines.append("\n--- Бытовые фразы (русский → шона) ---")
        for i, src in enumerate(EVERYDAY_RU):
            sample_lines.append(f"\nRU: {src}")
            for lbl, ev in ev_models:
                sample_lines.append(f"  {lbl:<22} -> {ev['ru_sn'][i]}")

    # 2. Первые 5 новостных фраз NTREX/FLORES (для всех моделей включая base и v2)
    sample_lines.append(f"\n--- 5 фраз из {bench.upper()} {split} (шона → русский напрямую) ---")
    for i in [0, 5, 25, 50, 100]:
        if i >= n:
            continue
        sample_lines.append(f"\n[{i}] SN:  {data[SNA][i]}")
        sample_lines.append(f"    REF: {data[RUS][i]}")
        for lbl, rec in loaded_records:
            hyps = rec.get("translations", {}).get(f"{SNA}-{RUS}", [])
            if i < len(hyps):
                sample_lines.append(f"    {lbl:<22} {hyps[i]}")

    (OUT / "bench-samples.txt").write_text("\n".join(sample_lines) + "\n", encoding="utf-8")
    print("\n" + summary_text)
    print(f"Сохранено: {OUT / 'bench-summary.txt'} и {OUT / 'bench-samples.txt'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=DEFAULT_MODELS,
                        help=f"список моделей через запятую. Доступны: {', '.join(CANDIDATES)}")
    parser.add_argument("--benchmark", default="auto", choices=("auto", "flores", "ntrex", "fleurs"))
    parser.add_argument("--split", default="devtest", choices=("dev", "devtest"))
    parser.add_argument("--limit", type=int, default=300,
                        help="число предложений теста (300 ≈ 25–40 мин на 4 модели; 0 = весь тест)")
    parser.add_argument("--keep-cache", action="store_true",
                        help="не удалять временный кеш Hugging Face после каждой модели")
    parser.add_argument("--force", action="store_true", help="пересчитать уже готовые out/bench-*.json")
    parser.add_argument("--summary-only", action="store_true",
                        help="только собрать сводную таблицу из уже готовых JSON (без GPU)")
    args = parser.parse_args()

    bench = resolve_benchmark(args.benchmark, args.split)
    data = {lang: benchmark(bench, lang, args.split) for lang in (SNA, RUS, ENG)}
    if args.limit > 0:
        data = {k: v[: args.limit] for k, v in data.items()}
    n = len(data[SNA])
    print(f"Тестовый набор: {bench.upper()} {args.split}, n={n}")

    if not args.summary_only:
        keys = [k.strip() for k in args.models.split(",") if k.strip()]
        unknown = [k for k in keys if k not in CANDIDATES]
        if unknown:
            raise SystemExit(f"Неизвестные модели: {unknown}. Доступны: {', '.join(CANDIDATES)}")
        for key in keys:
            out_path = OUT / f"bench-{key}.json"
            if not args.force and out_path.exists():
                prev = json.loads(out_path.read_text(encoding="utf-8"))
                if prev.get("benchmark") == bench and prev.get("split") == args.split and prev.get("n", 0) >= n:
                    print(f"[уже есть] {out_path} (n={prev['n']}), пропускаю (для пересчёта добавьте --force)")
                    continue
            evaluate_candidate(key, CANDIDATES[key], data, bench, args.split, args.keep_cache)

    build_summary(data, bench, args.split)


if __name__ == "__main__":
    main()
