"""Шаг 6. Оценка качества на FLORES+ devtest (1012 предложений, которых не было в обучении).

Метрики (больше = лучше):
  chrF++ — совпадение по буквам и словам с эталонным переводом, 0–100. Главная метрика для шона.
  BLEU   — совпадение по словам, 0–100.

Считает направления:
  шона→русский напрямую, шона→русский через английский (так приложение переводит по умолчанию),
  русский→шона, шона→английский, английский→русский (чтобы убедиться, что остальное не испортилось).

Примеры:
  python scripts/06_evaluate.py --name base                                  # исходная модель
  python scripts/06_evaluate.py --name lora --adapter models/lora-1.3b/final # после дообучения
  python scripts/06_evaluate.py --name merged --model models/merged-1.3b     # слитая модель
  python scripts/06_evaluate.py --name quick --limit 200                     # быстро, на 200 фразах
"""
import argparse
import json
import sys
import time

import torch
from sacrebleu.metrics import BLEU, CHRF
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common import (ENG, OUT, RUS, SNA, benchmark, format_with_context, progress_bar,
                    resolve_benchmark, resolve_model, silence_hf_warnings, translate_batch)

NAMES = {SNA: "шона", RUS: "русский", ENG: "английский"}


def run(model, tok, texts, src, tgt, batch, beams, step_label: str = ""):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    result = [""] * len(texts)
    total = len(order)
    done = 0
    is_tty = sys.stdout.isatty()
    for b_idx, start in enumerate(range(0, total, batch)):
        ids = order[start:start + batch]
        for i, h in zip(ids, translate_batch(model, tok, [texts[i] for i in ids], src, tgt, num_beams=beams)):
            result[i] = h
        done += len(ids)
        if step_label and (done == total or b_idx % 4 == 0):
            line = f"  {step_label:<36} {progress_bar(done, total)} ({done}/{total})"
            if is_tty:
                print("\r" + line, end="", flush=True)
            elif done == total or b_idx % 20 == 0:
                print(line, flush=True)
    if step_label and is_tty:
        print("\r" + " " * 90 + "\r", end="", flush=True)
    return result


def run_with_context(model, tok, texts, src, tgt, batch, beams, max_prev_chars: int = 140, step_label: str = ""):
    """Авторегрессионная контекстная оценка (prev_pred ||| cur_src) без утечки эталона.

    Режет корпус на <= batch непрерывных потоков, чтобы идти по документу последовательно,
    передавая на шаг t собственный перевод шага t-1, и при этом сохранять полную скорость батча на GPU.
    """
    total = len(texts)
    if total == 0:
        return []
    num_streams = min(max(1, batch), total)
    base_len, rem = divmod(total, num_streams)
    ranges = []
    pos = 0
    for s in range(num_streams):
        ln = base_len + (1 if s < rem else 0)
        ranges.append((pos, pos + ln))
        pos += ln
    max_steps = max(e - st for st, e in ranges)
    result = [""] * total
    prev_preds = [""] * num_streams
    done = 0
    is_tty = sys.stdout.isatty()
    for step in range(max_steps):
        active_streams = []
        active_indices = []
        inputs = []
        for s, (st, en) in enumerate(ranges):
            idx = st + step
            if idx < en:
                active_streams.append(s)
                active_indices.append(idx)
                cur = texts[idx]
                inputs.append(format_with_context(prev_preds[s], cur, max_prev_chars) if prev_preds[s] else cur)
        hyps = translate_batch(model, tok, inputs, src, tgt, num_beams=beams)
        for s, idx, h in zip(active_streams, active_indices, hyps):
            result[idx] = h
            prev_preds[s] = h
        done += len(active_indices)
        if step_label and (done == total or step % 4 == 0):
            line = f"  {step_label:<36} {progress_bar(done, total)} ({done}/{total})"
            if is_tty:
                print("\r" + line, end="", flush=True)
            elif done == total or step % 20 == 0:
                print(line, flush=True)
    if step_label and is_tty:
        print("\r" + " " * 90 + "\r", end="", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="facebook/nllb-200-distilled-1.3B")
    parser.add_argument("--adapter", default=None, help="папка LoRA (models/lora-1.3b/final)")
    parser.add_argument("--name", default="eval")
    parser.add_argument("--split", default="devtest", choices=("dev", "devtest"))
    parser.add_argument("--benchmark", default="auto", choices=("auto", "flores", "ntrex", "fleurs"),
                        help="тестовый набор (auto = FLORES+, иначе NTREX-128)")
    parser.add_argument("--limit", type=int, default=0, help="взять только первые N предложений")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--no-pivot", action="store_true", help="не считать маршрут через английский")
    parser.add_argument("--context", action="store_true",
                        help="оценка с контекстом предыдущей предсказанной фразы (prev_pred ||| cur)")
    parser.add_argument("--context-max-prev-chars", type=int, default=140)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model_path = resolve_model(args.model)
    print(f"Модель для оценки: {model_path}" + (f" + LoRA {args.adapter}" if args.adapter else ""))
    tok = AutoTokenizer.from_pretrained(args.adapter or model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, dtype=dtype)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model = model.to(device).eval()
    silence_hf_warnings(model)

    bench = resolve_benchmark(args.benchmark, args.split)
    data = {lang: benchmark(bench, lang, args.split) for lang in (SNA, RUS, ENG)}
    if args.limit:
        data = {k: v[: args.limit] for k, v in data.items()}

    chrf, bleu = CHRF(word_order=2), BLEU()
    report, outputs = [], {}
    started = time.time()

    def score(label, hyp, ref):
        c = chrf.corpus_score(hyp, [ref]).score
        b = bleu.corpus_score(hyp, [ref]).score
        report.append((label, c, b))
        print(f"  {label:<36} chrF++ {c:5.1f}   BLEU {b:5.1f}", flush=True)

    total_dirs = 4 if args.no_pivot else 5
    mode_tag = " [CONTEXT]" if args.context else ""
    print(f"Оценка «{args.name}»{mode_tag} на {bench.upper()} {args.split}, {len(data[SNA])} предложений", flush=True)
    for idx, (src, tgt) in enumerate(((SNA, RUS), (RUS, SNA), (SNA, ENG), (ENG, RUS)), start=1):
        label = f"{NAMES[src]} → {NAMES[tgt]}"
        if args.context and (src, tgt) in ((SNA, RUS), (RUS, SNA)):
            hyp = run_with_context(
                model, tok, data[src], src, tgt, args.batch_size, args.beams,
                args.context_max_prev_chars, f"[{idx}/{total_dirs}] {label} (ctx)"
            )
        else:
            hyp = run(model, tok, data[src], src, tgt, args.batch_size, args.beams, f"[{idx}/{total_dirs}] {label}")
        outputs[f"{src}-{tgt}"] = hyp
        score(label, hyp, data[tgt])
    if not args.no_pivot:
        label = "шона → русский через английский"
        hyp = run(model, tok, outputs[f"{SNA}-{ENG}"], ENG, RUS, args.batch_size, args.beams, f"[5/5] {label}")
        outputs["sna-eng-rus"] = hyp
        score(label, hyp, data[RUS])

    OUT.mkdir(exist_ok=True)
    path = OUT / f"eval-{args.name}.json"
    path.write_text(json.dumps({"name": args.name, "model": args.model, "adapter": args.adapter,
                                "benchmark": bench, "split": args.split, "n": len(data[SNA]),
                                "context": args.context,
                                "scores": [{"direction": l, "chrF++": round(c, 2), "BLEU": round(b, 2)}
                                           for l, c, b in report],
                                "translations": outputs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Готово за {(time.time() - started) / 60:.1f} мин. Переводы и оценки: {path}")


if __name__ == "__main__":
    main()
