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
import time

import torch
from sacrebleu.metrics import BLEU, CHRF
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common import ENG, OUT, RUS, SNA, flores, translate_batch

NAMES = {SNA: "шона", RUS: "русский", ENG: "английский"}


def run(model, tok, texts, src, tgt, batch, beams):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    result = [""] * len(texts)
    for start in range(0, len(order), batch):
        ids = order[start:start + batch]
        for i, h in zip(ids, translate_batch(model, tok, [texts[i] for i in ids], src, tgt, num_beams=beams)):
            result[i] = h
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="facebook/nllb-200-distilled-1.3B")
    parser.add_argument("--adapter", default=None, help="папка LoRA (models/lora-1.3b/final)")
    parser.add_argument("--name", default="eval")
    parser.add_argument("--split", default="devtest", choices=("dev", "devtest"))
    parser.add_argument("--limit", type=int, default=0, help="взять только первые N предложений")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--no-pivot", action="store_true", help="не считать маршрут через английский")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.adapter or args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=dtype)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model = model.to(device).eval()

    data = {lang: flores(lang, args.split) for lang in (SNA, RUS, ENG)}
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

    print(f"Оценка «{args.name}» на FLORES+ {args.split}, {len(data[SNA])} предложений")
    for src, tgt in ((SNA, RUS), (RUS, SNA), (SNA, ENG), (ENG, RUS)):
        hyp = run(model, tok, data[src], src, tgt, args.batch_size, args.beams)
        outputs[f"{src}-{tgt}"] = hyp
        score(f"{NAMES[src]} → {NAMES[tgt]}", hyp, data[tgt])
    if not args.no_pivot:
        hyp = run(model, tok, outputs[f"{SNA}-{ENG}"], ENG, RUS, args.batch_size, args.beams)
        outputs["sna-eng-rus"] = hyp
        score("шона → русский через английский", hyp, data[RUS])

    OUT.mkdir(exist_ok=True)
    path = OUT / f"eval-{args.name}.json"
    path.write_text(json.dumps({"name": args.name, "model": args.model, "adapter": args.adapter,
                                "split": args.split, "n": len(data[SNA]),
                                "scores": [{"direction": l, "chrF++": round(c, 2), "BLEU": round(b, 2)}
                                           for l, c, b in report],
                                "translations": outputs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Готово за {(time.time() - started) / 60:.1f} мин. Переводы и оценки: {path}")


if __name__ == "__main__":
    main()
