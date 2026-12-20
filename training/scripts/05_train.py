"""Шаг 5. Дообучение NLLB на собранной смеси.

Два режима:
  --mode lora  (по умолчанию, для 1.3B на 12 ГБ). Основная модель заморожена, учатся небольшие
               добавочные матрицы LoRA (около 1–2% параметров). Меньше памяти, меньше риск испортить
               то, что модель уже умеет.
  --mode full  (для 600M). Учатся все веса, оптимизатор 8-битный AdamW (bitsandbytes), чтобы
               поместиться в 12 ГБ. Для 1.3B полное обучение в 12 ГБ не помещается.

Примеры:
  python scripts/05_train.py                                   # LoRA на 1.3B, 1 эпоха
  python scripts/05_train.py --max-steps 300                   # пробный короткий запуск
  python scripts/05_train.py --resume                          # продолжить после остановки
  python scripts/05_train.py --mode full --model facebook/nllb-200-distilled-600M --out models/full-600m

Если не хватает памяти видеокарты (CUDA out of memory): уменьшите --batch-size до 8 (и увеличьте
--accum до 4), или --max-len до 96.
"""
import argparse
import random
from collections import defaultdict
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer,
                          TrainingArguments)

from common import TRAIN, read_jsonl, resolve_model, silence_hf_warnings, translate_batch


def tokenize(rows, tok, max_len):
    """Токенизация по направлениям: у NLLB код языка стоит в начале исходной и целевой фразы."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["src_lang"], r["tgt_lang"])].append(r)
    out = []
    for (src, tgt), items in groups.items():
        tok.src_lang, tok.tgt_lang = src, tgt
        for start in range(0, len(items), 2000):
            chunk = items[start:start + 2000]
            enc = tok([x["src"] for x in chunk], text_target=[x["tgt"] for x in chunk],
                      max_length=max_len, truncation=True)
            for i in range(len(chunk)):
                out.append({"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i],
                            "labels": enc["labels"][i]})
    random.Random(0).shuffle(out)
    return Dataset.from_list(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="facebook/nllb-200-distilled-1.3B")
    parser.add_argument("--mode", choices=("lora", "full"), default="lora")
    parser.add_argument("--out", default=None, help="папка результата (по умолчанию models/lora-1.3b)")
    parser.add_argument("--train", default=str(TRAIN / "train.jsonl"))
    parser.add_argument("--dev", default=str(TRAIN / "dev.jsonl"))
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="ограничить число шагов (для пробы)")
    parser.add_argument("--lr", type=float, default=None, help="скорость обучения (LoRA 5e-5, full 3e-5)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--accum", type=int, default=2, help="накопление градиента: пачка = batch × accum")
    parser.add_argument("--max-len", type=int, default=128, help="макс. длина фразы в токенах")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--eval-steps", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="только для проверки скрипта без видеокарты")
    args = parser.parse_args()

    out = Path(args.out or ("models/lora-1.3b" if args.mode == "lora" else "models/full"))
    lr = args.lr or (5e-5 if args.mode == "lora" else 3e-5)
    use_cuda = torch.cuda.is_available() and not args.cpu

    model_path = resolve_model(args.model)
    silence_hf_warnings()
    print(f"Базовая модель: {model_path}")
    tok = AutoTokenizer.from_pretrained(model_path)
    print("Токенизация...")
    train_ds = tokenize(list(read_jsonl(Path(args.train))), tok, args.max_len)
    dev_ds = tokenize(list(read_jsonl(Path(args.dev))), tok, args.max_len)
    print(f"Обучающих пар: {len(train_ds)}, контрольных: {len(dev_ds)}")

    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model

        dtype = torch.bfloat16 if use_cuda else torch.float32
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path, dtype=dtype)
        model.config.use_cache = False
        config = LoraConfig(
            r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, bias="none",
            task_type="SEQ_2_SEQ_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        )
        model = get_peft_model(model, config)
        model.print_trainable_parameters()
        optim = "adamw_torch"
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path, dtype=torch.float32)
        model.config.use_cache = False
        optim = "adamw_bnb_8bit" if use_cuda else "adamw_torch"

    training_args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accum,
        learning_rate=lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        warmup_steps=0.05,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        optim=optim,
        bf16=use_cuda,
        use_cpu=not use_cuda,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        train_sampling_strategy="group_by_length",
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=50,
        report_to="none",
        dataloader_num_workers=2,
        seed=1,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=DataCollatorForSeq2Seq(tok, label_pad_token_id=-100, pad_to_multiple_of=8),
        processing_class=tok,
    )
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    print("Итог на контрольных фразах:", trainer.evaluate())

    final = out / "final"
    trainer.model.save_pretrained(final)
    tok.save_pretrained(final)
    print(f"Сохранено в {final}")

    # Быстрая проверка глазами: 5 контрольных фраз
    model = trainer.model.eval()
    model.config.use_cache = True
    silence_hf_warnings(model)
    rows = list(read_jsonl(Path(args.dev)))[:5]
    hyp = translate_batch(model, tok, [r["src"] for r in rows], rows[0]["src_lang"], rows[0]["tgt_lang"])
    for r, h in zip(rows, hyp):
        print(f"\nшона:    {r['src']}\nэталон:  {r['tgt']}\nмодель:  {h}")


if __name__ == "__main__":
    main()
