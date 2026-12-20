"""Шаг 7. Слияние LoRA с основной моделью в одну обычную модель.

После обучения LoRA у вас есть «основа» (facebook/nllb-200-distilled-1.3B) и маленькая папка-добавка.
Для приложения нужна одна целая модель: скрипт вливает добавку в веса и сохраняет результат
в float32 (как исходная модель Meta) вместе с исходным токенизатором NLLB.

Работает на процессоре, нужно около 12 ГБ оперативной памяти и 6 ГБ на диске.

Примеры:
  python scripts/07_merge.py --adapter models/lora-1.3b/final --out models/merged-1.3b
  python scripts/07_merge.py --full models/full-600m/final --model facebook/nllb-200-distilled-600M \
      --out models/merged-600m          # после полного дообучения: только пересохранить
"""
import argparse
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM

from common import resolve_model, silence_hf_warnings

TOKENIZER_FILES = ["sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]


def copy_tokenizer(base: str, out: Path):
    """Кладём исходные файлы токенизатора NLLB: их ждут экспорт в ONNX и приложение."""
    local = Path(base)
    for name in TOKENIZER_FILES:
        if local.is_dir():
            src = local / name
            if src.exists():
                shutil.copy(src, out / name)
            continue
        from huggingface_hub import hf_hub_download

        try:
            shutil.copy(hf_hub_download(base, name), out / name)
        except Exception as e:
            print(f"  нет файла {name} в {base}: {e}")
    if not (out / "sentencepiece.bpe.model").exists():
        raise SystemExit("Не найден sentencepiece.bpe.model — без него экспорт для приложения не сработает.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="facebook/nllb-200-distilled-1.3B", help="исходная модель")
    parser.add_argument("--adapter", help="папка LoRA после шага 5")
    parser.add_argument("--full", help="папка полностью дообученной модели (вместо --adapter)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model_path = resolve_model(args.model)
    silence_hf_warnings()
    if args.adapter:
        from peft import PeftModel

        print(f"Загружаю основу ({model_path}) в float32...")
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path, dtype=torch.float32)
        print("Вливаю LoRA...")
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    elif args.full:
        model = AutoModelForSeq2SeqLM.from_pretrained(args.full, dtype=torch.float32)
    else:
        raise SystemExit("Укажите --adapter или --full")

    model.config.use_cache = True
    model.save_pretrained(out)
    copy_tokenizer(model_path, out)
    size = sum(f.stat().st_size for f in out.iterdir()) / 2**30
    print(f"Готово: {out} ({size:.1f} ГБ)")


if __name__ == "__main__":
    main()
