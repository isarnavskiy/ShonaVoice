"""Шаг 0. Проверка, что PyTorch видит видеокарту RTX 50xx и умеет на ней считать."""
import sys

import torch

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__, "| CUDA в сборке:", torch.version.cuda)

if not torch.cuda.is_available():
    raise SystemExit(
        "ОШИБКА: PyTorch не видит видеокарту.\n"
        "  1) В Windows обновите драйвер NVIDIA (Game Ready или Studio, версия 595 или новее).\n"
        "  2) В Ubuntu (WSL) выполните: nvidia-smi  — должна показаться RTX 5070.\n"
        "  3) Не устанавливайте внутри WSL драйвер NVIDIA для Linux."
    )

name = torch.cuda.get_device_name(0)
major, minor = torch.cuda.get_device_capability(0)
total = torch.cuda.get_device_properties(0).total_memory / 2**30
print(f"Видеокарта: {name} | вычислительная архитектура sm_{major}{minor} | память {total:.1f} ГБ")
print("Архитектуры в сборке PyTorch:", " ".join(torch.cuda.get_arch_list()))

if f"sm_{major}{minor}" not in torch.cuda.get_arch_list():
    raise SystemExit(
        f"ОШИБКА: эта сборка PyTorch не поддерживает sm_{major}{minor}. "
        "Переустановите PyTorch командой из инструкции (шаг 4)."
    )

a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
b = (a @ a).float().sum().item()
print("Тестовое умножение матриц в bf16 на видеокарте: OK", f"({b:.1f})")
print("bf16 поддерживается:", torch.cuda.is_bf16_supported())

try:
    import bitsandbytes as bnb

    p = torch.nn.Parameter(torch.randn(4096, 64, device="cuda"))
    opt = bnb.optim.AdamW8bit([p], lr=1e-3)
    p.sum().backward()
    opt.step()
    print("bitsandbytes (8-битный AdamW):", bnb.__version__, "OK")
except Exception as e:  # не критично для LoRA
    print("bitsandbytes не работает (нужен только для полного дообучения 600M):", e)

print("\nВсё готово, можно переходить к следующему шагу.")
