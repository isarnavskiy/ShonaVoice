"""Проверка целостности всех подготовленных материалов для дообучения (без GPU и без PyTorch).

Запуск из папки training/:
  python3 scripts/verify_prep.py
"""
import hashlib
import json
import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def line_count(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f)


def check_syntax():
    print("[1/5] Проверка синтаксиса скриптов...")
    for py in sorted((ROOT / "scripts").glob("*.py")):
        py_compile.compile(str(py), doraise=True)
    for sh in sorted((ROOT / "scripts").glob("*.sh")):
        subprocess.run(["bash", "-n", str(sh)], check=True)
    print("  OK: все Python- и Bash-скрипты без синтаксических ошибок.")


def check_datasets():
    print("[2/5] Проверка датасетов (data/raw и data/clean)...")
    required_raw = [
        ROOT / "data/raw/ebible/vref.txt",
        ROOT / "data/raw/ebible/sna-sna.txt",
        ROOT / "data/raw/ebible/rus-russyn.txt",
        ROOT / "data/raw/nllb.eng-sna.tsv.gz",
        ROOT / "data/raw/ntrex/dev.sna_Latn.txt",
        ROOT / "data/raw/ntrex/dev.rus_Cyrl.txt",
        ROOT / "data/raw/ntrex/dev.eng_Latn.txt",
        ROOT / "data/raw/ntrex/devtest.sna_Latn.txt",
        ROOT / "data/raw/ntrex/devtest.rus_Cyrl.txt",
        ROOT / "data/raw/ntrex/devtest.eng_Latn.txt",
        ROOT / "data/raw/fleurs/dev.sna_Latn.txt",
        ROOT / "data/raw/fleurs/devtest.sna_Latn.txt",
    ]
    for p in required_raw:
        assert p.exists() and p.stat().st_size > 0, f"Отсутствует или пустой файл: {p}"
    bible = ROOT / "data/clean/bible.sna-rus.tsv"
    nllb = ROOT / "data/clean/nllb.eng-sna.tsv"
    assert bible.exists() and nllb.exists(), "Нет очищенных файлов data/clean/"
    n_bible, n_nllb = line_count(bible), line_count(nllb)
    n_ntrex_dev = line_count(ROOT / "data/raw/ntrex/dev.sna_Latn.txt")
    n_ntrex_test = line_count(ROOT / "data/raw/ntrex/devtest.sna_Latn.txt")
    n_fleurs_dev = line_count(ROOT / "data/raw/fleurs/dev.sna_Latn.txt")
    n_fleurs_test = line_count(ROOT / "data/raw/fleurs/devtest.sna_Latn.txt")
    assert n_bible > 20_000, f"Слишком мало библейских пар: {n_bible}"
    assert n_nllb > 200_000, f"Слишком мало пар NLLB: {n_nllb}"
    print(f"  OK: Bible={n_bible:,} пар, NLLB={n_nllb:,} пар")
    print(f"  OK: NTREX-128 dev={n_ntrex_dev}, devtest={n_ntrex_test}; FLEURS dev={n_fleurs_dev}, devtest={n_fleurs_test}")
    flores_ok = (ROOT / "data/raw/flores/devtest.sna_Latn.txt").exists()
    print(f"  FLORES+: {'СКАЧАН' if flores_ok else 'ожидает входа в Hugging Face (hf auth login -> 01_download.py)'}")


def check_pretrained():
    print("[3/5] Проверка предобученных моделей (pretrained/)...")
    checks = {
        "opus-mt-en-ru": ["config.json", "generation_config.json", "pytorch_model.bin", "source.spm", "target.spm", "vocab.json"],
        "LaBSE": ["config.json", "modules.json", "model.safetensors", "tokenizer.json", "vocab.txt", "1_Pooling/config.json", "2_Dense/config.json", "2_Dense/model.safetensors"],
        "nllb-200-distilled-1.3B": ["config.json", "generation_config.json", "pytorch_model.bin", "sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"],
    }
    for name, files in checks.items():
        d = ROOT / "pretrained" / name
        assert d.is_dir(), f"Нет папки {d}"
        total = 0
        for rel in files:
            f = d / rel
            assert f.exists() and f.stat().st_size > 0, f"Нет файла {f}"
            total += f.stat().st_size
            if rel.endswith(".json"):
                json.loads(f.read_text(encoding="utf-8"))
        print(f"  OK: pretrained/{name} ({total / 1e9:.2f} ГБ)")


def check_app_baseline():
    print("[4/5] Проверка контрольных сумм текущей модели приложения (out/nllb-1.3b-app/)...")
    manifest = json.loads((REPO / "app/src/main/assets/standard-models.json").read_text(encoding="utf-8"))
    pack = next(p for p in manifest["packs"] if p["id"] == "nllb-1.3b")
    for entry in pack["files"]:
        fname = Path(entry["path"]).name
        p = ROOT / "out/nllb-1.3b-app" / fname
        assert p.exists(), f"Нет файла {p}"
        assert p.stat().st_size == entry["bytes"], f"Неверный размер {p}: {p.stat().st_size} != {entry['bytes']}"
        got = sha256_file(p)
        assert got == entry["sha256"], f"Неверный SHA-256 {p}: {got} != {entry['sha256']}"
    print("  OK: все 4 файла nllb-1.3b-app совпадают по SHA-256 с приложением.")


def check_wheelhouse():
    print("[5/5] Проверка локального кеша колёс pip (wheelhouse/)...")
    for sub in ("train", "export"):
        d = ROOT / "wheelhouse" / sub
        if d.is_dir():
            whls = list(d.glob("*.whl")) + list(d.glob("*.tar.gz"))
            size_gb = sum(f.stat().st_size for f in whls) / 1e9
            print(f"  OK: wheelhouse/{sub}: {len(whls)} пакетов ({size_gb:.2f} ГБ)")
        else:
            print(f"  INFO: wheelhouse/{sub} отсутствует (pip скачает с PyPI автоматически)")


def main():
    check_syntax()
    check_datasets()
    check_pretrained()
    check_app_baseline()
    check_wheelhouse()
    print("\nВСЕ ПРОВЕРКИ ПРОЙДЕНЫ УСПЕШНО!")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        sys.exit(f"ОШИБКА ПРОВЕРКИ: {e}")
