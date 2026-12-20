"""Автоматический сбор статистики прогона и генерация отчёта для руководства.

Читает доступные артефакты из out/ и data/clean/:
  * out/eval-base*.json и out/eval-lora*.json (метрики chrF++ и BLEU на NTREX / FLEURS / FLORES+)
  * out/compare-nllb-1.3b-snru.txt (бытовые фразы и скорость мс/токен)
  * out/nllb-1.3b-app/ vs out/nllb-1.3b-snru/ (размеры ONNX и обрезка словаря piece_count)
  * out/bench-summary.txt (бенчмарк 5 архитектур-кандидатов)
  * data/clean/cleaning_report.txt (статистика собранных и очищенных корпусов)

Сохраняет:
  * out/EXECUTIVE_SUMMARY.md — структурированный отчёт для руководства
  * out/run_stats.json       — машиночитаемый снимок всех метрик и размеров

Запуск: python3 scripts/generate_report.py
"""
import json
import re
from datetime import datetime
from pathlib import Path

from common import CLEAN, OUT


def load_eval(path: Path):
    if not path.is_file():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    by_dir = {row["direction"]: (row["chrF++"], row["BLEU"]) for row in d.get("scores", [])}
    return {
        "name": d.get("name", path.stem),
        "benchmark": d.get("benchmark", "unknown"),
        "split": d.get("split", "devtest"),
        "n": d.get("n", 0),
        "scores": by_dir,
    }


def compare_pair(base_path: Path, new_path: Path):
    b = load_eval(base_path)
    n = load_eval(new_path)
    if not b or not n:
        return None
    rows = []
    for direction, (cb, bb) in b["scores"].items():
        if direction not in n["scores"]:
            continue
        cn, bn = n["scores"][direction]
        rows.append({
            "direction": direction,
            "base_chrf": round(cb, 2),
            "new_chrf": round(cn, 2),
            "delta_chrf": round(cn - cb, 2),
            "base_bleu": round(bb, 2),
            "new_bleu": round(bn, 2),
            "delta_bleu": round(bn - bb, 2),
        })
    direct_new = n["scores"].get("шона → русский", (None, None))[0]
    pivot_base = b["scores"].get("шона → русский через английский", (None, None))[0]
    verdict = None
    if direct_new is not None and pivot_base is not None:
        diff = round(direct_new - pivot_base, 2)
        verdict = {
            "direct_new": round(direct_new, 2),
            "pivot_base": round(pivot_base, 2),
            "diff": diff,
            "achieved": diff > 0,
        }
    return {
        "benchmark": n["benchmark"].upper(),
        "split": n["split"],
        "n": n["n"],
        "rows": rows,
        "verdict": verdict,
    }


def inspect_model_dir(folder: Path):
    if not folder.is_dir():
        return None
    files = {}
    total = 0
    for f in sorted(folder.iterdir()):
        if f.is_file():
            sz = f.stat().st_size
            files[f.name] = round(sz / (1024 * 1024), 1)
            total += sz
    cfg = {}
    cfg_path = folder / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return {
        "total_mb": round(total / (1024 * 1024), 1),
        "total_gb": round(total / (1024 ** 3), 2),
        "files_mb": files,
        "piece_count": cfg.get("piece_count"),
        "config": cfg,
    }


def parse_compare_txt(path: Path):
    if not path.is_file():
        return None
    txt = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^REPORT\s+(\{.*\})\s*$", txt, re.M)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


def parse_cleaning_table(path: Path):
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "|" in line and not line.startswith("Файл ") and "ИТОГО" not in line:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 4 and parts[0].endswith(".tsv"):
                rows.append({
                    "file": parts[0],
                    "raw": parts[1],
                    "clean": parts[2],
                    "share": parts[3],
                })
    return rows


def main():
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    stats = {
        "generated_at": now,
        "evaluations": {},
        "onnx_models": {},
        "everyday_benchmark": None,
        "clean_corpora": parse_cleaning_table(CLEAN / "cleaning_report.txt"),
    }

    for key, bp, np in [
        ("main", OUT / "eval-base.json", OUT / "eval-lora.json"),
        ("ntrex", OUT / "eval-base-ntrex.json", OUT / "eval-lora-ntrex.json"),
        ("fleurs", OUT / "eval-base-fleurs.json", OUT / "eval-lora-fleurs.json"),
    ]:
        comp = compare_pair(bp, np)
        if comp:
            stats["evaluations"][key] = comp

    app_info = inspect_model_dir(OUT / "nllb-1.3b-app")
    new_info = inspect_model_dir(OUT / "nllb-1.3b-snru")
    if app_info:
        stats["onnx_models"]["app_base"] = app_info
    if new_info:
        stats["onnx_models"]["new_snru"] = new_info
    if app_info and new_info and app_info["total_mb"] > 0:
        saved_mb = round(app_info["total_mb"] - new_info["total_mb"], 1)
        saved_pct = round(100.0 * saved_mb / app_info["total_mb"], 1)
        stats["onnx_models"]["size_delta_mb"] = -saved_mb
        stats["onnx_models"]["saved_pct"] = saved_pct

    cmp_data = parse_compare_txt(OUT / "compare-nllb-1.3b-snru.txt")
    if cmp_data:
        stats["everyday_benchmark"] = cmp_data

    OUT.mkdir(parents=True, exist_ok=True)
    stats_path = OUT / "run_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Формируем готовый Markdown-отчёт для руководства
    md = [
        "# Итоговая сводка результатов прогона — ShonaVoice (NLLB-200 1.3B)",
        "",
        f"> **Дата генерации:** {now}",
        "",
    ]

    if stats["evaluations"]:
        md.append("## 1. Качество перевода на независимых эталонных тестах (chrF++ / BLEU ↑)")
        md.append("")
        for key, comp in stats["evaluations"].items():
            md.append(f"### {comp['benchmark']} {comp['split']} (`n={comp['n']}`)")
            md.append("")
            md.append("| Направление | База (chrF++) | Новая (chrF++) | Δ chrF++ | Δ BLEU |")
            md.append("| --- | ---: | ---: | ---: | ---: |")
            for r in comp["rows"]:
                md.append(
                    f"| {r['direction']} | {r['base_chrf']:.2f} | **{r['new_chrf']:.2f}** | "
                    f"**{r['delta_chrf']:+.2f}** | {r['delta_bleu']:+.2f} |"
                )
            v = comp.get("verdict")
            if v:
                status = "ЦЕЛЬ ДОСТИГНУТА" if v["achieved"] else "пока ниже исходного pivot"
                md.append("")
                md.append(
                    f"**Итог ({comp['benchmark']}):** прямой `шона → русский` (`{v['direct_new']:.2f}`) "
                    f"vs исходный через английский (`{v['pivot_base']:.2f}`): "
                    f"**`{v['diff']:+.2f}` chrF++ ({status})**."
                )
            md.append("")

    if app_info or new_info:
        md.append("## 2. Размер модели для Android (ONNX INT8) и обрезка словаря")
        md.append("")
        md.append("| Модель | Словарь (`piece_count`) | `encoder.onnx` | `decoder.onnx` | Итого |")
        md.append("| --- | ---: | ---: | ---: | ---: |")
        for label, info in [("Текущая в приложении (base)", app_info), ("Новая дообученная (snru)", new_info)]:
            if not info:
                continue
            enc_mb = info["files_mb"].get("encoder.onnx", "—")
            dec_mb = info["files_mb"].get("decoder.onnx", "—")
            pc = info.get("piece_count") or "—"
            md.append(f"| {label} | {pc} | {enc_mb} МБ | {dec_mb} МБ | **{info['total_mb']} МБ ({info['total_gb']} ГБ)** |")
        if "saved_pct" in stats["onnx_models"]:
            md.append("")
            md.append(
                f"**Экономия веса на устройстве:** `{stats['onnx_models']['size_delta_mb']:+.1f}` МБ "
                f"(**-{stats['onnx_models']['saved_pct']:.1f}%**)."
            )
        md.append("")

    if cmp_data:
        md.append("## 3. Сравнение ONNX-моделей на 18 бытовых фразах и скорость генерации")
        md.append("")
        md.append("| Вариант | Прямой `sn→ru` (chrF++) | Pivot `sn→en→ru` (chrF++) | `sn→en` (chrF++) | Скорость (мс/токен ↓) |")
        md.append("| --- | ---: | ---: | ---: | ---: |")
        for name, m in cmp_data.items():
            md.append(
                f"| `{name}` | {m.get('sn_ru_direct_chrf', '—')} | {m.get('sn_ru_pivot_chrf', '—')} | "
                f"{m.get('sn_en_chrf', '—')} | **{m.get('ms_per_token', '—')} мс** |"
            )
        md.append("")

    if stats["clean_corpora"]:
        md.append("## 4. Подготовленная база обучающих корпусов (`data/clean/`)")
        md.append("")
        md.append("| Корпус | Сырых | Чистых уникальных | Доля отбора |")
        md.append("| --- | ---: | ---: | ---: |")
        for row in stats["clean_corpora"]:
            md.append(f"| `{row['file']}` | {row['raw']} | **{row['clean']}** | {row['share']} |")
        md.append("")

    bench_txt = OUT / "bench-summary.txt"
    if bench_txt.is_file():
        md.append("## 5. Архитектурный бенчмарк кандидатов (обоснование выбора NLLB-1.3B)")
        md.append("")
        md.append("```text")
        md.append(bench_txt.read_text(encoding="utf-8").strip())
        md.append("```")
        md.append("")

    md_path = OUT / "EXECUTIVE_SUMMARY.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Отчёт сохранён:     {md_path}")
    print(f"Статистика (JSON):  {stats_path}")


if __name__ == "__main__":
    main()
