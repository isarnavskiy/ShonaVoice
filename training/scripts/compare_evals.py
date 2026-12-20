"""Сравнение двух отчётов оценки (например out/eval-base.json и out/eval-lora.json).

Запуск:
  python scripts/compare_evals.py out/eval-base.json out/eval-lora.json
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from common import ENG, RAW, RUS, SNA

DIRECTIONS = [
    (f"{SNA}-{RUS}", RUS, "шона → русский"),
    (f"{RUS}-{SNA}", SNA, "русский → шона"),
    (f"{SNA}-{ENG}", ENG, "шона → английский"),
    (f"{ENG}-{RUS}", RUS, "английский → русский"),
    ("sna-eng-rus", RUS, "шона → русский через английский"),
]


def load_scores(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    by_dir = {row["direction"]: (row["chrF++"], row["BLEU"]) for row in data["scores"]}
    return data, by_dir


def _ngrams(seq, n):
    return Counter(tuple(seq[i : i + n]) for i in range(len(seq) - n + 1))


def _chrf_pp_fallback(hyps, refs, char_order=6, word_order=2, beta=2.0):
    """Чистый Python-расчёт corpus chrF++ (если sacrebleu не установлен в системном python3)."""
    tok = lambda s: re.findall(r"\w+|[^\w\s]", s, flags=re.UNICODE)
    total_f = 0.0
    orders = 0
    for n in range(1, char_order + 1):
        matches = hyp_cnt = ref_cnt = 0
        for h, r in zip(hyps, refs):
            hn, rn = _ngrams("".join(h.split()), n), _ngrams("".join(r.split()), n)
            matches += sum((hn & rn).values())
            hyp_cnt += sum(hn.values())
            ref_cnt += sum(rn.values())
        p = matches / hyp_cnt if hyp_cnt else 0.0
        rec = matches / ref_cnt if ref_cnt else 0.0
        total_f += (1 + beta**2) * p * rec / (beta**2 * p + rec) if (p + rec) else 0.0
        orders += 1
    for n in range(1, word_order + 1):
        matches = hyp_cnt = ref_cnt = 0
        for h, r in zip(hyps, refs):
            hn, rn = _ngrams(tok(h), n), _ngrams(tok(r), n)
            matches += sum((hn & rn).values())
            hyp_cnt += sum(hn.values())
            ref_cnt += sum(rn.values())
        p = matches / hyp_cnt if hyp_cnt else 0.0
        rec = matches / ref_cnt if ref_cnt else 0.0
        total_f += (1 + beta**2) * p * rec / (beta**2 * p + rec) if (p + rec) else 0.0
        orders += 1
    return 100.0 * total_f / orders


def score_corpus(hyps, refs):
    try:
        from sacrebleu.metrics import BLEU, CHRF

        c = CHRF(word_order=2).corpus_score(hyps, [refs]).score
        b = BLEU().corpus_score(hyps, [refs]).score
        return c, b
    except ImportError:
        return _chrf_pp_fallback(hyps, refs), None


def recompute_common(d_base, d_new, bench, split, n_common):
    refs = {}
    for lang in (SNA, RUS, ENG):
        ref_path = RAW / bench / f"{split}.{lang}.txt"
        if not ref_path.exists():
            return None, None
        refs[lang] = ref_path.read_text(encoding="utf-8").splitlines()[:n_common]

    t_base = d_base.get("translations", {})
    t_new = d_new.get("translations", {})
    s_base, s_new = {}, {}
    for key, tgt, label in DIRECTIONS:
        if key not in t_base or key not in t_new:
            continue
        hb = t_base[key][:n_common]
        hn = t_new[key][:n_common]
        r = refs[tgt][: min(len(hb), len(hn))]
        s_base[label] = score_corpus(hb[: len(r)], r)
        s_new[label] = score_corpus(hn[: len(r)], r)
    return s_base, s_new


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Использование: python scripts/compare_evals.py out/eval-base.json out/eval-lora.json")
    p_base, p_new = Path(sys.argv[1]), Path(sys.argv[2])
    d_base, s_base = load_scores(p_base)
    d_new, s_new = load_scores(p_new)

    bench_base = d_base.get("benchmark", "flores")
    bench_new = d_new.get("benchmark", "flores")
    split_base = d_base.get("split", "devtest")
    split_new = d_new.get("split", "devtest")
    n_base, n_new = d_base.get("n"), d_new.get("n")

    if bench_base != bench_new or split_base != split_new:
        print(
            f"ВНИМАНИЕ: разные тестовые наборы! base={bench_base}/{split_base}, new={bench_new}/{split_new}. "
            "Сравнение некорректно!"
        )
        shown_n = f"{n_base} vs {n_new}"
    elif n_base != n_new and isinstance(n_base, int) and isinstance(n_new, int):
        n_common = min(n_base, n_new)
        print(
            f"ВНИМАНИЕ: в отчётах разное число фраз (base n={n_base}, new n={n_new})! "
            f"Пересчитываю честно на общих первых {n_common} фразах:"
        )
        rb, rn = recompute_common(d_base, d_new, bench_new, split_new, n_common)
        if rb and rn:
            s_base, s_new = rb, rn
            shown_n = f"{n_common} (общий префикс)"
        else:
            print("  (Не удалось найти эталонные файлы в data/raw — вывожу исходные таблицы как есть.)")
            shown_n = f"{n_base} vs {n_new}"
    else:
        shown_n = str(n_new)

    print(f"Сравнение: {d_base['name']} -> {d_new['name']} ({bench_new.upper()} {split_new}, n={shown_n})")
    print(f"{'Направление':<38} {'Base chrF++':>11} {'New chrF++':>11} {'Δ chrF++':>9} {'Δ BLEU':>8}")
    print("-" * 81)
    for direction, (cb, bb) in s_base.items():
        if direction not in s_new:
            continue
        cn, bn = s_new[direction]
        bleu_col = f"{bn - bb:+8.2f}" if (bb is not None and bn is not None) else f"{'n/a':>8}"
        print(f"{direction:<38} {cb:11.2f} {cn:11.2f} {cn - cb:+9.2f} {bleu_col}")

    direct_new = s_new.get("шона → русский", (None, None))[0]
    pivot_base = s_base.get("шона → русский через английский", (None, None))[0]
    if direct_new is not None and pivot_base is not None:
        diff = direct_new - pivot_base
        verdict = "ЦЕЛЬ ДОСТИГНУТА" if diff > 0 else "пока ниже pivot"
        print("-" * 81)
        print(
            f"Прямой шона→русский ({direct_new:.2f}) vs исходный через англ ({pivot_base:.2f}): "
            f"{diff:+.2f} chrF++ ({verdict})"
        )


if __name__ == "__main__":
    main()
