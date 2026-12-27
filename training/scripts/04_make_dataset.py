"""Шаг 4 (v4). Сборка сбалансированной обучающей смеси из единого мастер-пула.

Рецепт v4 (при наличии data/clean/master_pool.scored.tsv):
  шона → русский (~50% + 30% ASR-аугментации — строчные без пунктуации):
    * phrasebook (×5), custom/YouTube (×4), textbook/веб-разговорники (×4)
    * direct_human (Belebele Q&A + UDHR+, ×3), gold (SMOL/LAFAND/OPUS/Pontoon/AfriMGSM, ×3)
    * mt560 (светская человеческая проза, до 80 000 лучших по LaBSE)
    * web (finetranslations + NLLB + CCAligned с LaBSE >= 0.72, до 30 000)
    * bible (жёсткий потолок <= 3 000)
  русский → шона (~30% от чистых sn→ru, НОЛЬ веб-краула!):
    * только чистые человеческие слои: phrasebook (×4), custom (×3), direct_human (×3),
      textbook (×3), gold (×2), mt560 (sim_sn_ru >= 0.74), bible (<= 2 000)
  якоря (~20%):
    * шона ↔ английский (по 15 000 в каждую сторону из mt560_general + NLLB вне sn→ru)
    * английский → русский (15 000 из master_pool с sim_en_ru >= 0.84)
  контроль dev.jsonl:
    * NTREX dev (до 300) + FLEURS dev (до 100, устная речь, если доступен).

При отсутствии master_pool.scored.tsv (или --no-master, напр. --smoke-test) сохранена полная совместимость с v3.

Запуск: python scripts/04_make_dataset.py
"""
import argparse
import random
import re
from collections import defaultdict
from pathlib import Path

from common import (CLEAN, ENG, RUS, SNA, TRAIN, benchmark, benchmark_available,
                    format_with_context, read_tsv, resolve_benchmark, write_jsonl)


def asr_like(text: str) -> str:
    """Формат выхода распознавателя речи MMS-1B: строчные без пунктуации."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s'-]", " ", text.lower())).strip()


def pairs(path: Path, quiet: bool = False):
    if not path.exists():
        if not quiet:
            print(f"  ВНИМАНИЕ: нет {path}, пропускаю")
        return []
    return [(c[0], c[1]) for c in read_tsv(path) if len(c) >= 2 and c[0] and c[1]]


def load_scored_pairs(path: Path, min_sim: float):
    if not path.exists():
        return []
    kept = []
    for c in read_tsv(path):
        if len(c) < 3 or not c[0] or not c[1]:
            continue
        try:
            if float(c[2]) >= min_sim:
                kept.append((c[0], c[1]))
        except ValueError:
            pass
    return kept


def load_en_ru(paths, min_score: float = 0.82):
    high, all_pairs = [], []
    for path in paths:
        if not path.exists():
            continue
        for c in read_tsv(path):
            if len(c) < 2 or not c[0] or not c[1]:
                continue
            all_pairs.append((c[0], c[1]))
            if len(c) >= 3:
                try:
                    if float(c[2]) >= min_score:
                        high.append((c[0], c[1]))
                except ValueError:
                    pass
    return high if high else all_pairs


def build_dev(args):
    bench = resolve_benchmark(args.benchmark, "dev")
    dev_sn, dev_ru = benchmark(bench, SNA, "dev"), benchmark(bench, RUS, "dev")
    dev = [
        {"src_lang": SNA, "tgt_lang": RUS, "src": s, "tgt": r, "from": f"{bench}-dev"}
        for s, r in zip(dev_sn, dev_ru)
    ][: args.dev_size]
    if getattr(args, "context_dev", False) and len(dev_sn) >= 2:
        max_ctx_dev = min(150, len(dev_sn) - 1)
        for i in range(1, max_ctx_dev + 1):
            dev.append({
                "src_lang": SNA,
                "tgt_lang": RUS,
                "src": format_with_context(dev_ru[i - 1], dev_sn[i], args.context_max_prev_chars),
                "tgt": dev_ru[i],
                "from": f"{bench}-dev-ctx",
            })
    if args.fleurs_dev_size > 0 and bench != "fleurs" and benchmark_available("fleurs", "dev"):
        f_sn, f_ru = benchmark("fleurs", SNA, "dev"), benchmark("fleurs", RUS, "dev")
        dev += [
            {"src_lang": SNA, "tgt_lang": RUS, "src": s, "tgt": r, "from": "fleurs-dev"}
            for s, r in zip(f_sn, f_ru)
        ][: args.fleurs_dev_size]
    return bench, dev


def build_from_master(args, rnd: random.Random):
    master_path = Path(args.master)
    by_tier = defaultdict(list)
    en_ru_hi = []
    en_ru_all = []
    for c in read_tsv(master_path):
        if len(c) < 7 or not c[0] or not c[1]:
            continue
        sn, ru, en, src, tier = c[0], c[1], c[2], c[3], c[4]
        try:
            sim_sn = float(c[5])
            sim_en = float(c[6])
        except ValueError:
            continue
        rec = {"sn": sn, "ru": ru, "en": en, "source": src, "tier": tier, "sim_sn": sim_sn, "sim_en": sim_en}
        by_tier[tier].append(rec)
        if en:
            en_ru_all.append((en, ru))
            if sim_en >= 0.84:
                en_ru_hi.append((en, ru))

    def mk(rec, rev=False):
        if rev:
            return {"src_lang": RUS, "tgt_lang": SNA, "src": rec["ru"], "tgt": rec["sn"], "from": rec["source"]}
        return {"src_lang": SNA, "tgt_lang": RUS, "src": rec["sn"], "tgt": rec["ru"], "from": rec["source"]}

    # 1. Прямое направление шона → русский
    sn_ru_clean = []
    used_sn = set()

    def add_tier(tier_name: str, mult: int, limit: int = 0, min_sim: float = 0.0, sort_best: bool = False):
        pool = [r for r in by_tier.get(tier_name, []) if r["sim_sn"] >= min_sim]
        if sort_best:
            pool.sort(key=lambda r: r["sim_sn"], reverse=True)
        else:
            rnd.shuffle(pool)
        if limit > 0:
            pool = pool[:limit]
        for r in pool:
            used_sn.add(r["sn"])
        for _ in range(max(1, mult)):
            sn_ru_clean.extend(mk(r) for r in pool)
        return len(pool)

    n_pb = add_tier("phrasebook", args.phrasebook_repeat)
    n_cu = add_tier("custom", args.custom_repeat)
    n_tb = add_tier("textbook", args.textbook_repeat)
    n_dh = add_tier("direct_human", args.direct_repeat)
    n_go = add_tier("gold", args.gold_repeat)
    n_mt = add_tier("mt560", 1, limit=args.mt560_max, sort_best=True)
    n_wb = add_tier("web", 1, limit=args.web_max, min_sim=0.72, sort_best=True)
    n_bi = add_tier("bible", 1, limit=args.bible_max)

    # ASR-аугментация (30% от чистых sn→ru)
    sn_ru_asr = []
    if sn_ru_clean and args.asr_aug_share > 0:
        k = min(len(sn_ru_clean), int(len(sn_ru_clean) * args.asr_aug_share))
        for x in rnd.sample(sn_ru_clean, k):
            s_asr = asr_like(x["src"])
            if len(s_asr) >= 3 and s_asr != x["src"]:
                sn_ru_asr.append({"src_lang": SNA, "tgt_lang": RUS, "src": s_asr, "tgt": x["tgt"],
                                  "from": x["from"] + "-asr"})

    # Склейки 2 фраз без пунктуации (как длинная слитная речь ASR, ТОЛЬКО sn→ru!)
    sn_ru_concat = []
    if sn_ru_clean and args.concat_share > 0:
        non_bible = [x for x in sn_ru_clean if "bible" not in x["from"]]
        pool_cat = non_bible if len(non_bible) >= 100 else sn_ru_clean
        k_cat = int(len(sn_ru_clean) * args.concat_share)
        attempts = 0
        max_attempts = max(k_cat * 4, 1000)
        while len(sn_ru_concat) < k_cat and attempts < max_attempts:
            attempts += 1
            a = pool_cat[rnd.randrange(len(pool_cat))]
            b = pool_cat[rnd.randrange(len(pool_cat))]
            if a["src"] == b["src"]:
                continue
            s_cat = f"{asr_like(a['src'])} {asr_like(b['src'])}".strip()
            r_cat = f"{a['tgt'].strip()} {b['tgt'].strip()}".strip()
            if 10 <= len(s_cat) <= 240 and 10 <= len(r_cat) <= 280:
                sn_ru_concat.append({"src_lang": SNA, "tgt_lang": RUS, "src": s_cat, "tgt": r_cat,
                                     "from": "concat-asr"})

    # Реальные шумные пары OmniASR (ТОЛЬКО sn→ru, никогда в ru→sn!)
    sn_ru_omni = []
    n_omni_unique = 0
    omni_raw = []
    if args.omniasr_pairs:
        omni_raw = pairs(Path(args.omniasr_pairs))
        n_omni_unique = len(omni_raw)
        for _ in range(max(1, args.omniasr_repeat)):
            sn_ru_omni.extend(
                {"src_lang": SNA, "tgt_lang": RUS, "src": s, "tgt": r, "from": "omniasr-noise"}
                for s, r in omni_raw
            )

    # Контекстные пары (v6: prev_ru ||| cur_sn -> cur_ru и prev_sn ||| cur_ru -> cur_sn)
    sn_ru_ctx = []
    ru_sn_ctx = []
    if args.context_pairs and Path(args.context_pairs).exists():
        ctx_rows = [c for c in read_tsv(Path(args.context_pairs)) if len(c) >= 5 and c[0] and c[1] and c[2] and c[3]]
        priority_prefixes = ("custom", "phrasebook", "direct_human", "textbook", "gold", "mt560")
        hi_ctx = [c for c in ctx_rows if c[4].startswith(priority_prefixes)]
        lo_ctx = [c for c in ctx_rows if not c[4].startswith(priority_prefixes)]
        rnd.shuffle(hi_ctx)
        rnd.shuffle(lo_ctx)
        picked_sn_ctx = (hi_ctx + lo_ctx)[: args.context_max]
        ru_pool = [c[1] for c in ctx_rows]
        sn_pool = [c[0] for c in ctx_rows]
        for prev_sn, prev_ru, cur_sn, cur_ru, origin in picked_sn_ctx:
            use_prev = rnd.choice(ru_pool) if (ru_pool and rnd.random() < args.context_distractor_share) else prev_ru
            cur_in = asr_like(cur_sn) if rnd.random() < args.context_asr_share else cur_sn
            if len(cur_in) < 3:
                cur_in = cur_sn
            sn_ru_ctx.append({
                "src_lang": SNA,
                "tgt_lang": RUS,
                "src": format_with_context(use_prev, cur_in, args.context_max_prev_chars),
                "tgt": cur_ru,
                "from": f"ctx-{origin}",
            })
        # Устойчивость на шумном выходе OmniASR при наличии случайного предыдущего контекста (20% от omni_raw)
        if omni_raw and ru_pool:
            k_omni_ctx = max(1, int(len(omni_raw) * 0.20))
            for s, r in rnd.sample(omni_raw, min(len(omni_raw), k_omni_ctx)):
                sn_ru_ctx.append({
                    "src_lang": SNA,
                    "tgt_lang": RUS,
                    "src": format_with_context(rnd.choice(ru_pool), s, args.context_max_prev_chars),
                    "tgt": r,
                    "from": "ctx-omniasr-distractor",
                })
        # Обратное направление ru→sn с контекстом: ТОЛЬКО чистые человеческие/mt560 слои (без веб-краула!)
        rev_candidates = [c for c in hi_ctx if "web" not in c[4] and "ft-" not in c[4]]
        rnd.shuffle(rev_candidates)
        for prev_sn, prev_ru, cur_sn, cur_ru, origin in rev_candidates[: args.context_rev_max]:
            use_prev = rnd.choice(sn_pool) if (sn_pool and rnd.random() < args.context_distractor_share) else prev_sn
            ru_sn_ctx.append({
                "src_lang": RUS,
                "tgt_lang": SNA,
                "src": format_with_context(use_prev, cur_ru, args.context_max_prev_chars),
                "tgt": cur_sn,
                "from": f"ctx-rev-{origin}",
            })

    sn_ru = sn_ru_clean + sn_ru_asr + sn_ru_concat + sn_ru_omni + sn_ru_ctx

    # 2. Обратное направление русский → шона (НОЛЬ веб-краула!)
    rev_priority = []
    for tier_name, mult in [("phrasebook", 4), ("custom", 3), ("direct_human", 3), ("textbook", 3), ("gold", 2)]:
        for _ in range(mult):
            rev_priority.extend(mk(r, rev=True) for r in by_tier.get(tier_name, []))

    mt_rev = [r for r in by_tier.get("mt560", []) if r["sim_sn"] >= args.rev_mt560_min_sim]
    mt_rev.sort(key=lambda r: r["sim_sn"], reverse=True)
    bible_rev = list(by_tier.get("bible", []))
    rnd.shuffle(bible_rev)
    bible_rev = bible_rev[: min(2000, args.bible_max)]

    rev_target = int(len(sn_ru_clean) * args.reverse_share)
    if len(rev_priority) >= rev_target:
        ru_sn = rev_priority
    else:
        need = rev_target - len(rev_priority)
        rest = [mk(r, rev=True) for r in bible_rev] + [mk(r, rev=True) for r in mt_rev[: max(0, need - len(bible_rev))]]
        ru_sn = rev_priority + rest[:need]

    # 3. Якоря шона ↔ английский (преимущественно mt560_general + nllb вне sn→ru)
    mt_en_sn = pairs(CLEAN / "mt560_general.eng-sna.tsv", quiet=True)
    nllb_en_sn = pairs(CLEAN / "nllb.eng-sna.tsv", quiet=True)
    anchor_pool = [(e, s) for e, s in mt_en_sn if s not in used_sn]
    if len(anchor_pool) < 2 * args.english_pairs:
        anchor_pool += [(e, s) for e, s in nllb_en_sn if s not in used_sn]
    if len(anchor_pool) < 2 * args.english_pairs:
        anchor_pool = mt_en_sn + nllb_en_sn
    rnd.shuffle(anchor_pool)
    picked = anchor_pool[: 2 * args.english_pairs]
    half = len(picked) // 2
    sn_en = [{"src_lang": SNA, "tgt_lang": ENG, "src": s, "tgt": e, "from": "anchor-en"} for e, s in picked[:half]]
    en_sn_rows = [{"src_lang": ENG, "tgt_lang": SNA, "src": e, "tgt": s, "from": "anchor-en"} for e, s in picked[half:]]

    # 4. Якоря английский → русский (sim_en_ru >= 0.84)
    en_ru_pool = en_ru_hi if len(en_ru_hi) >= args.en_ru_pairs else en_ru_all
    rnd.shuffle(en_ru_pool)
    en_ru_rows = [{"src_lang": ENG, "tgt_lang": RUS, "src": e, "tgt": r, "from": "anchor-enru"}
                  for e, r in en_ru_pool[: args.en_ru_pairs]]

    train = sn_ru + ru_sn + ru_sn_ctx + sn_en + en_sn_rows + en_ru_rows
    rnd.shuffle(train)
    n = write_jsonl(Path(args.train_out), train)

    bench, dev = build_dev(args)
    write_jsonl(Path(args.dev_out), dev)

    extra_info = ""
    if sn_ru_concat:
        extra_info += f", concat +{len(sn_ru_concat)}"
    if sn_ru_omni:
        extra_info += f", OmniASR +{n_omni_unique}×{max(1, args.omniasr_repeat)}"
    if sn_ru_ctx:
        extra_info += f", ctx +{len(sn_ru_ctx)}"
    print(
        f"[v4/v5/v6 master] шона→русский: {len(sn_ru):>7} "
        f"(разговорник {n_pb}×{args.phrasebook_repeat}, custom {n_cu}×{args.custom_repeat}, "
        f"учебники/веб {n_tb}×{args.textbook_repeat}, прямые {n_dh}×{args.direct_repeat}, "
        f"золотые {n_go}×{args.gold_repeat}, mt560 {n_mt}, web {n_wb}, Библия {n_bi}, ASR +{len(sn_ru_asr)}{extra_info})"
    )
    print(f"[v4/v5/v6 master] русский→шона: {len(ru_sn) + len(ru_sn_ctx):>7} (ТОЛЬКО человеческие слои + mt560>={args.rev_mt560_min_sim}, ctx +{len(ru_sn_ctx)}, веб-краула: 0)")
    print(f"[v4 master] шона→англ.:   {len(sn_en):>7}")
    print(f"[v4 master] англ.→шона:   {len(en_sn_rows):>7}")
    print(f"[v4 master] англ.→рус.:   {len(en_ru_rows):>7}")
    print(f"Всего: {n} пар → {args.train_out}; контроль ({bench}+fleurs): {len(dev)} → {args.dev_out}")


def build_legacy_v3(args, rnd: random.Random):
    bible_path = CLEAN / "bible.filtered.tsv" if (CLEAN / "bible.filtered.tsv").exists() else CLEAN / "bible.sna-rus.tsv"
    bible = pairs(bible_path)
    if args.bible_max > 0:
        rnd.shuffle(bible)
        bible = bible[: args.bible_max]

    synth_path = Path(args.synth)
    gold_path = Path(args.gold_synth)
    custom_path = Path(args.custom)

    synth = pairs(synth_path)
    gold = pairs(gold_path, quiet=True)
    custom = pairs(custom_path, quiet=True)
    en_sn = pairs(CLEAN / "nllb.eng-sna.tsv")

    sn_ru_clean = [{"src_lang": SNA, "tgt_lang": RUS, "src": s, "tgt": r, "from": "bible"} for s, r in bible]
    sn_ru_clean += [{"src_lang": SNA, "tgt_lang": RUS, "src": s, "tgt": r, "from": "synth"} for s, r in synth]
    for _ in range(max(1, args.gold_repeat)):
        sn_ru_clean += [{"src_lang": SNA, "tgt_lang": RUS, "src": s, "tgt": r, "from": "gold"} for s, r in gold]
    for _ in range(max(1, args.custom_repeat)):
        sn_ru_clean += [{"src_lang": SNA, "tgt_lang": RUS, "src": s, "tgt": r, "from": "custom"} for s, r in custom]

    scored_path = synth_path.with_suffix(".scored.tsv")
    synth_hi = load_scored_pairs(scored_path, args.rev_min_sim) or synth
    rev_pool = (
        [{"src_lang": RUS, "tgt_lang": SNA, "src": r, "tgt": s, "from": "custom"} for s, r in custom] * max(1, args.custom_repeat)
        + [{"src_lang": RUS, "tgt_lang": SNA, "src": r, "tgt": s, "from": "gold"} for s, r in gold] * max(1, min(2, args.gold_repeat))
        + [{"src_lang": RUS, "tgt_lang": SNA, "src": r, "tgt": s, "from": "bible"} for s, r in bible]
        + [{"src_lang": RUS, "tgt_lang": SNA, "src": r, "tgt": s, "from": "synth-hi"} for s, r in synth_hi]
    )
    rev_target = int(len(sn_ru_clean) * args.reverse_share)
    if len(rev_pool) > rev_target:
        priority = [x for x in rev_pool if x["from"] in ("custom", "gold")]
        rest = [x for x in rev_pool if x["from"] not in ("custom", "gold")]
        rnd.shuffle(rest)
        ru_sn = priority + rest[: max(0, rev_target - len(priority))]
    else:
        ru_sn = rev_pool

    sn_ru_asr = []
    if sn_ru_clean and args.asr_aug_share > 0:
        k = min(len(sn_ru_clean), int(len(sn_ru_clean) * args.asr_aug_share))
        for x in rnd.sample(sn_ru_clean, k):
            s_asr = asr_like(x["src"])
            if len(s_asr) >= 3 and s_asr != x["src"]:
                sn_ru_asr.append({"src_lang": SNA, "tgt_lang": RUS, "src": s_asr, "tgt": x["tgt"],
                                  "from": x["from"] + "-asr"})
    sn_ru = sn_ru_clean + sn_ru_asr

    synth_sn_set = {s for s, _ in synth}
    en_sn_pool = [(e, s) for e, s in en_sn if s not in synth_sn_set]
    if len(en_sn_pool) < 2 * args.english_pairs:
        en_sn_pool = list(en_sn)
    rnd.shuffle(en_sn_pool)
    picked = en_sn_pool[: 2 * args.english_pairs]
    half = len(picked) // 2
    sn_en = [{"src_lang": SNA, "tgt_lang": ENG, "src": s, "tgt": e, "from": "nllb"} for e, s in picked[:half]]
    en_sn_rows = [{"src_lang": ENG, "tgt_lang": SNA, "src": e, "tgt": s, "from": "nllb"} for e, s in picked[half:]]

    en_ru_files = [gold_path.with_suffix(".eng-rus.tsv"), synth_path.with_suffix(".eng-rus.tsv")]
    en_ru_pool = load_en_ru(en_ru_files, min_score=0.82)
    if len(en_ru_pool) < args.en_ru_pairs:
        en_ru_pool = load_en_ru(en_ru_files, min_score=0.0)
    rnd.shuffle(en_ru_pool)
    en_ru_rows = [{"src_lang": ENG, "tgt_lang": RUS, "src": e, "tgt": r, "from": "synth-enru"}
                  for e, r in en_ru_pool[: args.en_ru_pairs]]

    train = sn_ru + ru_sn + sn_en + en_sn_rows + en_ru_rows
    rnd.shuffle(train)
    n = write_jsonl(Path(args.train_out), train)
    bench, dev = build_dev(args)
    write_jsonl(Path(args.dev_out), dev)
    print(f"[v3/smoke] Всего: {n} пар → {args.train_out}; контроль ({bench}): {len(dev)} → {args.dev_out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--master", default=str(CLEAN / "master_pool.scored.tsv"),
                        help="единый оценённый пул v4 (если есть — используется он)")
    parser.add_argument("--no-master", action="store_true", help="принудительно режим --synth (для smoke-test)")
    parser.add_argument("--reverse-share", type=float, default=0.30, help="доля русский→шона от чистых шона→русский")
    parser.add_argument("--rev-min-sim", type=float, default=0.72)
    parser.add_argument("--rev-mt560-min-sim", type=float, default=0.74)
    parser.add_argument("--mt560-max", type=int, default=80_000)
    parser.add_argument("--web-max", type=int, default=30_000)
    parser.add_argument("--bible-max", type=int, default=3_000)
    parser.add_argument("--english-pairs", type=int, default=15_000)
    parser.add_argument("--en-ru-pairs", type=int, default=15_000)
    parser.add_argument("--phrasebook-repeat", type=int, default=5)
    parser.add_argument("--custom-repeat", type=int, default=4)
    parser.add_argument("--textbook-repeat", type=int, default=4)
    parser.add_argument("--direct-repeat", type=int, default=3)
    parser.add_argument("--gold-repeat", type=int, default=3)
    parser.add_argument("--asr-aug-share", type=float, default=0.30)
    parser.add_argument("--omniasr-pairs", default="",
                        help="TSV реальных шумных пар OmniASR (hyp_sn \\t ru), добавляется ТОЛЬКО в sn→ru")
    parser.add_argument("--omniasr-repeat", type=int, default=3,
                        help="Сколько раз повторять реальные пары OmniASR в sn→ru")
    parser.add_argument("--concat-share", type=float, default=0.0,
                        help="Доля склеек 2 фраз без пунктуации (как длинная слитная речь ASR), ТОЛЬКО в sn→ru")
    parser.add_argument("--context-pairs", default="",
                        help="TSV последовательных пар (prev_sn, prev_ru, cur_sn, cur_ru, origin) для v6")
    parser.add_argument("--context-max", type=int, default=60_000, help="Макс. контекстных примеров sn→ru")
    parser.add_argument("--context-rev-max", type=int, default=15_000, help="Макс. контекстных примеров ru→sn")
    parser.add_argument("--context-asr-share", type=float, default=0.40,
                        help="Доля контекстных пар sn→ru с cur_sn в формате ASR")
    parser.add_argument("--context-distractor-share", type=float, default=0.12,
                        help="Доля контекстных пар со случайным несвязанным prev (защита от галлюцинаций)")
    parser.add_argument("--context-max-prev-chars", type=int, default=140,
                        help="Макс. длина хвоста предыдущей фразы в символах")
    parser.add_argument("--context-dev", action="store_true",
                        help="Добавить последовательные контекстные пары из dev в dev.jsonl")
    parser.add_argument("--synth", default=str(CLEAN / "synth.sna-rus.tsv"))
    parser.add_argument("--gold-synth", default=str(CLEAN / "gold.synth.sna-rus.tsv"))
    parser.add_argument("--custom", default=str(CLEAN / "custom.sna-rus.tsv"))
    parser.add_argument("--train-out", default=str(TRAIN / "train.jsonl"))
    parser.add_argument("--dev-out", default=str(TRAIN / "dev.jsonl"))
    parser.add_argument("--dev-size", type=int, default=300)
    parser.add_argument("--fleurs-dev-size", type=int, default=100)
    parser.add_argument("--benchmark", default="auto", choices=("auto", "flores", "ntrex", "fleurs"))
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rnd = random.Random(args.seed)

    if not args.no_master and Path(args.master).exists():
        build_from_master(args, rnd)
    else:
        build_legacy_v3(args, rnd)


if __name__ == "__main__":
    main()
