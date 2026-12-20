"""Compare NLLB models and translation routes on everyday phrases (report only).

Each argument is NAME=DIR[:DECODER]. DIR holds encoder.onnx, config.json and sentencepiece.bpe.model;
DECODER defaults to DIR/decoder.onnx and must have the app's next_token output.

    python tools/variants/check_nllb.py 600M=nllb:nllb/decoder-ba134a53694df232.onnx 1.3B=nllb-1.3b
"""
import json
import re
import sys
import time
from pathlib import Path

import onnxruntime as ort
import sacrebleu
import sentencepiece as spm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_nllb import session, translate  # noqa: E402

# English sources with hand-written Russian references (tools/compare_pivot.py) plus Russian phrases.
PAIRS = [
    ("Good morning, how are you today?", "Доброе утро, как у вас сегодня дела?"),
    ("We need to finish the report by Friday.", "Нам нужно закончить отчёт к пятнице."),
    ("The children are going to school tomorrow morning.", "Дети пойдут в школу завтра утром."),
    ("How much does this bag of maize cost?", "Сколько стоит этот мешок кукурузы?"),
    ("My mother is sick and she is in the hospital.", "Моя мать больна и лежит в больнице."),
    ("Please call me when you arrive in town.", "Пожалуйста, позвоните мне, когда приедете в город."),
    ("The rain did not fall this year, so the harvest was poor.", "В этом году не было дождей, поэтому урожай был плохой."),
    ("I would like to thank everyone who came to the meeting.", "Я хотел бы поблагодарить всех, кто пришёл на собрание."),
    ("Where is the nearest bus station?", "Где ближайшая автобусная станция?"),
    ("We will discuss the price of fuel and electricity.", "Мы обсудим цены на топливо и электричество."),
    ("The government promised to build a new clinic in our village.", "Правительство обещало построить новую клинику в нашей деревне."),
    ("He has been working on the farm for ten years.", "Он работает на ферме уже десять лет."),
    ("Do you understand what I am saying?", "Вы понимаете, что я говорю?"),
    ("The water in the river is not safe to drink.", "Воду из реки пить небезопасно."),
    ("Our team won the football match yesterday.", "Наша команда вчера выиграла футбольный матч."),
    ("I lost my phone at the market this afternoon.", "Я потерял телефон на рынке сегодня днём."),
    ("Teachers want higher salaries and better working conditions.", "Учителя хотят более высоких зарплат и лучших условий труда."),
    ("Let us pray before we eat.", "Давайте помолимся перед едой."),
]
SHONA = [
    "Zita rako ndiani? Ndinokutendai zvikuru.",
    "Ndiri kuenda kumusika mangwana mangwanani.",
    "Mhoro! Makadii?",
    "Mvura haina kunaya gore rino saka goho rakanga rakaipa.",
    "Vana vari kuenda kuchikoro mangwana.",
]


def asr_like(text):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s'-]", " ", text.lower())).strip()


def main():
    models = {}
    for spec in sys.argv[1:]:
        name, rest = spec.split("=", 1)
        folder, _, decoder = rest.partition(":")
        root = Path(folder)
        config = json.loads((root / "config.json").read_text())
        config.setdefault("eng", 256047)
        sp = spm.SentencePieceProcessor(model_file=str(root / "sentencepiece.bpe.model"))
        level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        enc, enc_load = session(root / "encoder.onnx", level, 4)
        dec, dec_load = session(Path(decoder) if decoder else root / "decoder.onnx", level, 4)
        print(f"{name}: loaded in {enc_load + dec_load:.1f} s", flush=True)
        stats = {"tokens": 0, "seconds": 0.0}

        def run(src, dst, text, enc=enc, dec=dec, sp=sp, config=config, stats=stats):
            started = time.perf_counter()
            out, count = translate(enc, dec, sp, config, src, dst, text)
            stats["seconds"] += time.perf_counter() - started
            stats["tokens"] += count
            return out
        models[name] = (run, stats)

    first = next(iter(models.values()))[0]
    # One fixed set of Shona inputs for every model: the first model's English -> Shona.
    sna = [asr_like(first("eng", "sna", e)) for e, _ in PAIRS]
    refs = [r for _, r in PAIRS]
    report = {}
    for name, (run, stats) in models.items():
        direct = [run("sna", "rus", s) for s in sna]
        english = [run("sna", "eng", s) for s in sna]
        pivot = [run("eng", "rus", e) for e in english]
        report[name] = {
            "sn_ru_direct_chrf": round(sacrebleu.corpus_chrf(direct, [refs], word_order=2).score, 1),
            "sn_ru_pivot_chrf": round(sacrebleu.corpus_chrf(pivot, [refs], word_order=2).score, 1),
            "sn_en_chrf": round(sacrebleu.corpus_chrf(english, [[e for e, _ in PAIRS]], word_order=2).score, 1),
        }
        ru_sn = [run("rus", "sna", r) for r in refs[:6]]
        report[name]["ms_per_token"] = round(1000 * stats["seconds"] / max(1, stats["tokens"]), 1)
        print(f"\n== {name}: {json.dumps(report[name])}", flush=True)
        for s, d, p in list(zip(sna, direct, pivot))[:6]:
            print(f"  SN {s}\n   direct {d}\n   pivot  {p}")
        for r, t in zip(refs[:6], ru_sn):
            print(f"  RU {r}\n   -> {t}")
        for s in SHONA:
            print(f"  SN {s}\n   direct {run('sna', 'rus', s)}\n   pivot  {run('eng', 'rus', run('sna', 'eng', s))}")
    print("\nREPORT " + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
