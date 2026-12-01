"""Compare Shona to Russian translation directly and via English on everyday phrases.

Shona sources come from NLLB English to Shona; references are hand-written Russian.
    python tools/compare_pivot.py <nllb dir> <derived decoder .onnx>
"""
import json, sys, re
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from pathlib import Path
import onnxruntime as ort, sentencepiece as spm, sacrebleu
from bench_nllb import session, translate
root = Path(sys.argv[1])
config = json.loads((root / "config.json").read_text()); config["eng"] = 256047
sp = spm.SentencePieceProcessor(model_file=str(root / "sentencepiece.bpe.model"))
L = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
enc, _ = session(root / "encoder.onnx", L, 4)
dec, _ = session(Path(sys.argv[2]), L, 4)
T = lambda s, d, t: translate(enc, dec, sp, config, s, d, t)[0]
pairs = [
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
sna = [T("eng", "sna", e) for e, _ in pairs]
ref = [r for _, r in pairs]
def asr_like(t): return re.sub(r"\s+", " ", re.sub(r"[^\w\s'-]", " ", t.lower())).strip()
res = {}
for name, src in [("punct", sna), ("asr_like", [asr_like(s) for s in sna])]:
    direct = [T("sna", "rus", s) for s in src]
    eng = [T("sna", "eng", s) for s in src]
    piv = [T("eng", "rus", e) for e in eng]
    res[name] = (sacrebleu.corpus_chrf(direct, [ref], word_order=2).score, sacrebleu.corpus_chrf(piv, [ref], word_order=2).score,
                 sacrebleu.corpus_chrf(eng, [[e for e, _ in pairs]], word_order=2).score)
    print(name, "direct %.1f  pivot %.1f  sna->eng vs original %.1f" % res[name])
    for s, d, e, p, r in list(zip(src, direct, eng, piv, ref))[:18]:
        print(f"  SN {s}\n  D  {d}\n  EN {e}\n  P  {p}\n  R  {r}")
# run-on: pairs of sentences joined without punctuation, as ASR gives
joined = [asr_like(sna[i] + " " + sna[i+1]) for i in range(0, len(sna), 2)]
jref = [ref[i] + " " + ref[i+1] for i in range(0, len(ref), 2)]
d = [T("sna", "rus", s) for s in joined]; p = [T("eng", "rus", T("sna", "eng", s)) for s in joined]
print("joined direct %.1f pivot %.1f" % (sacrebleu.corpus_chrf(d, [jref], word_order=2).score, sacrebleu.corpus_chrf(p, [jref], word_order=2).score))
for s, a, b in zip(joined, d, p): print(f"  SN {s}\n  D  {a}\n  P  {b}")
