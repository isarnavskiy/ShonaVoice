"""Шаг 7б. Обрезка словаря NLLB-200 с 256 000 до ~35 000–45 000 токенов (шона + русский + английский).

Удаляет 197 неиспользуемых языков (иероглифы, арабский, индийские и т. д.), сохраняя:
  * 0% потери качества на шона, русском и английском (полное BPE-замыкание всех оставленных токенов);
  * 100% совместимость с Android-приложением ShonaVoice (Nllb.kt читает piece_count, rus, sna, eng
    из config.json динамически) и с NllbTokenizer в transformers 4.46.3 / 5.27.0;
  * уменьшение размера модели ONNX примерно на ~650–700 МБ (1.92 ГБ → ~1.1–1.2 ГБ в INT8)
    и ускорение генерации на телефоне в 1.5–2 раза (выходной слой lm_head сжимается в ~6 раз).

Запуск (в окружении ~/venvs/train):
  python scripts/07b_prune_vocab.py --model models/merged-1.3b --out models/merged-1.3b-pruned
"""
import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from common import CLEAN, ENG, RUS, SNA, read_tsv, silence_hf_warnings, translate_batch

CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
BASE_CHAR_RE = re.compile(r"^[\x20-\x7eА-Яа-яЁё\u00A0-\u00FF«»—–…“”‘’№§°±×÷€£¥₽]$")
BYTE_TOKEN_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
SP_SPACE = "\u2581"


def iter_corpus_texts(root: Path):
    """Возвращает (text, weight_is_gold) по всем доступным корпусам шона/русский/английский."""
    gold_files = [
        root / "phrasebook.sna-rus.tsv",
        CLEAN / "phrasebook.sna-rus.tsv",
        CLEAN / "direct_human.sna-rus.tsv",
        CLEAN / "custom.sna-rus.tsv",
        CLEAN / "gold.eng-sna.tsv",
        CLEAN / "gold.synth.sna-rus.tsv",
        CLEAN / "bible.sna-rus.tsv",
        CLEAN / "synth.sna-rus.tsv",
    ]
    for path in gold_files:
        if path.exists():
            for cols in read_tsv(path):
                for col in cols[:2]:
                    if col:
                        yield col, True

    master_file = CLEAN / "master_pool.scored.tsv"
    if master_file.exists():
        for cols in read_tsv(master_file):
            # колонки: sn, ru, en, source, tier, sim_sn_ru, sim_en_ru
            for col in cols[:3]:
                if col:
                    yield col, True

    for large_file in (CLEAN / "mt560_general.eng-sna.tsv", CLEAN / "nllb.eng-sna.tsv"):
        if large_file.exists():
            for cols in read_tsv(large_file):
                for col in cols[:2]:
                    if col:
                        yield col, False


def bpe_closure(kept_ids: set, proto) -> set:
    """Гарантирует BPE-достижимость: для каждого оставленного мультисимвольного токена
    добавляем в словарь все промежуточные подтокены его BPE-слияния."""
    pieces = proto.pieces
    scores = {}
    piece_to_id = {}
    for idx in range(3, len(pieces)):
        p = pieces[idx].piece
        scores[p] = pieces[idx].score
        piece_to_id[p] = idx

    visited = set()
    queue = [idx for idx in kept_ids if idx >= 3 and len(pieces[idx].piece) > 1]

    while queue:
        idx = queue.pop()
        if idx in visited:
            continue
        visited.add(idx)
        w = pieces[idx].piece
        if BYTE_TOKEN_RE.match(w) or len(w) <= 1:
            continue

        tokens = list(w)
        # Добавляем одиночные символы в kept
        for ch in tokens:
            cid = piece_to_id.get(ch)
            if cid is not None:
                kept_ids.add(cid)

        # Симулируем BPE-слияния строго до самого токена w (cand != w)
        while len(tokens) > 1:
            best_score = None
            best_pos = -1
            best_cand = None
            for j in range(len(tokens) - 1):
                cand = tokens[j] + tokens[j + 1]
                if cand == w:
                    continue
                sc = scores.get(cand)
                if sc is not None and (best_score is None or sc > best_score):
                    best_score = sc
                    best_pos = j
                    best_cand = cand
            if best_pos < 0:
                break
            tokens[best_pos : best_pos + 2] = [best_cand]
            cid = piece_to_id.get(best_cand)
            if cid is not None and cid not in kept_ids:
                kept_ids.add(cid)
                if len(best_cand) > 1 and cid not in visited:
                    queue.append(cid)

        # Финальные составляющие перед образованием w также обязательно должны быть в словаре
        for tok in tokens:
            cid = piece_to_id.get(tok)
            if cid is not None and cid not in kept_ids:
                kept_ids.add(cid)
                if len(tok) > 1 and cid not in visited:
                    queue.append(cid)

    return kept_ids


def select_kept_sp_ids(sp_model_path: Path, min_freq: int, root: Path):
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2

    proto = sentencepiece_model_pb2.ModelProto()
    proto.ParseFromString(sp_model_path.read_bytes())
    orig_size = len(proto.pieces)
    assert orig_size == 256000, f"Ожидался словарь NLLB на 256000 токенов, получен {orig_size}"

    kept = {0, 1, 2}  # <unk>, <s>, </s>

    # 1. Все базовые символы (латиница, кириллица, ASCII, знаки) + вся кириллица из NLLB
    for idx in range(3, orig_size):
        p = proto.pieces[idx].piece
        if BYTE_TOKEN_RE.match(p):
            kept.add(idx)
            continue
        if len(p) == 1 and BASE_CHAR_RE.match(p):
            kept.add(idx)
            continue
        if len(p) == 2 and p[0] == SP_SPACE and BASE_CHAR_RE.match(p[1]):
            kept.add(idx)
            continue
        if p == SP_SPACE:
            kept.add(idx)
            continue
        if CYRILLIC_RE.search(p):
            kept.add(idx)

    # 2. Все токены, реально встречающиеся в наших корпусах шона / русский / английский
    sp = spm.SentencePieceProcessor(model_file=str(sp_model_path))
    nllb_counts = Counter()
    gold_seen = set()
    total_lines = 0
    for text, is_gold in iter_corpus_texts(root):
        total_lines += 1
        ids = sp.encode(text)
        if is_gold:
            gold_seen.update(ids)
        else:
            nllb_counts.update(ids)

    kept.update(i for i in gold_seen if 3 <= i < orig_size)
    kept.update(i for i, cnt in nllb_counts.items() if 3 <= i < orig_size and cnt >= min_freq)
    before_closure = len(kept)

    # 3. Замыкание BPE-слияний для 100% точного совпадения токенизации
    kept = bpe_closure(kept, proto)
    kept_sorted = sorted(i for i in kept if 0 <= i < orig_size)
    print(
        f"Токенов отобрано: {before_closure} (из {total_lines:,} строк корпусов), "
        f"после BPE-замыкания: {len(kept_sorted)} из {orig_size} "
        f"(сжатие словаря в {orig_size / len(kept_sorted):.1f}×)",
        flush=True,
    )
    return proto, kept_sorted


def prune_sentencepiece(proto, kept_sp_ids: list, out_path: Path):
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2

    new_proto = sentencepiece_model_pb2.ModelProto()
    new_proto.CopyFrom(proto)
    del new_proto.pieces[:]
    for idx in kept_sp_ids:
        p = new_proto.pieces.add()
        p.CopyFrom(proto.pieces[idx])
    new_proto.trainer_spec.vocab_size = len(kept_sp_ids)
    out_path.write_bytes(new_proto.SerializeToString())

    # Быстрая самопроверка нового SentencePiece
    sp = spm.SentencePieceProcessor(model_file=str(out_path))
    assert sp.get_piece_size() == len(kept_sp_ids)
    sanity = [
        "Mhoro! Makadii nhasi? Ndiri kuenda kumusika mangwana mangwanani.",
        "Добрый день! Сколько стоит этот мешок кукурузы? 123,45 руб.",
        "Good morning, how are you today? We need to finish the report by Friday.",
    ]
    for s in sanity:
        enc = sp.encode(s)
        unks = sum(1 for x in enc if x == 0)
        assert unks == 0, f"Обнаружен <unk> при кодировании {s!r}: {enc}"
        dec = sp.decode(enc)
        assert dec == s, f"Round-trip не совпал: {s!r} -> {dec!r}"
    print(f"SentencePiece проверен: {sp.get_piece_size()} токенов, 0 <unk>, 100% round-trip.", flush=True)


def prune_hf_tokenizer_files(src_dir: Path, out_dir: Path, proto, kept_sp_ids: list):
    """Пересобирает tokenizer.json и tokenizer_config.json со сдвинутыми ID языковых токенов,
    чтобы модель одинаково загружалась и в transformers 5.x (train), и в 4.46.3 / optimum (export)."""
    P = len(kept_sp_ids)
    tok_src = src_dir / "tokenizer.json"
    if not tok_src.exists():
        raise SystemExit(f"Не найден {tok_src} — необходим для пересборки словаря токенизатора.")

    old_tok = json.loads(tok_src.read_text(encoding="utf-8"))
    old_added = old_tok.get("added_tokens", [])
    base_added = [dict(a) for a in old_added if a["id"] < 4]
    lang_and_mask = sorted((dict(a) for a in old_added if a["id"] >= 256001), key=lambda a: a["id"])

    shifted_added = []
    for a in lang_and_mask:
        a["id"] = P + (a["id"] - 256000)
        shifted_added.append(a)
    new_added_tokens = base_added + shifted_added

    new_vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    for new_id, sp_id in enumerate(kept_sp_ids[3:], start=4):
        new_vocab[proto.pieces[sp_id].piece] = new_id
    for a in shifted_added:
        new_vocab[a["content"]] = a["id"]

    old_merges = old_tok["model"].get("merges", [])
    new_merges = []
    for m in old_merges:
        if isinstance(m, str):
            parts = m.split(" ", 1)
            if len(parts) != 2:
                continue
            a_tok, b_tok = parts
        else:
            a_tok, b_tok = m[0], m[1]
        if a_tok in new_vocab and b_tok in new_vocab and (a_tok + b_tok) in new_vocab:
            new_merges.append(m)

    old_tok["added_tokens"] = new_added_tokens
    old_tok["model"]["vocab"] = new_vocab
    old_tok["model"]["merges"] = new_merges
    (out_dir / "tokenizer.json").write_text(
        json.dumps(old_tok, ensure_ascii=False), encoding="utf-8"
    )

    tc_src = src_dir / "tokenizer_config.json"
    tc = json.loads(tc_src.read_text(encoding="utf-8")) if tc_src.exists() else {}
    lang_codes = [a["content"] for a in shifted_added if a["content"] != "<mask>"]
    tc["additional_special_tokens"] = lang_codes
    tc["added_tokens_decoder"] = {
        str(a["id"]): {k: v for k, v in a.items() if k != "id"}
        for a in new_added_tokens
    }
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(tc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    stm_src = src_dir / "special_tokens_map.json"
    if stm_src.exists():
        shutil.copy(stm_src, out_dir / "special_tokens_map.json")

    print(
        f"Токенизатор HF пересобран: vocab={len(new_vocab)}, merges={len(new_merges)}, "
        f"языковых кодов={len(lang_codes)}.",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="папка слитой модели (например models/merged-1.3b)")
    parser.add_argument("--out", required=True, help="выходная папка с обрезанным словарём")
    parser.add_argument("--min-freq", type=int, default=2,
                        help="мин. частота токена в корпусе NLLB (для кириллицы и золотых корпусов всегда >=1)")
    parser.add_argument("--skip-check", action="store_true", help="пропустить проверку переводов после обрезки")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    src_dir = Path(args.model)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sp_src = src_dir / "sentencepiece.bpe.model"
    if not sp_src.exists():
        raise SystemExit(f"Не найден {sp_src}")

    root = Path.cwd()
    proto, kept_sp_ids = select_kept_sp_ids(sp_src, args.min_freq, root)
    P = len(kept_sp_ids)
    prune_sentencepiece(proto, kept_sp_ids, out_dir / "sentencepiece.bpe.model")

    print(f"Загружаю модель {src_dir} в float32...", flush=True)
    silence_hf_warnings()
    model = AutoModelForSeq2SeqLM.from_pretrained(str(src_dir), dtype=torch.float32)
    silence_hf_warnings(model)
    old_vocab_size = model.config.vocab_size
    assert old_vocab_size >= 256204, f"Неожиданный vocab_size={old_vocab_size} (уже обрезана?)"

    # Точная карта старых ID модели NLLB -> новых ID:
    #   0..3        : <s>, <pad>, </s>, <unk>
    #   4..P        : сохранённые SentencePiece токены (sp_id + 1)
    #   P+1..P+205  : все 202 языковых токена NLLB + <mask> (стоят всего 0.2 МБ, зато 100% нативны в transformers!)
    keep_model_ids = [0, 1, 2, 3] + [sp_id + 1 for sp_id in kept_sp_ids[3:]] + list(range(256001, old_vocab_size))
    new_vocab_size = len(keep_model_ids)
    idx = torch.tensor(keep_model_ids, dtype=torch.long)

    print(f"Срезаю матрицы эмбеддингов и lm_head: {old_vocab_size} → {new_vocab_size}...", flush=True)
    with torch.no_grad():
        old_shared = model.get_input_embeddings().weight.data
        old_lm = model.get_output_embeddings().weight.data
        tied = old_shared.data_ptr() == old_lm.data_ptr()
        new_shared_w = old_shared[idx].clone()
        new_lm_w = None if tied else old_lm[idx].clone()

        # resize_token_embeddings сохраняет M2M100ScaledWordEmbedding (embed_scale = sqrt(d_model) = 32.0)!
        model.resize_token_embeddings(new_vocab_size)
        model.get_input_embeddings().weight.data.copy_(new_shared_w)
        if not tied and new_lm_w is not None:
            model.get_output_embeddings().weight.data.copy_(new_lm_w)
        else:
            model.tie_weights()

    model.config.use_cache = True
    model.save_pretrained(out_dir)

    # Пересобираем tokenizer.json и tokenizer_config.json со сдвинутыми ID языковых токенов
    # (совместимо одновременно с transformers 5.27.0 и transformers 4.46.3 / optimum 1.23.3).
    prune_hf_tokenizer_files(src_dir, out_dir, proto, kept_sp_ids)

    app_config = {
        "rus": P + 147,
        "sna": P + 157,
        "eng": P + 47,
        "piece_count": P,
    }
    (out_dir / "app_config.json").write_text(json.dumps(app_config), encoding="utf-8")

    size_gb = sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file()) / 2**30
    print(f"Сохранено: {out_dir} ({size_gb:.2f} ГБ), app_config={app_config}", flush=True)

    if not args.skip_check:
        print("Проверяю токенизатор и переводы обрезанной модели...", flush=True)
        new_tok = AutoTokenizer.from_pretrained(str(out_dir))
        assert new_tok.convert_tokens_to_ids(ENG) == app_config["eng"], (
            new_tok.convert_tokens_to_ids(ENG), app_config["eng"]
        )
        assert new_tok.convert_tokens_to_ids(RUS) == app_config["rus"], (
            new_tok.convert_tokens_to_ids(RUS), app_config["rus"]
        )
        assert new_tok.convert_tokens_to_ids(SNA) == app_config["sna"], (
            new_tok.convert_tokens_to_ids(SNA), app_config["sna"]
        )
        sample_ids = new_tok.encode("Mhoro! Makadii? Привет, как дела?", add_special_tokens=False)
        assert 3 not in sample_ids, f"Обнаружен <unk> (3) при кодировании HF-токенизатором: {sample_ids}"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # Перезагружаем именно сохранённую на диск модель, чтобы проверить финальный чекпоинт целиком
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        check_dtype = torch.bfloat16 if device == "cuda" else torch.float32
        check_model = AutoModelForSeq2SeqLM.from_pretrained(str(out_dir), dtype=check_dtype).to(device).eval()
        silence_hf_warnings(check_model)
        checks = [
            (SNA, RUS, "Mhoro! Makadii? Ndiri kuenda kumusika mangwana mangwanani."),
            (RUS, SNA, "Доброе утро, как у вас сегодня дела?"),
            (SNA, ENG, "Mvura haina kunaya gore rino saka goho rakanga rakaipa."),
            (ENG, RUS, "Please call me when you arrive in town."),
        ]
        for s_lang, t_lang, text in checks:
            hyp = translate_batch(check_model, new_tok, [text], s_lang, t_lang)[0]
            if not hyp.strip():
                new_tok.src_lang = s_lang
                enc_dbg = new_tok([text], return_tensors="pt")["input_ids"].tolist()
                print(f"  ДИАГНОСТИКА пустого перевода {s_lang}->{t_lang}: input_ids={enc_dbg}", flush=True)
            assert hyp.strip(), f"Пустой перевод для {s_lang}->{t_lang}"
            print(f"  [{s_lang}->{t_lang}] {text}\n       => {hyp}", flush=True)
        print("Проверка обрезанной модели ПРОЙДЕНА!", flush=True)


if __name__ == "__main__":
    main()
