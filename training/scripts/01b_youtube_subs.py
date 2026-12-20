"""Сбор параллельных субтитров с YouTube для дообучения переводчика шона ↔ русский / английский.

Как работает:
  1) Берёт список ссылок на видео, плейлисты или каналы из data/custom/youtube_urls.txt (или аргументов).
  2) Через yt-dlp скачивает ТОЛЬКО субтитры (.vtt) на языках sn, ru, en (само видео не скачивается!).
     По умолчанию берутся ручные (человеческие) субтитры; для включения автосубтитров добавьте --allow-auto.
  3) Выравнивает реплики по пересечению таймкодов и сохраняет пары в:
       data/custom/youtube.sna-rus.tsv   (если у ролика есть дорожки sn и ru)
       data/custom/youtube.eng-sna.tsv   (если у ролика есть дорожки sn и en)
  4) Дальше стандартный конвейер (02_clean.py → 03_synthetic.py → 04_make_dataset.py) сам очистит,
     проверит на утечку с тестами и отфильтрует пары моделью LaBSE!

Установка yt-dlp (один раз в окружении ~/venvs/train):
  pip install yt-dlp

Запуск:
  python scripts/01b_youtube_subs.py
  python scripts/01b_youtube_subs.py "https://www.youtube.com/watch?v=..." --allow-auto
"""
import argparse
import html
import re
import shutil
import subprocess
import sys
from pathlib import Path

from common import DATA, normalize, write_tsv

CUSTOM = DATA / "custom"
SUBS_DIR = CUSTOM / "yt_subs"
URLS_FILE = CUSTOM / "youtube_urls.txt"

TIME_RE = re.compile(
    r"(?P<sh>\d{1,2}:)?(?P<sm>\d{2}):(?P<ss>\d{2})[.,](?P<sms>\d{3})\s*-->\s*"
    r"(?P<eh>\d{1,2}:)?(?P<em>\d{2}):(?P<es>\d{2})[.,](?P<ems>\d{3})"
)
TAG_RE = re.compile(r"<[^>]+>")


def to_sec(h, m, s, ms) -> float:
    hours = int(h[:-1]) if h else 0
    return hours * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_vtt(path: Path):
    """Разбирает WebVTT на список (start_sec, end_sec, text) с очисткой бегущих дублей YouTube."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    cues = []
    i = 0
    while i < len(lines):
        m = TIME_RE.search(lines[i])
        if not m:
            i += 1
            continue
        start = to_sec(m.group("sh"), m.group("sm"), m.group("ss"), m.group("sms"))
        end = to_sec(m.group("eh"), m.group("em"), m.group("es"), m.group("ems"))
        i += 1
        buf = []
        while i < len(lines) and lines[i].strip():
            txt = html.unescape(TAG_RE.sub("", lines[i])).strip()
            if txt:
                buf.append(txt)
            i += 1
        text = normalize(" ".join(buf))
        if not text:
            continue
        # Убираем бегущие повторы (когда следующая реплика повторяет предыдущую)
        if cues and text == cues[-1][2]:
            cues[-1] = (cues[-1][0], max(cues[-1][1], end), text)
            continue
        if cues and text.startswith(cues[-1][2]) and len(text) > len(cues[-1][2]) and start - cues[-1][1] < 0.5:
            cues[-1] = (cues[-1][0], max(cues[-1][1], end), text)
            continue
        cues.append((start, end, text))
    return cues


def align_cues(src_cues, tgt_cues, min_overlap: float = 0.5):
    """Сопоставляет реплики двух дорожек по максимальному временному перекрытию."""
    pairs = []
    j = 0
    for s_start, s_end, s_txt in src_cues:
        s_dur = max(0.1, s_end - s_start)
        while j < len(tgt_cues) and tgt_cues[j][1] < s_start - 0.3:
            j += 1
        matched = []
        overlap_sum = 0.0
        k = j
        while k < len(tgt_cues) and tgt_cues[k][0] <= s_end + 0.3:
            t_start, t_end, t_txt = tgt_cues[k]
            ov = min(s_end, t_end) - max(s_start, t_start)
            if ov > 0:
                matched.append(t_txt)
                overlap_sum += ov
            k += 1
        if matched and overlap_sum / s_dur >= min_overlap:
            t_joined = normalize(" ".join(dict.fromkeys(matched)))
            if len(s_txt) >= 3 and len(t_joined) >= 3:
                pairs.append((s_txt, t_joined))
    return pairs


def group_vtt_by_video(folder: Path):
    """Группирует скачанные <video_id>.<lang>.vtt по video_id."""
    videos = {}
    for p in sorted(folder.glob("*.vtt")):
        # Имя вида VIDEOID.sn.vtt или VIDEOID.en-US.vtt
        parts = p.name.rsplit(".", 2)
        if len(parts) != 3:
            continue
        vid, lang, _ = parts
        base_lang = lang.split("-")[0].lower()
        if base_lang in ("sn", "ru", "en"):
            videos.setdefault(vid, {})[base_lang] = p
    return videos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("urls", nargs="*", help="ссылки на видео, плейлисты или каналы YouTube")
    parser.add_argument("--urls-file", default=str(URLS_FILE), help="файл со списком ссылок (по одной на строку)")
    parser.add_argument("--allow-auto", action="store_true",
                        help="разрешить автосубтитры YouTube (по умолчанию только ручные)")
    parser.add_argument("--max-videos", type=int, default=200, help="максимум видео за запуск")
    args = parser.parse_args()

    urls = list(args.urls)
    uf = Path(args.urls_file)
    if not urls:
        if not uf.exists():
            uf.parent.mkdir(parents=True, exist_ok=True)
            uf.write_text(
                "# Вставьте сюда ссылки на видео, плейлисты или каналы YouTube на шона (по одной на строку).\n"
                "# Лучше всего подходят ролики с РУЧНЫМИ субтитрами на шона (sn) + английском (en) или русском (ru).\n",
                encoding="utf-8",
            )
            print(f"Создан шаблон {uf}. Добавьте в него ссылки на YouTube и запустите скрипт снова.")
            return
        urls = [ln.strip() for ln in uf.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]

    if not urls:
        print(f"В {uf} пока нет ссылок. Добавьте ссылки на YouTube и запустите скрипт снова.")
        return

    yt_dlp = shutil.which("yt-dlp")
    if not yt_dlp:
        cand = Path(sys.executable).parent / "yt-dlp"
        if cand.is_file():
            yt_dlp = str(cand)
    if not yt_dlp:
        raise SystemExit(
            "Не найден yt-dlp. Установите его командой:\n"
            "  pip install yt-dlp"
        )

    SUBS_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        yt_dlp,
        "--skip-download",
        "--ignore-errors",
        "--write-subs",
        "--sub-langs", "sn.*,sn,en.*,en,ru.*,ru",
        "--sub-format", "vtt",
        "--playlist-end", str(args.max_videos),
        "-o", str(SUBS_DIR / "%(id)s.%(ext)s"),
    ]
    if args.allow_auto:
        cmd.append("--write-auto-subs")
    cmd.extend(urls)
    print("Скачиваю субтитры через yt-dlp...", flush=True)
    subprocess.run(cmd, check=False)

    videos = group_vtt_by_video(SUBS_DIR)
    sn_ru_all, en_sn_all = [], []
    for vid, langs in videos.items():
        if "sn" not in langs:
            continue
        sn_cues = parse_vtt(langs["sn"])
        if "ru" in langs:
            ru_cues = parse_vtt(langs["ru"])
            sn_ru_all.extend(align_cues(sn_cues, ru_cues))
        if "en" in langs:
            en_cues = parse_vtt(langs["en"])
            # align_cues returns (en, sn) for gold.eng-sna.tsv compatibility
            en_sn_all.extend(align_cues(en_cues, sn_cues))

    n_ru = write_tsv(CUSTOM / "youtube.sna-rus.tsv", dict.fromkeys(sn_ru_all)) if sn_ru_all else 0
    n_en = write_tsv(CUSTOM / "youtube.eng-sna.tsv", dict.fromkeys(en_sn_all)) if en_sn_all else 0
    print(f"Обработано видео с субтитрами: {len(videos)}")
    print(f"  Прямых пар шона–русский:    {n_ru} → {CUSTOM / 'youtube.sna-rus.tsv'}")
    print(f"  Пар английский–шона:        {n_en} → {CUSTOM / 'youtube.eng-sna.tsv'}")
    if n_ru == 0 and n_en == 0:
        print("  Подсказка: если у роликов нет ручных субтитров, попробуйте добавить флаг --allow-auto.")
    else:
        print("Готово! Теперь запустите python scripts/02_clean.py — новые пары автоматически попадут в обучение.")


if __name__ == "__main__":
    main()
