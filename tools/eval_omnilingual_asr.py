"""Compare Omnilingual ASR (sherpa-onnx CTC) with the built-in MMS recognizer on Shona.

Uses the same FLEURS sn_zw recordings, text normalization and error counting as
docs/quality/shona-asr.json, whose per-recording MMS results (production decoder with the
Shona prior) are the baseline. Requires Python 3.10+, numpy, scipy and sherpa-onnx==1.12.29.

    python tools/eval_omnilingual_asr.py /data/sn_zw MODEL_DIR [MODEL_DIR ...]

The data directory must contain {dev,test}.tsv and audio/{dev,test}/*.wav (FLEURS sn_zw, from
https://storage.googleapis.com/xtreme_translations/FLEURS102/sn_zw.tar.gz or Hugging Face).
Each MODEL_DIR is an unpacked sherpa-onnx-omnilingual-asr-1600-languages-*-ctc-* release.
"""
import argparse
import csv
import json
import time
import unicodedata
from pathlib import Path

import numpy as np
import sherpa_onnx
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
REPORT = json.loads((ROOT / 'docs/quality/shona-asr.json').read_text())


def normalize(text):
    lower = unicodedata.normalize('NFC', text.lower())
    return ' '.join(''.join(' ' if unicodedata.category(c).startswith('P') else c for c in lower).split())


def distance(reference, result):
    row = list(range(len(result) + 1))
    for index, token in enumerate(reference):
        previous = row
        row = [index + 1]
        for j, actual in enumerate(result):
            row.append(min(previous[j] + (token != actual), previous[j + 1] + 1, row[-1] + 1))
    return row[-1]


def recognizer(model_dir, threads):
    model = next(model_dir.glob('model*.onnx'))
    return sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
        model=str(model), tokens=str(model_dir / 'tokens.txt'), num_threads=threads, decoding_method='greedy_search')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('models', type=Path, nargs='+')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--splits', nargs='+', default=['dev', 'test'])
    args = parser.parse_args()
    report = {}
    for model_dir in args.models:
        asr = recognizer(model_dir, args.threads)
        result = {}
        for split in args.splits:
            with (args.data / f'{split}.tsv').open(encoding='utf-8') as file:
                refs = {r[1]: normalize(r[3]) for r in csv.reader(file, delimiter='\t') if len(r) > 3}
            totals = dict(words=0, chars=0, mms_word_errors=0, mms_char_errors=0, word_errors=0, char_errors=0,
                          seconds=0.0, compute=0.0)
            samples = []
            for row in REPORT['splits'][split]['recordings']:
                rate, audio = wavfile.read(args.data / 'audio' / split / row['file'])
                pcm = np.rint(np.clip(audio, -1, 32767 / 32768) * 32768).astype(np.int16)
                stream = asr.create_stream()
                stream.accept_waveform(rate, pcm.astype(np.float32) / 32768)
                started = time.perf_counter()
                asr.decode_stream(stream)
                totals['compute'] += time.perf_counter() - started
                totals['seconds'] += pcm.size / rate
                reference, text = refs[row['file']], normalize(stream.result.text)
                totals['words'] += len(reference.split())
                totals['chars'] += len(reference)
                totals['word_errors'] += distance(reference.split(), text.split())
                totals['char_errors'] += distance(reference, text)
                totals['mms_word_errors'] += row['candidate_word_errors']
                totals['mms_char_errors'] += row['candidate_character_errors']
                if len(samples) < 6:
                    samples.append({'reference': reference, 'omnilingual': text})
            totals['wer'] = round(totals['word_errors'] / totals['words'], 4)
            totals['cer'] = round(totals['char_errors'] / totals['chars'], 4)
            totals['mms_wer'] = round(totals['mms_word_errors'] / totals['words'], 4)
            totals['mms_cer'] = round(totals['mms_char_errors'] / totals['chars'], 4)
            totals['real_time_factor'] = round(totals['compute'] / totals['seconds'], 4)
            totals['samples'] = samples
            result[split] = totals
            print(model_dir.name, split, {k: v for k, v in totals.items() if k != 'samples'}, flush=True)
        report[model_dir.name] = result
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n')


if __name__ == '__main__':
    main()
