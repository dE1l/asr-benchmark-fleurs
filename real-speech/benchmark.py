#!/usr/bin/env python3
"""Run repeatable Russian ASR comparisons against local, explicitly supplied audio."""
import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import tempfile
import time
import unicodedata
import wave
from pathlib import Path

MODELS = ('gigaam-v3', 'gigaam-v4', 'gigaam-multilingual-v2', 'tinyasr', 'whisper-turbo')


def normalize(text):
    text = unicodedata.normalize('NFKC', text).lower().replace('ё', 'е')
    return re.sub(r'\s+', ' ', ''.join(' ' if unicodedata.category(c)[0] in 'PS' else c for c in text)).strip()


def distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j-1] + 1, prev + (x != y))
    return d[-1]



def word_diff(reference, hypothesis):
    original = normalize(reference).split()
    actual = normalize(hypothesis).split()
    scores = list(range(len(actual) + 1))
    steps = [bytearray([2] * (len(actual) + 1))]
    for i, left in enumerate(original, 1):
        previous = scores[0]
        scores[0] = i
        row = bytearray(len(actual) + 1)
        row[0] = 1
        for j, right in enumerate(actual, 1):
            old = scores[j]
            diagonal = previous + (left != right)
            deletion = old + 1
            insertion = scores[j-1] + 1
            scores[j] = min(diagonal, deletion, insertion)
            row[j] = 0 if scores[j] == diagonal else (1 if scores[j] == deletion else 2)
            previous = old
        steps.append(row)
    parts = []
    i, j = len(original), len(actual)
    while i or j:
        direction = steps[i][j]
        if direction == 0:
            if original[i-1] == actual[j-1]:
                parts.append(actual[j-1])
            else:
                parts.extend(('**' + actual[j-1] + '**', '~~' + original[i-1] + '~~'))
            i -= 1
            j -= 1
        elif direction == 1:
            parts.append('~~' + original[i-1] + '~~')
            i -= 1
        else:
            parts.append('**' + actual[j-1] + '**')
            j -= 1
    return ' '.join(reversed(parts))


def read_manifest(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, list) or not data:
        raise ValueError('manifest must be a non-empty JSON array')
    seen = set()
    for row in data:
        if not isinstance(row, dict) or not re.fullmatch(r'[A-Za-z0-9_-]+', row.get('id', '')):
            raise ValueError('each id must contain only ASCII letters, numbers, _ or -')
        if row['id'] in seen:
            raise ValueError('duplicate id: ' + row['id'])
        seen.add(row['id'])
        if not isinstance(row.get('audio'), str) or not row['audio']:
            raise ValueError('audio path is required')
        row['audio_path'] = (path.parent / row['audio']).resolve()
        if not row['audio_path'].is_file():
            raise ValueError('audio file not found: ' + str(row['audio_path']))
        if 'reference' in row:
            if not isinstance(row['reference'], str) or not row['reference']:
                raise ValueError('reference must be a text file path')
            ref = (path.parent / row['reference']).resolve()
            row['reference_text'] = ref.read_text(encoding='utf-8').strip()
            if not normalize(row['reference_text']):
                raise ValueError('reference cannot be empty')
    return data


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def run_command(args):
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'{args[0]} failed ({result.returncode}): {result.stderr[-4000:]}')
    return result.stdout


def transcribe_python(model, wavs, threads):
    import numpy as np
    if model.startswith('gigaam-v'):
        import onnx_asr
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        engine = onnx_asr.load_model(model + '-e2e-rnnt', quantization='int8', sess_options=options)
    else:
        from faster_whisper import WhisperModel
        engine = WhisperModel('turbo', device='cpu', compute_type='int8', cpu_threads=threads)
    for clip, wav in wavs:
        with wave.open(str(wav), 'rb') as f:
            audio = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float32) / 32768
        start = time.monotonic()
        if model.startswith('gigaam-v'):
            hyp = engine.recognize(audio, sample_rate=16000)
        else:
            segments, _ = engine.transcribe(audio, language='ru', beam_size=5)
            hyp = ' '.join(segment.text.strip() for segment in segments)
        yield clip, hyp, time.monotonic() - start


def transcribe_tiny(wavs, args):
    out = run_command([args.tiny_binary, 'file', args.tiny_vad, args.tiny_model, 'ru', str(args.threads), *[str(p) for _, p in wavs]])
    rows = [json.loads(line) for line in out.splitlines() if line.strip()]
    if len(rows) != len(wavs) + 1 or not rows[0].get('header'):
        raise ValueError('unexpected TinyASR output')
    for (clip, _), row in zip(wavs, rows[1:]):
        if row.get('clip') != clip:
            raise ValueError('TinyASR output does not match input: ' + clip)
        yield clip, row['hyp'], row['sec']


def transcribe_multilingual(wavs, args, folder):
    out = run_command(['java', '-cp', args.java_classpath, 'GigaamE2eBench', args.ml_model,
                       args.ml_encoder, 'seq', 'fast', str(folder), ','.join(c for c, _ in wavs)])
    rows = [json.loads(line) for line in out.splitlines() if line.startswith('{')]
    if len(rows) != len(wavs) + 1 or not rows[0].get('header'):
        raise ValueError('unexpected GigaAM Multilingual output')
    for (clip, _), row in zip(wavs, rows[1:]):
        if row.get('clip') != clip:
            raise ValueError('GigaAM Multilingual output does not match input: ' + clip)
        yield clip, row['hyp'], row['decode_sec']


def diff_excerpts(reference, hypothesis, context=3):
    tokens = word_diff(reference, hypothesis).split()
    changed = [i for i, token in enumerate(tokens) if token.startswith(('~~', '**'))]
    spans = []
    for index in changed:
        start = max(0, index - context)
        end = min(len(tokens), index + context + 1)
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
        else:
            spans.append((start, end))
    return [('… ' if start else '') + ' '.join(tokens[start:end]) + (' …' if end < len(tokens) else '')
            for start, end in spans]


def write_results(output, metadata, records):
    (output / 'results.json').write_text(json.dumps({'metadata': metadata, 'results': records}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_report(output, metadata, records):
    write_results(output, metadata, records)
    lines = ['# Сравнение распознавания речи', '',
             'WER сравнивает результат с предоставленным эталоном. Сверьте эталоны с аудио перед выводами.', '',
             '## Сводка по моделям', '',
             '| Модель | Записей с эталоном / всего | Ошибок / слов | WER |', '|---|---:|---:|---:|']
    for model in metadata['models']:
        rows = [r for r in records if r['model'] == model]
        scored = [r for r in rows if 'wer' in r]
        errors = sum(r['word_errors'] for r in scored)
        words = sum(r['reference_words'] for r in scored)
        score = f'{100 * errors / words:.1f}%' if words else '—'
        count = f'{errors} / {words}' if words else '—'
        lines.append(f'| {model} | {len(scored)} / {len(rows)} | {count} | {score} |')
    lines += ['', 'Общий WER рассчитан по всем словам доступных эталонов. Распознавания без эталона в него не входят.', '',
              'В примерах ~~зачёркнуты~~ слова из эталона, а **жирным** показаны слова модели. '
              'Сравнение без регистра и пунктуации, `ё` приведена к `е`. Многоточие обозначает пропущенный в отчёте контекст.', '']
    clips = list(dict.fromkeys(row['id'] for row in records))
    for clip in clips:
        rows = [row for row in records if row['id'] == clip]
        lines += [f'## Запись {clip}', '']
        if len(clips) > 1:
            lines += ['| Модель | Ошибок / слов | WER |', '|---|---:|---:|']
            for row in rows:
                count = f"{row['word_errors']} / {row['reference_words']}" if 'wer' in row else '—'
                score = f"{100 * row['wer']:.1f}%" if 'wer' in row else '—'
                lines.append(f"| {row['model']} | {count} | {score} |")
            lines.append('')
        lines += ['### Отличия от эталона', '']
        if not any('reference' in row for row in rows):
            lines += ['Эталон не задан. Полные расшифровки доступны ниже.', '']
        else:
            for row in rows:
                lines += [f"**{row['model']}**", '']
                if 'reference' not in row:
                    lines += ['Эталон не задан.', '']
                    continue
                excerpts = diff_excerpts(row['reference'], row['text'])
                lines += [f'- {excerpt}' for excerpt in excerpts] if excerpts else ['Совпадает после нормализации.']
                lines.append('')
        lines += ['### Отличия между моделями', '',
                  'Число замен, пропусков и вставок между нормализованными текстами. Это не WER и не оценка правильности.', '',
                  '| Модель | ' + ' | '.join(row['model'] for row in rows) + ' |', '|---|' + '---:|' * len(rows)]
        words = [normalize(row['text']).split() for row in rows]
        differences = [[0] * len(rows) for _ in rows]
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                differences[i][j] = differences[j][i] = distance(words[i], words[j])
        for row, values in zip(rows, differences):
            lines.append('| ' + row['model'] + ' | ' + ' | '.join(map(str, values)) + ' |')
        lines.append('')
        references = list(dict.fromkeys(row['reference'] for row in rows if 'reference' in row))
        if len(references) > 1:
            raise ValueError('different references for recording ' + clip)
        if references:
            lines += ['<details>', '<summary>Эталон</summary>', '', references[0], '', '</details>', '']
        for row in rows:
            lines += ['<details>', f"<summary>Полный текст — {row['model']}</summary>", '', row['text'], '', '</details>', '']
    (output / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('--output', type=Path, required=True, help='new output directory (may contain private transcripts)')
    p.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--tiny-binary')
    p.add_argument('--tiny-vad')
    p.add_argument('--tiny-model')
    p.add_argument('--ml-model')
    p.add_argument('--ml-encoder', default='multilingual_v2_rnnt_160ms_stream_step.onnx')
    p.add_argument('--java-classpath')
    args = p.parse_args()
    if args.threads < 1:
        p.error('--threads must be positive')
    if len(args.models) != len(set(args.models)):
        p.error('duplicate model selection')
    if 'tinyasr' in args.models and not all((args.tiny_binary, args.tiny_vad, args.tiny_model)):
        p.error('TinyASR requires --tiny-binary, --tiny-vad and --tiny-model')
    if 'gigaam-multilingual-v2' in args.models and (not args.ml_model or not args.java_classpath):
        p.error('GigaAM Multilingual v2 requires --ml-model and --java-classpath')
    if 'gigaam-multilingual-v2' in args.models and args.threads != 4:
        p.error('GigaAM Multilingual v2 uses four threads')
    clips = read_manifest(args.manifest.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    metadata = {'platform': platform.platform(), 'python': platform.python_version(), 'threads': args.threads,
                'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'models': list(args.models), 'reference_warning': 'References are supplied by the user and may be unverified.',
                'model_settings': {'gigaam-v3': 'onnx-asr e2e RNNT INT8', 'gigaam-v4': 'onnx-asr e2e RNNT INT8',
                                   'gigaam-multilingual-v2': 'streaming e2e INT8/selected encoder, ru, 4 threads',
                                   'tinyasr': 'file, ru, default beam=4', 'whisper-turbo': 'faster-whisper INT8, ru, beam=5'},
                'packages': {name: importlib.metadata.version(name) for name in ('onnx-asr', 'faster-whisper')
                             if importlib.util.find_spec(name.replace('-', '_')) is not None}}
    for label, filename in [('tiny_model_sha256', args.tiny_model), ('tiny_vad_sha256', args.tiny_vad),
                            ('tiny_binary_sha256', args.tiny_binary),
                            ('ml_encoder_sha256', str(Path(args.ml_model) / args.ml_encoder) if args.ml_model else None),
                            ('ml_config_sha256', str(Path(args.ml_model) / 'android.json') if args.ml_model else None),
                            ('ml_external_data_sha256', str(Path(args.ml_model) / 'encoder-int8.data') if args.ml_model else None)]:
        if filename and Path(filename).is_file():
            metadata[label] = sha256(filename)
    try:
        with tempfile.TemporaryDirectory(prefix='asr-benchmark-') as tmp:
            folder = Path(tmp)
            wavs = []
            for clip in clips:
                wav = folder / (clip['id'] + '.wav')
                run_command(['ffmpeg', '-v', 'error', '-nostdin', '-i', str(clip['audio_path']), '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(wav)])
                with wave.open(str(wav), 'rb') as f:
                    clip['duration'] = f.getnframes() / f.getframerate()
                clip['sha256'] = sha256(clip['audio_path'])
                wavs.append((clip['id'], wav))
            for model in args.models:
                print('Running', model, flush=True)
                if model == 'tinyasr':
                    results = transcribe_tiny(wavs, args)
                elif model == 'gigaam-multilingual-v2':
                    results = transcribe_multilingual(wavs, args, folder)
                else:
                    results = transcribe_python(model, wavs, args.threads)
                for clip_id, hyp, seconds in results:
                    clip = next(c for c in clips if c['id'] == clip_id)
                    row = {'id': clip_id, 'model': model, 'text': hyp, 'audio_sec': clip['duration'],
                           'decode_sec': seconds, 'audio_sha256': clip['sha256']}
                    if 'reference_text' in clip:
                        row['reference'] = clip['reference_text']
                        ref = normalize(clip['reference_text']).split()
                        row['reference_words'] = len(ref)
                        row['word_errors'] = distance(ref, normalize(hyp).split())
                        row['wer'] = row['word_errors'] / len(ref)
                    records.append(row)
                    cache = Path(os.environ.get('HF_HUB_CACHE', Path(os.environ.get('HF_HOME', Path.home() / '.cache/huggingface')) / 'hub'))
                    metadata['model_revisions'] = {}
                    for repo in ('istupakov--gigaam-v3-onnx', 'istupakov--gigaam-v4-onnx', 'mobiuslabsgmbh--faster-whisper-large-v3-turbo'):
                        ref = cache / ('models--' + repo) / 'refs/main'
                        if ref.is_file():
                            metadata['model_revisions'][repo.replace('--', '/')] = ref.read_text().strip()
                    write_results(args.output, metadata, records)
                write_report(args.output, metadata, records)
    except Exception as exc:
        if records:
            write_report(args.output, metadata, records)
        (args.output / 'error.txt').write_text(str(exc) + '\n', encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
