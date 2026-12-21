import json
import tempfile
import unittest
from pathlib import Path

from benchmark import diff_excerpts, distance, normalize, read_manifest, word_diff, write_report


class BenchmarkTest(unittest.TestCase):
    def test_normalization_and_distance(self):
        a = normalize('Ёж, здесь!').split()
        self.assertEqual(a, ['еж', 'здесь'])
        self.assertEqual(distance(a, normalize('Еж тут').split()), 1)
        self.assertEqual(distance(a, []), 2)
        self.assertEqual(word_diff('Ёж ушёл домой', 'Еж пришёл'), 'еж ~~ушел~~ ~~домой~~ **пришел**')
        self.assertEqual(word_diff('', 'новое'), '**новое**')
        self.assertEqual(diff_excerpts('раз два три четыре пять шесть семь восемь', 'раз два три замена пять шесть семь восемь', 1), ['… три ~~четыре~~ **замена** пять …'])
        self.assertEqual(diff_excerpts('без ошибок', 'Без ошибок.'), [])

    def test_manifest_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / 'audio.wav').write_bytes(b'data')
            (path / 'ref.txt').write_text('Первый текст', encoding='utf-8')
            manifest = path / 'manifest.json'
            manifest.write_text(json.dumps([{'id': 'one', 'audio': 'audio.wav', 'reference': 'ref.txt'}]), encoding='utf-8')
            row = read_manifest(manifest)[0]
            self.assertEqual(row['reference_text'], 'Первый текст')
            self.assertEqual(row['audio_path'], (path / 'audio.wav').resolve())
            records = [{'id': 'one', 'model': 'm', 'text': 'Первый', 'word_errors': 1, 'reference_words': 2, 'wer': .5, 'reference': 'Первый текст'}]
            write_report(path, {'models': ['m']}, records)
            report = (path / 'report.md').read_text(encoding='utf-8')
            self.assertIn('50.0%', report)
            self.assertIn('~~текст~~', report)
            self.assertIn('Отличия между моделями', report)
            self.assertEqual(report.count('Первый текст'), 1)
            self.assertIn('<summary>Полный текст — m</summary>', report)
            self.assertIn('1 / 1', report)
            self.assertEqual(report.count('<summary>Эталон</summary>'), 1)
            self.assertEqual(json.loads((path / 'results.json').read_text())['results'], records)
            manifest.write_text(json.dumps([{'id': 'same', 'audio': 'audio.wav'}] * 2), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'duplicate id'):
                read_manifest(manifest)


    def test_report_multiple_clips_without_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            rows = [
                {'id': 'a', 'model': 'one', 'text': 'кошка спит', 'reference': 'кот спит',
                 'word_errors': 1, 'reference_words': 2, 'wer': .5},
                {'id': 'b', 'model': 'one', 'text': 'нет эталона'},
                {'id': 'a', 'model': 'two', 'text': 'кот спит', 'reference': 'кот спит',
                 'word_errors': 0, 'reference_words': 2, 'wer': 0},
                {'id': 'b', 'model': 'two', 'text': 'нет эталона'},
            ]
            write_report(path, {'models': ['one', 'two']}, rows)
            report = (path / 'report.md').read_text(encoding='utf-8')
            self.assertIn('| one | 1 / 2 | 1 / 2 | 50.0% |', report)
            self.assertIn('~~кот~~ **кошка**', report)
            self.assertIn('| one | 0 | 1 |', report)
            self.assertIn('Эталон не задан.', report)
            self.assertEqual(report.count('<summary>Эталон</summary>'), 1)


if __name__ == '__main__':
    unittest.main()
