import json
import tempfile
import unittest
from pathlib import Path

from benchmark import distance, normalize, read_manifest, word_diff, write_report


class BenchmarkTest(unittest.TestCase):
    def test_normalization_and_distance(self):
        a = normalize('Ёж, здесь!').split()
        self.assertEqual(a, ['еж', 'здесь'])
        self.assertEqual(distance(a, normalize('Еж тут').split()), 1)
        self.assertEqual(distance(a, []), 2)
        self.assertEqual(word_diff('Ёж ушёл домой', 'Еж пришёл'), 'еж ~~ушел~~ ~~домой~~ **пришел**')
        self.assertEqual(word_diff('', 'новое'), '**новое**')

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
            self.assertIn('Разница между моделями', report)
            self.assertEqual(json.loads((path / 'results.json').read_text())['results'], records)
            manifest.write_text(json.dumps([{'id': 'same', 'audio': 'audio.wav'}] * 2), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'duplicate id'):
                read_manifest(manifest)


if __name__ == '__main__':
    unittest.main()
