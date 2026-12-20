# Сводные таблицы для статьи на Хабре (автосборка)

Сгенерировано детерминированным скриптом `build_habr_assets.py` из сырых JSON/JSONL-артефактов проекта и прогонов на `hetz1` от 2026-12-19.

## Таблица 1. Единое сравнение на русском `ru20` (FLEURS, 20 клипов, 389 слов)

Нормализация для WER и CER — NFKC, нижний регистр, `ё→е`, знаки/символы отброшены. F1 пунктуации считается по совпавшим границам слов (сырые Unicode-знаки, апостроф и дефис внутри слова сохраняются).

| Модель | Размер | WER (ош./слов) | CER | F1 пунктуации (границы) | Клипов со знаками | Переводов на EN | Где считали качество |
|---|---:|---:|---:|---:|---:|---:|---|
| GigaAM-v4 e2e (INT8) | 253 МБ | 3,6% (14/389) | 1,4% | 89,3% (378/400) | 20/20 | 0/20 | hetz1 CPU, onnx-asr (gigaam-v4-e2e-rnnt) |
| GigaAM-v3 e2e (INT8) | 226 МБ | 4,1% (16/389) | 1,1% | 91,6% (378/400) | 20/20 | 0/20 | hetz1 CPU, sherpa-onnx |
| GigaAM-Multilingual-v2 (INT8, 160 мс) | 847 МБ | 4,1% (16/389) | 1,6% | 89,3% (377/400) | 20/20 | 0/20 | HONOR, ORT 1.28.0 |
| GigaAM-Multilingual-v2 (INT4, 160 мс) | 578 МБ | 4,1% (16/389) | 1,6% | 84,6% (376/400) | 20/20 | 0/20 | hetz1 CPU, ORT |
| Whisper large-v3-turbo (int8) | 1,62 ГБ* | 5,9% (23/389) | 1,3% | 88,7% (368/400) | 19/20 | 0/20 | hetz1 CPU, faster-whisper |
| Gemma 4 E4B (с языком) | 3,66 ГБ | 6,4% (25/389) | 2,4% | 92,2% (361/400) | 20/20 | 0/20 | hetz1 CPU, LiteRT-LM |
| TinyASR (live, en-ru-uk) | 35 МБ* | 6,7% (26/389) | 1,6% | 85,4% (360/400) | 20/20 | 0/20 | hetz1 CPU, Rust AVX2 (GPL-3.0) |
| TinyASR (file, en-ru-uk) | 35 МБ* | 7,7% (30/389) | 1,8% | 86,3% (353/400) | 20/20 | 0/20 | hetz1 CPU, Rust AVX2 (GPL-3.0) |
| Whisper small (int8) | 484 МБ* | 9,0% (35/389) | 2,4% | 88,9% (340/400) | 20/20 | 0/20 | hetz1 CPU, faster-whisper |
| GigaAM-Multilingual (CTC) | 225 МБ | 9,3% (36/389) | 4,3% | 0,0% (348/400) | 0/20 | 0/20 | hetz1 CPU, без знаков |
| Gemma 4 E4B (без языка) | 3,66 ГБ | 9,3% (36/389) | 6,3% | 92,0% (351/400) | 20/20 | 1/20 | hetz1 CPU, LiteRT-LM |
| Gemma 4 E2B (без языка) | 2,59 ГБ | 10,0% (39/389) | 3,8% | 86,4% (337/400) | 20/20 | 0/20 | hetz1 CPU, LiteRT-LM |
| Gemma 4 E2B (с языком) | 2,59 ГБ | 10,3% (40/389) | 3,5% | 88,4% (335/400) | 20/20 | 0/20 | hetz1 CPU, LiteRT-LM |
| Системный Google ASR | ~62 МБ | 11,1% (43/389) | 2,9% | 0,0% (336/400) | 0/20 | 0/20 | HONOR, live, без знаков |
| zipformer-ru (вживую) | 29 МБ | 12,3% (48/389) | 4,9% | 0,0% (335/400) | 0/20 | 0/20 | hetz1 CPU, без знаков |
| T-one (вживую, 8 кГц) | 144 МБ | 13,4% (52/389) | 5,4% | 0,0% (322/400) | 0/20 | 0/20 | hetz1 CPU, sherpa-onnx, без знаков |
| Nemotron 3.5 INT4 (560 мс) | 794 МБ | 15,9% (62/389) | 5,9% | 74,4% (312/400) | 18/20 | 0/20 | HONOR, ORT 1.28.0 |
| Nemotron 3.5 INT4 (1120 мс) | 794 МБ | 16,5% (64/389) | 6,2% | 72,2% (308/400) | 19/20 | 0/20 | HONOR, ORT 1.28.0 |
| Whisper base (int8) | 145 МБ* | 22,4% (87/389) | 5,9% | 87,1% (270/400) | 20/20 | 0/20 | hetz1 CPU, faster-whisper |

## Таблица 2. `GigaAM-Multilingual-v2`: INT8 (HONOR / Linux) vs INT4 (HONOR / Linux), 11 языков (55 клипов)

| Язык | Клипы | HONOR INT8 (847 МБ) | HONOR INT4 (578 МБ) | Δ (HONOR) | Linux INT8 / INT4 | F1 пункт. HONOR INT4 (Linux INT8/INT4) | Совпало досл. / норм. (INT4 vs INT8 Linux) |
|---|---:|---:|---:|---:|---:|---:|---:|
| русский (`ru`) | 5 | 1,1% | 1,1% | +0,0 п.п. | 1,1% / 1,1% | 81,5% (85,7% / 76,9%) | 2/5 / 5/5 |
| итальянский (`it`) | 5 | 0,8% | 2,4% | +1,6 п.п. | 0,8% / 2,4% | 70,6% (72,7% / 70,6%) | 3/5 / 3/5 |
| испанский (`es`) | 5 | 3,8% | 4,6% | +0,8 п.п. | 3,8% / 4,6% | 87,0% (88,9% / 87,0%) | 3/5 / 4/5 |
| немецкий (`de`) | 5 | 5,3% | 2,6% | -2,6 п.п. | 3,5% / 2,6% | 81,5% (81,5% / 81,5%) | 3/5 / 4/5 |
| казахский (`kk`) | 5 | 6,4% | 6,4% | +0,0 п.п. | 7,4% / 6,4% | 50,0% (50,0% / 50,0%) | 4/5 / 4/5 |
| киргизский (`ky`) | 5 | 7,7% | 8,8% | +1,1 п.п. | 6,6% / 8,8% | 77,8% (73,7% / 77,8%) | 4/5 / 4/5 |
| узбекский (`uz`) | 5 | 8,7% | 8,7% | +0,0 п.п. | 7,7% / 8,7% | 92,3% (92,9% / 92,3%) | 0/5 / 4/5 |
| английский (`en`) | 5 | 9,6% | 9,6% | +0,0 п.п. | 8,7% / 9,6% | 77,8% (77,8% / 77,8%) | 4/5 / 4/5 |
| французский (`fr`) | 5 | 9,9% | 11,2% | +1,2 п.п. | 10,6% / 11,2% | 52,6% (52,6% / 52,6%) | 4/5 / 4/5 |
| польский (`pl`) | 5 | 12,2% | 13,5% | +1,4 п.п. | 12,2% / 12,2% | 36,4% (66,7% / 33,3%) | 1/5 / 2/5 |
| португальский (`pt`) | 5 | 16,8% | 12,8% | -4,0 п.п. | 15,2% / 13,6% | 90,0% (85,7% / 84,2%) | 1/5 / 2/5 |
| **ИТОГО (55 клипов, 1210 слов)** | **55** | **7,5%** | **7,4%** | **-0,1 п.п.** | **7,1% / 7,4%** | **75,7% (77,5% / 74,2%)** | **29/55 / 40/55** |

## Таблица 3. 9 общих языков FLEURS (по 5 клипов на язык, WER)

| Язык | GigaAM-Multilingual-v2 INT8 (847 МБ, HONOR) | GigaAM-Multilingual-v2 INT8 (847 МБ, Linux) | GigaAM-Multilingual-v2 INT4 (578 МБ, Linux) | TinyASR (34–40 МБ/пак, Linux) | Gemma 4 E4B (3,66 ГБ, без языка) | Gemma 4 E2B (2,59 ГБ, без языка) | Система Google ASR (~62 МБ/яз.) | Своя zipformer (29–156 МБ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| русский (`ru`) | 1,1% | 1,1% | 1,1% | 3,4% | 19,3% | 3,4% | 4,5% | 2,3% |
| итальянский (`it`) | 0,8% | 0,8% | 2,4% | 3,2% | 1,6% | 3,2% | 2,4% | — |
| испанский (`es`) | 3,8% | 3,8% | 4,6% | 3,1% | 5,3% | 6,9% | 3,8% | 4,6% |
| немецкий (`de`) | 5,3% | 3,5% | 2,6% | 3,5% | 4,4% | 7,0% | 8,8% | 2,6% |
| казахский (`kk`) | 6,4% | 7,4% | 6,4% | 8,5% | 33,0% | 74,5% | — | — |
| английский (`en`) | 9,6% | 8,7% | 9,6% | 7,7% | 10,6% | 14,4% | 9,6% | 26,0% |
| французский (`fr`) | 9,9% | 10,6% | 11,2% | 8,1% | 14,9% | 14,9% | 19,9% | 11,2% |
| польский (`pl`) | 12,2% | 12,2% | 12,2% | 9,5% | 27,0% | 37,8% | 8,1% | — |
| португальский (`pt`) | 16,8% | 15,2% | 13,6% | 10,4% | 6,4% | 16,8% | 19,2% | — |

*Справочно: `GigaAM-v4 e2e (INT8)` (253 МБ, `gigaam-v4-e2e-rnnt`, `onnx-asr`, `hetz1`) поддерживает только `ru` и `en` — на тех же 5 английских клипах (`en_us_0..4`) показала WER **4,8%** (5/104), CER 1,5%, F1 пунктуации 62,5% (99/108). На HONOR Pad 10 (`ORT 1.28.0 CPU`) те же 5 клипов дали тот же WER **4,8% (5/104)**, F1 **62,5%**, CER **1,9%**, RTF **0,049**, макс. набл. PSS **437 МиБ**.*
*Также по `TinyASR` (34–40 МБ/пак с VAD, `hetz1`, `file`, GPL-3.0): `ky` — **12,1%** (11/91), `uz-Latn` — **49,0%** (51/104) на сырых эталонах FLEURS из-за орфографии `ş/ç/ö` (после замены на `sh/ch/o'` — **12,5%**, 13/104); `ru20` без фиксации языка (`en/ru/uk`) — **36,8%** (143/389), в 10/20 клипов появились украинские буквы.*

## Таблица 4а. HONOR Pad 10 (`HEY3-W00`), все замеры на `ru20` (SM7550, Android 16, 4 потока CPU; Gemma 4 — GPU+AudioCPU)

| Движок | Размер | Рантайм | WER `ru20` | F1 пункт. | RTF | Старт (хол./тёпл.) | 1-й ответ paced | Макс. набл. PSS |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **GigaAM-v4 e2e (INT8)** | 253 МБ | ORT 1.28 CPU | 3,9% (15/389) | 90,2% | 0,050 | 1,54 с | — | 496 МиБ |
| **GigaAM-v3 e2e (INT8)** | 226 МБ | sherpa 2.0 CPU | 4,1% (16/389) | 91,6% | 0,048 | 1,58 с | — | 404 МиБ |
| **GigaAM-Multilingual-v2 INT4 (160 мс)** | 578 МБ | ORT 1.28 CPU | 4,1% (16/389) | 85,7% | 0,808 | 10,78 с | 1,86 с | 891 МиБ |
| **GigaAM-Multilingual-v2 INT8 (160 мс)** | 847 МБ | ORT 1.28 CPU | 4,1% (16/389) | 89,3% | 0,918 | 10,55 с | 1,74 с | 1074 МиБ |
| **Whisper large-v3-turbo (greedy)** | 1,04 ГБ | sherpa 2.0 CPU | 4,9% (19/389) | 86,9% | 0,836 | 3,29 с | — | 2181 МиБ |
| **Gemma 4 E4B (с языком)** | 3,66 ГБ | LiteRT 0.18 GPU* | 5,4% (21/389) | 92,3% | 0,822 | 23,19 / 12,89 с | — | 744 МиБ |
| **TinyASR live (low_cpu, GPL-3.0)** | 35 МБ* | Rust ARM64 NEON | 6,7% (26/389) | 85,4% | 0,216 | 0,23 с | 1,70 с | 53 МиБ |
| **TinyASR live (default, GPL-3.0)** | 35 МБ* | Rust ARM64 NEON | 6,7% (26/389) | 85,4% | 0,416 | 0,23 с | 1,74 с | 53 МиБ |
| **TinyASR file, beam=1 (GPL-3.0)** | 35 МБ* | Rust ARM64 NEON | 6,9% (27/389) | 86,3% | 0,023 | 0,23 с | — | 52 МиБ |
| **TinyASR file, beam=4 (GPL-3.0)** | 35 МБ* | Rust ARM64 NEON | 7,5% (29/389) | 87,1% | 0,034 | 0,25 с | — | 52 МиБ |
| **GigaAM-Multilingual (CTC)** | 225 МБ | sherpa 2.0 CPU | 9,3% (36/389) | 0,0% | 0,053 | 1,89 с | — | 459 МиБ |
| **Whisper small (greedy)** | 375 МБ | sherpa 2.0 CPU | 10,3% (40/389) | 82,8% | 0,786 | 2,48 с | — | 1276 МиБ |
| **zipformer-ru (вживую)** | 29 МБ | sherpa 2.0 CPU | 12,3% (48/389) | 0,0% | 0,063 | 3,01 с | 1,60 с | 179 МиБ |
| **Gemma 4 E2B (с языком)** | 2,59 ГБ | LiteRT 0.18 GPU* | 13,1% (51/389) | 92,9% | 0,371 | 15,28 / 5,98 с | — | 854 МиБ |
| **T-one (вживую, 8 кГц)** | 144 МБ | sherpa 2.0 CPU | 14,9% (58/389) | 0,0% | 0,173 | 2,52 с | 1,99 с | 365 МиБ |
| **Nemotron 3.5 INT4 (560 мс)** | 794 МБ | ORT 1.28 CPU | 15,9% (62/389) | 74,4% | 0,364 | 1,39 с | 1,93 с | 943 МиБ |
| **Nemotron 3.5 INT4 (1120 мс)** | 794 МБ | ORT 1.28 CPU | 16,5% (64/389) | 72,2% | 0,250 | 1,36 с | 2,57 с | 946 МиБ |
| **Whisper base (greedy)** | 161 МБ | sherpa 2.0 CPU | 23,1% (90/389) | 61,0% | 0,229 | 1,06 с | — | 762 МиБ |

*Примечания: все прогоны — в свежем процессе, 1 прогревочный клип исключён. `Gemma 4` (`LiteRT-LM 0.18.1`): текстовый декодер на `Adreno 720 GPU` (OpenCL), аудиоэнкодер на 4 потоках CPU; генерация текста — с жадным `SamplerConfig(topK=1, temp=0)` (старт указан по отдельным наблюдениям холодной и повторной загрузки: у `E4B` 23,19 с из `ru20` / 12,89 с из `ur5`, у `E2B` 15,28 с из smoke-теста / 5,98 с из `ru20`; на `ur5` с явным языком в промпте `E2B` — 27,5% WER и 5/5 арабское письмо, `E4B` — 21,9% WER и 5/5 арабское письмо). PSS снимался после клипов: кратковременные пики внутри декодирования и полная память GPU-драйвера/ускорителя могут не отражаться в PSS процесса. `Whisper` на HONOR: `sherpa-onnx 2.0.0` `int8` ONNX с `greedy_search` (на сервере `hetz1` — `faster-whisper` с `beam=5`). `TinyASR`: `en-ru-uk` ~35,3 МБ сжатый / ~40,5 МБ расп. с Silero VAD (GPL-3.0; `tinylid` 3,9 МБ — 19/20, старт 47,8 мс, медиана 72,1 мс, PSS 12,8 МиБ); в колонке «1-й ответ paced» для TinyASR указано появление первого видимого текста (`Event::Partial`), тогда как фиксация целого предложения (`Event::Commit`) идёт на паузе (медиана 5,56 с в `default` и 5,69 с в `low_cpu`). `T-one` (`t-tech/T-one`, Apache 2.0): телефонная модель 8 кГц (`sherpa-onnx 2.0.0` со встроенным ресемплингом 16→8 кГц), жадный CTC без серверного 5,2-ГБ `kenlm.bin`, словарь только из 33 русских букв, пробела и `<blk>` (без пунктуации и латиницы); прогон чанками 100 мс (в таблице) и 300 мс дал одинаковый текст (20/20), WER 14,9%, RTF 0,172 и 1-й ответ 2,18 с. Медиана 1-го ответа paced измерена на 3 WAV (`ru_ru_9`, `ru_ru_1`, `ru_ru_13`). Системный Google ASR (~62 МБ/язык): 11,1% WER на `ru20`, ~1,03× — подача в реальном темпе, не вычислительный RTF.*

## Таблица 4б. HONOR Pad 10 (`HEY3-W00`), прогон в приложении на одном синтетическом WAV Milena (42,814 с)

По одному полному прогону на вариант, Wi-Fi включён, файловый кэш ОС не очищался, CPU 4 потока (`metrics-int8-1.json`, `metrics-int4-1.json`).

| Режим | RTF (без пауз) | Готовность модели | 1-й кадр (прогр.) | P95 слова (103 общих) | Итог Stop (хол. / прогр.) | Пик PSS (прогр.) |
|---|---:|---:|---:|---:|---:|---:|
| **GigaAM-Multilingual-v2 INT8 (160 мс, 847 МБ)** | 0,973 | 11,02 с | 1,10 с | 1000 мс | 9,92 с / 462 мс | 1189 МиБ |
| **GigaAM-Multilingual-v2 INT4 (160 мс, 578 МБ)** | **0,806** | 9,83 с | 1,14 с | **955 мс** | **2,30 с** / 428 мс | **965 МиБ** |
| GigaAM-Multilingual-v2 INT8 (847 МБ) + **NNAPI** (смешанный) | 1,331 (56,96 с vs 40,89 с CPU) | — | — | — | — | — |

*Примечание: WER `GigaAM-Multilingual-v2 INT4` на `ru20` (4,1%) и на 55 клипах (7,4%) подтверждён и на HONOR Pad 10 (ARM64, ORT 1.28.0) — см. Таблицы 2 и 4а.*

## Раздел 5. Диффы `GigaAM-Multilingual-v2 INT4` vs `INT8` и примеры ошибок

### 5.1. Все расхождения `INT4 (Linux)` vs `INT8 (Linux)` на 55 клипах (11 языков)

Всего расхождений дословно: **26 из 55** (из них только пунктуация/регистр: **11**, словарные/числовые: **15**).

- **`de_de_2`** [пунктуация/регистр]
  - REF: Wenn Sie den Film „Das Vermächtnis der Tempelritter“ gesehen haben, denken Sie vielleicht, dass auf die Rückseite der Unabhängigkeitserklärung eine Schatzkarte gezeichnet wurde.
  - INT8: Wen Sie den Film Das Vermächtnis der Tempelritter gesehen haben, denken Sie vielleicht, dass auf der Rückseite der Unabhängigkeitserklärung eine Schatzkarte gezeichnet wurde.
  - INT4: Wen sie den Film Das Vermächtnis der Tempelritter gesehen haben, denken Sie vielleicht, dass auf der Rückseite der Unabhängigkeitserklärung eine Schatzkarte gezeichnet wurde.
- **`de_de_3`** [СЛОВА/ЧИСЛА]
  - REF: Es leben noch viele Männer und Frauen, die ihre Zeit hier überlebt haben, und viele weitere mit Angehörigen, die dort ermordet wurden oder sich zu Tode arbeiteten, Juden und Nichtjuden gleichermaßen.
  - INT8: Es leben noch viele Männer und Frauen, die ihre Zeit dir überlebt haben und viele weitere mit Angehörigen, die dort ermordet wurden oder sich zu Tode arbeiteten, Juden und Nichtjuden gleichermaßen.
  - INT4: Es leben noch viele Männer und Frauen, die ihre Zeit hier überlebt haben und viele weitere mit Angehörigen, die dort ermordet wurden oder sich zu Tode arbeiteten, Juden und Nichtjuden gleichermaßen.
- **`en_us_2`** [СЛОВА/ЧИСЛА]
  - REF: To the north and within easy reach is the romantic and fascinating town of Sintra and which was made famous to foreigners after a glowing account of its splendours recorded by Lord Byron.
  - INT8: To the north and within easy reach is the romantic and fascinating town of Cintra and which was made famous to foreigners after a glowing account of its splendorous recorded by Lord Byron.
  - INT4: To the north and within easy reach is the romantic and fascinating town of Cintra in which was made famous to foreigners after a glowing account of its splendorist recorded by Lord Byron.
- **`es_419_1`** [СЛОВА/ЧИСЛА]
  - REF: El uso adecuado de los blogs «puede empoderar a los alumnos para que sean más analíticos y críticos, a través de la respuesta activa a los contenidos de internet, pueden definir sus posturas en el contexto de los escritos de otros, además de establecer sus perspectivas sobre temas específicos» (Oravec, 2002).
  - INT8: El uso adecuado de los blocks puede empoderar a los alumnos para que sean más analíticos y críticos a través de la respuesta activa a los contenidos de internet, pueden definir sus posturas en el contexto de los escritos de otros, además de establecer sus perspectivas sobre temas específicos. Orabek 2002.
  - INT4: El uso adecuado de los blocks puede empoderar a los alumnos para que sean más analíticos y críticos a través de la respuesta activa a los contenidos de internet, pueden definir sus posturas en el contexto de los escritos de otros, además de establecer sus perspectivas sobre temas específicos. Ora Bec-2002.
- **`es_419_2`** [пунктуация/регистр]
  - REF: Fue tanta la cantidad de gente que se concentró, que no todos pudieron acceder al funeral en la Plaza de San Pedro.
  - INT8: Fue tanta la cantidad de gente que se concentró, que no todos pudieron acceder al funeral en la plaza de San Pedro.
  - INT4: Fue tanta la cantidad de gente que se concentró que no todos pudieron acceder al funeral en la plaza de San Pedro.
- **`fr_fr_3`** [СЛОВА/ЧИСЛА]
  - REF: Le rugissement du tigre ne ressemble pas au rugissement ample du lion, mais plutôt à une phrase dont les mots seraient des cris et des grondements.
  - INT8: Rugissement du tigre ne ressemble pas au gissement en plus du lian, mais plutôt à une phrase dont les mots serait des cris et des grondements.
  - INT4: Rugissement du Tig ne ressemble pas au rugissement en plus du lien, mais plutôt à une phrase dans les mots serait des cris et des grondements.
- **`it_it_1`** [СЛОВА/ЧИСЛА]
  - REF: Sotto il ponte lo spazio in verticale libero è di 15 metri. La costruzione è terminata nell'agosto del 2011, ma l'apertura al traffico è avvenuta solo nel marzo 2017.
  - INT8: Sotto il ponte, lo spazio in verticale libero è di 15 metri. La costruzione è terminata nell'agosto del 2011, ma l'apertura al traffico è avvenuta solo nel marzo 2017.
  - INT4: Sotto il ponte, lo spazio in verticale libero è di 15 metri. La costruzione è terminata nell'agosto del 2011, ma l'apertura al traffico è avvenuta solo nel marzo.
- **`it_it_2`** [СЛОВА/ЧИСЛА]
  - REF: Se avete visto il film "Il mistero dei Templari", potreste pensare che sul retro della Dichiarazione d'Indipendenza sia disegnata una mappa del tesoro.
  - INT8: Se avete visto il film Il mistero dei Templari, potreste pensare che sul retro della Dichiarazione d'indipendenza sia disegnata una mappa del tesoro.
  - INT4: Se avete visto il film Il mistero dei emplari, potreste pensare che sul retro della dichiarazione d'indipendenza sia disegnata una mappa del tesoro.
- **`kk_kz_3`** [СЛОВА/ЧИСЛА]
  - REF: Сондықтан бұл пішімнің арақатынасы (ең қарапайым бүтін санның қатынасын алу үшін он екіге бөлу) 3:2 деп айтылады.
  - INT8: Сондықтан бұл пішімнің арақатынасы ең қарапайым бүтін санның қатынасын алу үшін 12-ге бөлу, үшті екі деп аталады.
  - INT4: Сондықтан бұл пішімнің арақатынасы ең қарапайым бүтін санның қатынасын алу үшін 12-ге бөлу, 3-ті 2 деп аталады.
- **`ky_kg_3`** [СЛОВА/ЧИСЛА]
  - REF: Аймактар аралык автобекеттен (дарыянын аркы жээги) автобустар эртеден кечке чейин каттаганы менен, көпчүлүгү, өзгөчө чыгыш жана Жакар/Бумтанг каттамындагылар саат 06:30 баштап 07:30 чейинки убакытта жөнөйт.
  - INT8: Аймактар аралык автобекеттен дарыянын аркы жээги автобустар эртеден кечке чейин каттаганы менен көпчүлүгү өзгөчө чыгыш жана жакар бумтанг каттамадагылар саат 06:30дан баштап 07:30га чейин убакытта жөнөйт.
  - INT4: Аймактар аралык автобекеттен дарыянын аркы жээги автобуста эртеден кечке чейин каттаганы менен көпчүлүгү өзгөчө чыгыш жана жакар бумтанг каттамадагылар саат 06:30дан баштап 7:30га чейин убакытта жөнөйт.
- **`pl_pl_0`** [СЛОВА/ЧИСЛА]
  - REF: Podróżni zwiedzający państwa obłożone szczególnie wysokimi podatkami mogą czasem zaoszczędzić sporo pieniędzy, szczególnie na takich towarach jak alkohol i tytoń.
  - INT8: Podróżni zwiedzający państwa obłożone, szczególnie wysokimi podatkami, mogą czasem zaoszczędzić sporo pieniędzy, szczególnie na takich towarach jak alkohol i tytoń.
  - INT4: Podróżni zwiedzający państwa obłożone, szczególnie wysockimi podatkami, mogą czasem zaoszczędzić sporo pieniędzy, szczególnie na takich towarach jak alkohol i tytoń
- **`pl_pl_1`** [СЛОВА/ЧИСЛА]
  - REF: Większość mniejszych wysp to narody niezależne lub sprzymierzone z Francją i słynące jako luksusowe nadmorskie miejscowości wypoczynkowe.
  - INT8: Większość mniejszych wysp to narody niezależny lub spymierzone z Francją i słynące jako luksusowe nad marskie miejscowości wypoczynkowe.
  - INT4: Większość mniejszych wysp to narody niezależne lub spomierzone z Francją i słynące jako luksusowe nad marskie miejscowości wypoczynkowe
- **`pl_pl_2`** [СЛОВА/ЧИСЛА]
  - REF: Zgodnie z oświadczeniem biura gubernatora wśród rannych było dziewiętnastu policjantów.
  - INT8: Zgodnie z oświadczeniem Biura Gubernatora wśródranych było 19 policjantów.
  - INT4: Zgodnie z oświadczeniem Biura Gubernatora w śródranych było 19 policjantów
- **`pl_pl_4`** [пунктуация/регистр]
  - REF: Jak twierdzi japońska agencja nuklearna, w elektrowni wykryto radioaktywny cez oraz jod.
  - INT8: Jak twierdzi japońska agencja nuklearna w elektrowni wykrytał radioaktywny cez oraz jod
  - INT4: Jak twierdzi japońska agencja nuklearna w elektrowni wykrytał radioaktywny CEZ oraz jod
- **`pt_br_0`** [СЛОВА/ЧИСЛА]
  - REF: Segundo informações, ele estava na casa dos 20 anos. Em uma declaração, Bieber disse que, "embora eu não estivesse presente nem diretamente envolvido neste trágico incidente, meus pensamentos e orações estão com a família da vítima".
  - INT8: Segundo informações, elle estava na casa dos 20 annos; em uma declaração, Biber disse que, embora eu não tivesse presente nem directamente envolvido neste tragico incidente, meus pensamentos e orações estão com a familia da victima.
  - INT4: Segunda informações, ele estava na casa dos 20 anos. Em uma declaração, Biber disse que, embora eu não tivesse presente nem directamente envolvido neste tragico incidente, meus pensamentos e orações estão com a familia da victima.
- **`pt_br_1`** [СЛОВА/ЧИСЛА]
  - REF: Construída pelos egípcios no século 3 A.C., a Grande Pirâmide é uma das muitas grandes estruturas de pirâmide construídas para honrar faraós mortos.
  - INT8: Construída pelos egípcios nos séculos 3 a C. a grande pirâmide é uma das muitas grandes estruturas da pirâmide construídas para honrar faraós mortos.
  - INT4: Construída pelos egípcios no século 3 a Cr, a grande pirâmide é uma das muitas grandes estruturas da pirâmide construídas para honrar faraós mortos.
- **`pt_br_2`** [СЛОВА/ЧИСЛА]
  - REF: Giancarlo Fisichella perdeu o controle do carro e acabou a corrida logo após a largada.
  - INT8: Jean Carlos Viziquela perdeu o controle do carro e acabou a corrida logo após a largada.
  - INT4: Jean Carlos Isichela perdeu o controle do carro e acabou a corrida logo após a largada
- **`pt_br_4`** [пунктуация/регистр]
  - REF: O scaffolding não é um método de aprendizado, mas sim uma ajuda para alunos que estão passando por uma nova experiência de aprendizado, como usar um novo computador ou começar um novo projeto.
  - INT8: O scaffolding não é um método de aprendizado, mas sim uma ajuda para alunos que estão passando por uma nova experiência de aprendizado, como usar um computador ou começar um novo projeto.
  - INT4: O scaffolding não é um método de aprendizado, mas sim uma ajuda para alunos que estão passando por uma nova experiência de aprendizado como usar um computador ou começar um novo projeto.
- **`ru_ru_0`** [пунктуация/регистр]
  - REF: В древнем Китае использовали уникальный способ обозначения периодов времени; каждый этап Китая или каждая семья, находившаяся у власти, были особой династией.
  - INT8: В Древнем Китае использовали уникальный способ обозначения периодов времени. Каждый этап Китая или каждая семья, находившаяся у власти, были особой династией.
  - INT4: В Древнем Китае использовали уникальный способ обозначения периодов времени. Каждый этап Китая или каждая семья, находившаяся у власти, были особой династией
- **`ru_ru_2`** [пунктуация/регистр]
  - REF: Во всех научных вопросах, включая психологию, были приняты взгляды Аристотеля.
  - INT8: Во всех научных вопросах, включая психологию, были приняты взгляды Аристотеля.
  - INT4: Во всех научных вопросах, включая психологию, были приняты взгляды Аристотеля
- **`ru_ru_4`** [пунктуация/регистр]
  - REF: Причиной дебатов стали разногласия относительно затрат на оказание материальной поддержки и восстановление зданий после урагана Катрина, который некоторые фискальные консерваторы в шутку назвали "новоорлеанской сделкой Буша".
  - INT8: Причиной дебатов стали разногласия относительно затрат на оказание материальной поддержки и восстановления зданий после урагана Катрина, который некоторые фискальные консерваторы в шутку назвали Новоорлеанской сделкой Буша.
  - INT4: Причиной дебатов стали разногласия относительно затрат на оказание материальной поддержки и восстановления зданий после урагана Катрина, который некоторые фискальные консерваторы в шутку назвали новоорлеанской сделкой Буша.
- **`uz_uz_0`** [пунктуация/регистр]
  - REF: Siz, shuningdek, o'zingiznikidan boshqa hukumatlar maslahatini olishni xohlashingiz mumkin, biroq ularning maslahati o'zlarining fuqarolari uchun mo'ljallangan.
  - INT8: Siz, shuningdek, o'zingiznikidan boshqa hukumatlar maslahatini olishni xohlashingiz mumkin, biroq ularning maslahati o'zlarining fuqarolari uchun mo'ljallangan.
  - INT4: Siz shuningdek, o'zingiznikidan boshqa hukumatlar maslahatini olishni xohlashingiz mumkin, biroq ularning maslahati o'zlarining fuqarolari uchun mo'ljallangan.
- **`uz_uz_1`** [пунктуация/регистр]
  - REF: Internet o'zida ommaviy hamda shaxslararo aloqa elementlarini mujassamlashtiradi.
  - INT8: Internet uzda ommaviy hamda shaxslararo aloqa elementlarini mujassamlashtiradi.
  - INT4: Internet.uzda ommaviy hamda shaxslararo aloqa elementlarini mujassamlashtiradi.
- **`uz_uz_2`** [пунктуация/регистр]
  - REF: Olimlar sayyoralar qanday qilib shakllanishini, ayniqsa, Yer qanday shakllanganini tushunishga umid qiladilar, chunki kometalar ancha avval Yer bilan to'qnashgan.
  - INT8: Olimlar sayyoralar qanday qilib shakllanishini, ayniqsa, yer qanday shakllanganini tushunishga umid qiladilar, chunki kometalar ancha avval Yer bilan to'qnashgan.
  - INT4: Olimlar sayyoralar qanday qilib shakllanishini, ayniqsa yer qanday shakllanganini tushunishga umid qiladilar, chunki kometalar ancha avval Yer bilan to'qnashgan.
- **`uz_uz_3`** [СЛОВА/ЧИСЛА]
  - REF: Masalan, dunyodagi eng keng suratga olish formati 35 mm bo'lib, bu analog fotoplyonkalar davri yakunida ustun bo'lgan fotoplyonka o'lchami bo'lgan.
  - INT8: Masalan, dunyodagi eng keng suratga olish formati o'ttiz mm bo'lib, bu analog fotoplonkalar davriy yakunida ustun bo'lgan polyonka o'lchami bo'lgan.
  - INT4: Masalan, dunyodagi eng keng suratga olish formati o'tz besh mm bo'lib, bu anal kvadropil davri yakunida ustun bo'lgan polyonka o'lchami bo'lgan.
- **`uz_uz_4`** [пунктуация/регистр]
  - REF: Kirchner xonim Argentina teatrida prezidentlikka nomzodini qo'yishni niyat qilganini e'lon qildi, xuddi shu joyda u 2005-yili Buenos-Ayres provinsiyasi delegatsiyasi a'zosi sifatida Senat uchun o'z kampaniyasini boshlagandi.
  - INT8: Kirchner xonim Argentina teatrida prezidentlikka nomzodini qo'yishni niyat qilganini e'lon qildi. Xuddi shu joyda u 2005-yili Buenos-Ayres provinsiyasi delegatsiyasi a'zosi sifatida Senat uchun o'z kompaniyasini boshlagandi.
  - INT4: Kirchner xonim Argentina teatrida prezidentlikka nomzodini qo'yishni niyat qilganini e'lon qildi, xuddi shu joyda u 2005-yili Buenos Ayres provinsiyasi delegatsiyasi a'zosi sifatida Senat uchun o'z kompaniyasini boshlagandi.

### 5.2. Расхождения `INT4 (Linux)` vs `INT8 (HONOR)` на `ru20`

Всего расхождений дословно: **8 из 20** (норм. совпадений: **17/20**).

- **`ru_ru_0`** [пунктуация/регистр]
  - REF: В древнем Китае использовали уникальный способ обозначения периодов времени; каждый этап Китая или каждая семья, находившаяся у власти, были особой династией.
  - Multilingual-v2 INT8 (HONOR): В Древнем Китае использовали уникальный способ обозначения периодов времени. Каждый этап Китая или каждая семья, находившаяся у власти, были особой династией.
  - Multilingual-v2 INT4 (Linux): В Древнем Китае использовали уникальный способ обозначения периодов времени. Каждый этап Китая или каждая семья, находившаяся у власти, были особой династией
- **`ru_ru_2`** [пунктуация/регистр]
  - REF: Во всех научных вопросах, включая психологию, были приняты взгляды Аристотеля.
  - Multilingual-v2 INT8 (HONOR): Во всех научных вопросах, включая психологию, были приняты взгляды Аристотеля.
  - Multilingual-v2 INT4 (Linux): Во всех научных вопросах, включая психологию, были приняты взгляды Аристотеля
- **`ru_ru_4`** [пунктуация/регистр]
  - REF: Причиной дебатов стали разногласия относительно затрат на оказание материальной поддержки и восстановление зданий после урагана Катрина, который некоторые фискальные консерваторы в шутку назвали "новоорлеанской сделкой Буша".
  - Multilingual-v2 INT8 (HONOR): Причиной дебатов стали разногласия относительно затрат на оказание материальной поддержки и восстановления зданий после урагана Катрина, который некоторые фискальные консерваторы в шутку назвали Новоорлеанской сделкой Буша.
  - Multilingual-v2 INT4 (Linux): Причиной дебатов стали разногласия относительно затрат на оказание материальной поддержки и восстановления зданий после урагана Катрина, который некоторые фискальные консерваторы в шутку назвали новоорлеанской сделкой Буша.
- **`ru_ru_5`** [пунктуация/регистр]
  - REF: В 1990 году он был добавлен в список всемирного наследия, находящегося под угрозой из-за опасности со стороны песков пустыни.
  - Multilingual-v2 INT8 (HONOR): В 1990 году он был добавлен в список Всемирного наследия, находящегося под угрозой из-за опасности со стороны песков пустыни.
  - Multilingual-v2 INT4 (Linux): В 1990 году он был добавлен в список Всемирного наследия, находящегося под угрозой из-за опасности со стороны Песков пустыни.
- **`ru_ru_11`** [СЛОВА/ЧИСЛА]
  - REF: Серия ASUS Eee PC, ранее представленная во всём мире с ориентацией на такие факторы, как экономия средств и функциональность, стала горячей темой во время месяца информационных технологий в Тайбэе в 2007 году.
  - Multilingual-v2 INT8 (HONOR): Серия Асус И Пи Си, ранее представленная во всём мире с ориентацией на такие факторы, как экономия средств и функциональность, стала горячей темой во время месяца информационных технологий в Тайбэе в 2007 году.
  - Multilingual-v2 INT4 (Linux): Серия "Асус И Писи" ранее представленная во всём мире с ориентацией на такие факторы, как экономия средств и функциональность, стала горячей темой во время месяца информационных технологий в Тайбэе в 2007 году.
- **`ru_ru_14`** [СЛОВА/ЧИСЛА]
  - REF: Только мутации в клетках зародышевой линии могут передаваться далее детям, в то время как мутации где-то ещё могут привести к гибели клеток или раку.
  - Multilingual-v2 INT8 (HONOR): Только мутации в клетках зародышевой линии могут передаваться далее детям, в то время как мутации где-то ещё могут привести к гибели клеток или раку.
  - Multilingual-v2 INT4 (Linux): Только мутации в клетках зародышевой линии могут передаваться далее детям, в то время как мутация где-то ещё могут привести к гибели клеток или раку.
- **`ru_ru_15`** [СЛОВА/ЧИСЛА]
  - REF: Энергия кундалини (энергия просветления) в кундалини-йоге пробуждается через позы йоги, дыхательные упражнения, мантры и визуализации.
  - Multilingual-v2 INT8 (HONOR): Энергия Кундалини, энергия просветления. В Кундалини-йоге пробуждается через поза-йоги, дыхательные упражнения, мантры и визуализации.
  - Multilingual-v2 INT4 (Linux): Энергия Кундалини, энергия просветления. В Кундалини-йоге пробуждается через пози йоги. Дыхательные упражнения, мантры и визуализации.
- **`ru_ru_19`** [пунктуация/регистр]
  - REF: 53-летний Куомо начал свою деятельность на посту губернатора в начале этого года и подписал законопроект о легализации однополых браков в прошлом месяце.
  - Multilingual-v2 INT8 (HONOR): Пятидесятитрёхлетний Куомо начал свою деятельность на посту губернатора в начале этого года и подписал законопроект о легализации однополых браков в прошлом месяце.
  - Multilingual-v2 INT4 (Linux): Пятидесятитрёхлетний Куомо начал свою деятельность на посту губернатора, в начале этого года и подписал законопроект о легализации однополых браков в прошлом месяце.

### 5.3. Показательные примеры side-by-side (`ru_ru_1`, `ru_ru_11`, `ru_ru_12`, `ru_ru_13`)

#### `ru_ru_1`
- **Эталон:** Мадагаскар намного больше других и  является самобытным континентом в том, что касается дикой природы.
- **GigaAM-v3:** Мадагаскар намного больше других и является самобытным континентом в том, что касается дикой природы.
- **GigaAM-Multilingual-v2 INT8 (HONOR):** Мадагаскар намного больше других и является самобытным континентом в том, что касается дикой природы.
- **GigaAM-Multilingual-v2 INT4 (Linux):** Мадагаскар намного больше других и является самобытным континентом в том, что касается дикой природы.
- **GigaAM-v4 e2e (INT8):** Мадагаскар намного больше других и является самобытным континентом в том, что касается дикой природы.
- **TinyASR (file):** Мадагаскар намного больше других и является самобытным континентом в том, что касается дикой природы.
- **TinyASR (live):** Мадагаскар намного больше других и является самобытным континентом в том, что касается дикой природы.
- **Gemma 4 E4B (без языка):** Madagascar, unlike other countries, is a unique continent in terms of wild nature.
- **Gemma 4 E4B (с языком):** Мадагаскар намного больше других и является самобытным континентом в том, что касается дикой природы.
- **Nemotron 3.5 INT4 (560 мс):** Мадагаскар намного больше других и является самобытным континентом в том, что касается дикой природы.
- **Система Google ASR:** Мадагаскар намного больше других и является самобытным континентом в том что касается дикой природы
- **T-one (вживую, 8 кГц):** мадагаскар намного больше других и является самобытным континентом в том что касается дикой природы
- **Whisper base:** Мадагаскар намного больше других является самобытным континентом в том, что касается дикой природы.
- **Whisper small:** Мадагаскар намного больше других и является самобытным континентом в том, что касается дикой природы.
- **Whisper large-v3-turbo:** мадагаскар намного больше других и является самобытным континентом в том что касается дикой природы

#### `ru_ru_11`
- **Эталон:** Серия ASUS Eee PC, ранее представленная во всём мире с ориентацией на такие факторы, как экономия средств и функциональность, стала горячей темой во время месяца информационных технологий в Тайбэе в 2007 году.
- **GigaAM-v3:** Серия Asus EPC, ранее представленная во всём мире с ориентацией на такие факторы, как экономия средств и функциональность, стала горячей темой во время месяца информационных технологий в Тайвее в 2007 году.
- **GigaAM-Multilingual-v2 INT8 (HONOR):** Серия Асус И Пи Си, ранее представленная во всём мире с ориентацией на такие факторы, как экономия средств и функциональность, стала горячей темой во время месяца информационных технологий в Тайбэе в 2007 году.
- **GigaAM-Multilingual-v2 INT4 (Linux):** Серия "Асус И Писи" ранее представленная во всём мире с ориентацией на такие факторы, как экономия средств и функциональность, стала горячей темой во время месяца информационных технологий в Тайбэе в 2007 году.
- **GigaAM-v4 e2e (INT8):** Серия ASUS EI PC, ранее представленная во всём мире с ориентацией на такие факторы, как экономия средств и функциональность, стала горячей темой во время месяца информационных технологий в Тайбее в 2007 году.
- **TinyASR (file):** Серия Asus и PC, ранее представленная во всём мире с ориентацией на такие факторы, как экономия средств и функциональность, стала горячей темой во время месяца информационных технологий в Тайбэй в 2007 году.
- **TinyASR (live):** Серия Asus и PC, ранее представленная во всём мире с ориентацией на такие факторы, как экономия средств и функциональность, стала горячей темой во время месяца информационных технологий в Тайбэй в 2007 году.
- **Gemma 4 E4B (без языка):** Серия ASUS Eee PC, ранее представленная во всём мире с ориентацией на такие факторы, как экономия средств и функциональность, стала горячей темой во время Месяца информационных технологий в Тайбэе в 2007 году.
- **Gemma 4 E4B (с языком):** Серия ASUS Eee PC, ранее представленная во всём мире с ориентацией на такие факторы, как экономия средств и функциональность, стала горячей темой во время Месяца информационных технологий в Тайбэе в 2007 году.
- **Nemotron 3.5 INT4 (560 мс):** Серия АСУСИПси ранее представленное во всем мире сориентации Натеки факторы, как экономия средств и функциональность, стала горячей темой во время месяца информационных технологий в Тайве в две тысячи седьмом году.
- **Система Google ASR:** серия Asus и PC ранее представленное во всём мире с ориентацией на такие факторы как экономия средств и функциональность стала горячей темой во время месяце информационных технологий в 2007 году
- **T-one (вживую, 8 кГц):** серия асус и писи ранее представленная во всем мире с ориентацией на такие факторы как экономия средств и функциональность стала горячей темой во время месяца информационных технологий в тайбэе в две тысячи седьмом году
- **Whisper base:** Серия ASUS и PC ранее представлены во всем мире с ориентацией на такие факторы, как экономия средств и функциональность, стало горячий темы во время месяца информационных технологий в тайбе в 2007 году.
- **Whisper small:** Серия ASUS e-PC, ранее представленная во всем мире с ориентацией на такие факторы, как экономия средств и функциональность, стала горячей темой во время месяца информационных технологий в Тайбее в 2007 году.
- **Whisper large-v3-turbo:** Серия Asus EPC, ранее представленная во всем мире с ориентацией на такие факторы, как экономия средств и функциональность, стала горячей темой во время месяца информационных технологий в Тайбэе в 2007 году.

#### `ru_ru_12`
- **Эталон:** Переносчиками являются свиньи, от которых через комаров болезнь затем передаётся человеку.
- **GigaAM-v3:** Переносчиками являются свиньи, от которых через комаров болезнь затем передаётся человеку.
- **GigaAM-Multilingual-v2 INT8 (HONOR):** Переносчиками являются свиньи, от которых через комаров болезнь затем передаётся человеку.
- **GigaAM-Multilingual-v2 INT4 (Linux):** Переносчиками являются свиньи, от которых через комаров болезнь затем передаётся человеку.
- **GigaAM-v4 e2e (INT8):** Переносчиками являются свиньи, от которых через комаров болезнь затем передаётся человеку.
- **TinyASR (file):** Переносчиками являются свиньи. Под которых через комаров болезнь затем передаётся человеку.
- **TinyASR (live):** Переносчиками являются свиньи. От которых через комаров болезнь затем передаётся человеку.
- **Gemma 4 E4B (без языка):** Переносчиками являются свиньи, от которых через комаров болезнь затем передаётся человеку.
- **Gemma 4 E4B (с языком):** Переносчиками являются свиньи, от которых через комаров болезнь затем передаётся человеку.
- **Nemotron 3.5 INT4 (560 мс):** Переносчиками является свиньи, от которых через Коморов болезнь затем передается человеку
- **Система Google ASR:** переносчиками является свиньи от которых через комаров болезнь затем передается человеку
- **T-one (вживую, 8 кГц):** переносчиком является свиньи от которых через комаров болезнь затем передается человеку
- **Whisper base:** Переносчиками являются свиньи, от которых с череском моров болезь затем передаяться человеку.
- **Whisper small:** Переносчиками является свиньи, от которых через комморок болезнь затем передаётся человеку.
- **Whisper large-v3-turbo:** Переносчиками являются свиньи, от которых через комаров болезнь затем передается человеку.

#### `ru_ru_13`
- **Эталон:** Также может быть выгодно купить Wild Card, которая позволяет посещать национальные парки ЮАР либо выборочно, либо все.
- **GigaAM-v3:** Также может быть выгодно купить Wildcard, которая позволяет посещать национальные парки ЮАР либо выборочно, либо все.
- **GigaAM-Multilingual-v2 INT8 (HONOR):** Также может быть выгодно купить вилдкард, которая позволяет посещать национальные парки ЮАР либо выборочно, либо все.
- **GigaAM-Multilingual-v2 INT4 (Linux):** Также может быть выгодно купить вилдкард, которая позволяет посещать национальные парки ЮАР либо выборочно, либо все.
- **GigaAM-v4 e2e (INT8):** Также может быть выгодно купить WorldCard, которая позволяет посещать национальные парки ЮАР либо выборочно, либо все.
- **TinyASR (file):** Также может быть выгодно купить вилл-карт. Которая позволяет посещать национальный парк ЮАР, либо выброшно, либо все.
- **TinyASR (live):** Также может быть выгодно купить вилкард. Которая позволяет посещать национальные парки ЮАР, либо выброшно, либо все.
- **Gemma 4 E4B (без языка):** Также может быть выгодно купить Wild Card, которая позволяет посещать национальные парки ЮАР либо выборочно, либо выборочно.
- **Gemma 4 E4B (с языком):** Также может быть выгодно купить Wildcard, которая позволяет посещать национальные парки ЮАР либо выборочно, либо в целом.
- **Nemotron 3.5 INT4 (560 мс):** Также может быть выгодно купить виллкард, которая позволяет посещать национальные парки UAR либо выброшно, либо все
- **Система Google ASR:** также может быть выгодно купить wildcard которая позволяет посещать национальные парки ЮАР либо выборышну либо все
- **T-one (вживую, 8 кГц):** также может быть выгодно купить виллкарт которое позволяет посещать национальные парки юар либо выборошную либо все
- **Whisper base:** Также может быть выгодно купить вилд карт, которая позволяет посещать национальные парки UR, либо выбрышно, либо все.
- **Whisper small:** Также может быть выгодно купить вилт-карт, которая позволяет посещать национальные парки UR, либо выброшенную, либо все.
- **Whisper large-v3-turbo:** Также может быть выгодно купить вилдкарт, которая позволяет посещать национальные парки ЮАР либо выборочно, либо все.
