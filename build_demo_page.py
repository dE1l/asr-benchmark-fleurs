#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate standalone static HTML demo page demo/index.html.

Zero external JS/CSS/CDN dependencies — works offline and from any static host (e.g. GitHub Pages).
Shows all 20 ru20 clips across all 19 model variants (including Telegram TinyASR and T-Bank T-one) + 2 multilingual showcase clips (it_it_1, uz_uz_3),
plus a collapsible block with full extended summary tables from summary_tables.md.
"""
from __future__ import annotations

import html
import json
import re
import unicodedata
from pathlib import Path

HABR = Path(__file__).resolve().parent
DATA = HABR / "data"
DEMO = HABR / "demo"
AUDIO = DEMO / "audio"
NOV = DATA / "november"
CODEX_HONOR_10 = DATA / "honor-speech-results.json"
CODEX_DIMQ1 = DATA / "dimq1-comparison.json"

FEATURED = {
    "ru_ru_1": "Gemma 4 E4B без языка переводит на английский",
    "ru_ru_7": "Gemma 4 E4B: год 2022 вместо 2002 (hetz1) и обрыв (HONOR)",
    "ru_ru_11": "ASUS Eee PC — тест брендов и аббревиатур",
    "ru_ru_12": "«через комаров» — ослышки Whisper и ML CTC",
    "ru_ru_13": "Wild Card и ЮАР — редкие термины и повтор слова",
    "ru_ru_14": "Gemma 4 E4B выдумала «в соматических клетках», Whisper — «коммутации»",
    "ru_ru_17": "TinyASR: «им личный путь» вместо «и Млечный Путь»",
    "ru_ru_19": "Gemma 4 E4B: «33-летний» вместо «53-летний» vs «Пятидесятитрёхлетний» у GigaAM",
    "it_it_1": "GigaAM-Multilingual-v2 INT4 теряет год «2017» в конце фразы",
}


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def load_jsonl_clips(p: Path) -> dict[str, str]:
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if "clip" in obj:
            out[obj["clip"].removesuffix(".wav")] = obj["text"].strip()
    return out


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower().replace("ё", "е")
    s = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in s)
    return re.sub(r"\s+", " ", s).strip()


def ed(a: list[str], b: list[str]) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def clip_wer(ref: str, hyp: str) -> tuple[float, int, int]:
    r = norm(ref).split()
    h = norm(hyp).split()
    e = ed(r, h)
    return (100.0 * e / len(r) if r else 0.0), e, len(r)


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def tokenize_keep_spans(text: str) -> tuple[list[str], list[str], list[str]]:
    """Split text into word tokens (keeping original surface), normalized tokens, and gaps around them.

    len(gaps) == len(raw_words) + 1. Punctuation/symbol-only runs stay in gaps.
    """
    raw_words: list[str] = []
    norm_words: list[str] = []
    gaps: list[str] = []
    pos = 0
    for m in re.finditer(r"[^\s]+", text):
        # Extract word chars inside whitespace-delimited chunk while keeping leading/trailing punct in gaps
        chunk = m.group(0)
        nw = norm(chunk)
        if not nw:
            continue
        # Sub-split if chunk contains internal punct that turns into spaces in norm() (e.g. hyphenated tokens)
        parts = nw.split()
        if len(parts) == 1:
            gaps.append(text[pos:m.start()])
            raw_words.append(chunk)
            norm_words.append(parts[0])
            pos = m.end()
        else:
            # Find each normalized sub-word span inside chunk
            cur = m.start()
            for part_m in re.finditer(r"[^\W_]+", chunk, re.UNICODE):
                pn = norm(part_m.group(0))
                if not pn:
                    continue
                s = m.start() + part_m.start()
                e = m.start() + part_m.end()
                gaps.append(text[pos:s])
                raw_words.append(text[s:e])
                norm_words.append(pn)
                pos = e
    gaps.append(text[pos:])
    return raw_words, norm_words, gaps


def highlight_diff(ref: str, hyp: str) -> str:
    """Return HTML for hyp with word-level diff marks relative to normalized ref."""
    ref_raw, ref_norm, _ = tokenize_keep_spans(ref)
    hyp_raw, hyp_norm, hyp_gaps = tokenize_keep_spans(hyp)
    n, m = len(ref_norm), len(hyp_norm)
    if n == 0:
        return esc(hyp)
    errs = ed(ref_norm, hyp_norm)
    if errs == 0:
        return esc(hyp)
    if errs / n > 0.7:
        return f'<span class="d-full-err" title="Сильное расхождение с эталоном">{esc(hyp)}</span>'

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref_norm[i - 1]
        row, prow = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp_norm[j - 1] else 1
            row[j] = min(prow[j] + 1, row[j - 1] + 1, prow[j - 1] + cost)

    ops: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref_norm[i - 1] == hyp_norm[j - 1] else 1):
            ops.append(("eq" if ref_norm[i - 1] == hyp_norm[j - 1] else "sub", i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    ops.reverse()

    out: list[str] = []
    for kind, ri, hj in ops:
        if kind == "del":
            assert ri is not None
            out.append(f' <del class="d-del" title="Пропущено из эталона">{esc(ref_raw[ri])}</del>')
        else:
            assert hj is not None
            out.append(esc(hyp_gaps[hj]))
            hw = esc(hyp_raw[hj])
            if kind == "eq":
                out.append(hw)
            elif kind == "sub":
                assert ri is not None
                out.append(f'<mark class="d-sub" title="Эталон: {esc(ref_raw[ri])}">{hw}</mark>')
            else:
                out.append(f'<mark class="d-ins" title="Лишнее слово">{hw}</mark>')
    out.append(esc(hyp_gaps[m]))
    return "".join(out)


def badge_cls(wer: float) -> str:
    if wer == 0:
        return "b-ok"
    if wer <= 10.0:
        return "b-mid"
    return "b-bad"


def md_inline_to_html(s: str) -> str:
    """Escape HTML first, then render inline `code` and **bold** spans."""
    s = esc(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    return s


def md_tables_to_html(md_text: str) -> str:
    """Convert headings and pipe tables from the first part of summary_tables.md to clean HTML."""
    head_part = md_text.split("## Раздел 5.", 1)[0]
    blocks = head_part.strip().splitlines()
    out: list[str] = []
    i = 0
    while i < len(blocks):
        ln = blocks[i].strip()
        if ln.startswith("## "):
            out.append(f"<h3>{md_inline_to_html(ln[3:])}</h3>")
            i += 1
        elif ln.startswith("|"):
            tbl = []
            while i < len(blocks) and blocks[i].strip().startswith("|"):
                tbl.append(blocks[i].strip())
                i += 1
            if len(tbl) >= 3:
                headers = [c.strip() for c in tbl[0].strip("|").split("|")]
                out.append('<div class="table-wrap"><table class="sum-tbl"><thead><tr>' + "".join(f"<th>{md_inline_to_html(h)}</th>" for h in headers) + "</tr></thead><tbody>")
                for row in tbl[2:]:
                    cells = [c.strip() for c in row.strip("|").split("|")]
                    out.append("<tr>" + "".join(f"<td>{md_inline_to_html(c)}</td>" for c in cells) + "</tr>")
                out.append("</tbody></table></div>")
        elif ln.startswith("*") and ln.endswith("*"):
            out.append(f'<p class="sum-note">{md_inline_to_html(ln.strip("*"))}</p>')
            i += 1
        else:
            i += 1
    return "\n".join(out)


def main():
    refs_ru20_raw = load_json(NOV / "ru20" / "fleurs_ru20_refs.json")
    ru20_ids = sorted(refs_ru20_raw.keys(), key=lambda s: int(s.rsplit("_", 1)[1]))

    loc20 = load_json(NOV / "ru20" / "ru20_local.json")
    ml_all = load_json(NOV / "gigaam_ml_hetz1.json")
    g4_ru20 = load_json(NOV / "ru20" / "ru_e4b.json")
    g2_ru20 = load_json(NOV / "ru20" / "ru_e2b.json")
    sys_ru20 = load_json(NOV / "ru20" / "system_honor_ru20.json")
    dim = load_json(CODEX_DIMQ1)
    v2_int4_ru20 = load_jsonl_clips(DATA / "gigaam_v2_int4_ru20.jsonl")
    v4_data = load_json(DATA / "gigaam_v4_ru20.json")
    whisper = load_json(DATA / "whisper_ru20.json")
    tiny_data = load_json(DATA / "tinyasr_eval.json")
    tone_hetz = load_json(DATA / "tone_ru20_hetz1.json")

    ru_models: list[tuple[str, str, str, dict[str, str]]] = [
        ("GigaAM-v4 e2e (INT8)", "253 МБ", "hetz1 · onnx-asr", {k: v["hyp"] for k, v in v4_data["ru20"].items()}),
        ("GigaAM-v3 e2e (INT8)", "226 МБ", "hetz1 · sherpa-onnx", {k: v["hyp"] for k, v in loc20["gigaam-v3"].items()}),
        ("GigaAM-Multilingual-v2 (INT8, 160 мс)", "847 МБ", "HONOR · ORT 1.28", {k: v["hyp"] for k, v in dim["giga"]["clips"].items()}),
        ("GigaAM-Multilingual-v2 (INT4, 160 мс)", "578 МБ", "hetz1 · ORT", v2_int4_ru20),
        ("Whisper large-v3-turbo (int8)", "1,62 ГБ*", "hetz1 · faster-whisper", {k: v["hyp"] for k, v in whisper["large-v3-turbo"].items()}),
        ("Gemma 4 E4B (с языком)", "3,66 ГБ", "hetz1 · LiteRT-LM", {k: v["hyp"] for k, v in g4_ru20["lang"].items()}),
        ("TinyASR (live, en-ru-uk)", "35 МБ*", "hetz1 · Rust AVX2 (GPL-3.0)", {k: v["hyp"] for k, v in tiny_data["ru20_live"].items()}),
        ("TinyASR (file, en-ru-uk)", "35 МБ*", "hetz1 · Rust AVX2 (GPL-3.0)", {k: v["hyp"] for k, v in tiny_data["ru20_file"].items()}),
        ("Whisper small (int8)", "484 МБ*", "hetz1 · faster-whisper", {k: v["hyp"] for k, v in whisper["small"].items()}),
        ("GigaAM-Multilingual (CTC)", "225 МБ", "hetz1 · без знаков", {k: v["hyp"] for k, v in ml_all["ru20"].items()}),
        ("Gemma 4 E4B (без языка)", "3,66 ГБ", "hetz1 · LiteRT-LM", {k: v["hyp"] for k, v in g4_ru20["plain"].items()}),
        ("Gemma 4 E2B (без языка)", "2,59 ГБ", "hetz1 · LiteRT-LM", {k: v["hyp"] for k, v in g2_ru20["plain"].items()}),
        ("Gemma 4 E2B (с языком)", "2,59 ГБ", "hetz1 · LiteRT-LM", {k: v["hyp"] for k, v in g2_ru20["lang"].items()}),
        ("Системный Google ASR", "~62 МБ", "HONOR · live, без знаков", {k: v["hyp"] for k, v in sys_ru20.items()}),
        ("zipformer-ru (вживую)", "29 МБ", "hetz1 · без знаков", {k: v["hyp"] for k, v in loc20["zipformer-ru"].items()}),
        ("T-one (вживую, 8 кГц)", "144 МБ", "hetz1 · sherpa-onnx, без знаков", {k: v["hyp"] for k, v in tone_hetz["sherpa_onnx"]["stream_16k_internal"]["clips"].items()}),
        ("Nemotron 3.5 INT4 (560 мс)", "794 МБ", "HONOR · ORT 1.28", {k: v["hyp"] for k, v in dim["dim560"]["clips"].items()}),
        ("Nemotron 3.5 INT4 (1120 мс)", "794 МБ", "HONOR · ORT 1.28", {k: v["hyp"] for k, v in dim["dim1120"]["clips"].items()}),
        ("Whisper base (int8)", "145 МБ*", "hetz1 · faster-whisper", {k: v["hyp"] for k, v in whisper["base"].items()}),
    ]

    h10_warm = {r["clip"]: r for r in load_json(CODEX_HONOR_10) if r["phase"] == "warm"}
    v2_int8_55 = load_jsonl_clips(DATA / "host-corpus-results.jsonl")
    v2_int4_55 = load_jsonl_clips(DATA / "gigaam_v2_int4_corpus55.jsonl")
    hb = load_json(DATA / "honor_ru20_bench.json")
    v2_honor_int4_55 = {k: v["hyp"] for k, v in hb["gigaam_v2_int4_corpus55"]["clips"].items()}

    cards_data = []
    for cid in ru20_ids:
        ref = refs_ru20_raw[cid]["ref"]
        sec = refs_ru20_raw[cid]["sec"]
        rows = []
        for mname, msize, mwhere, mdict in ru_models:
            hyp = mdict[cid]
            wer, e, n = clip_wer(ref, hyp)
            rows.append((mname, msize, mwhere, hyp, wer, e, n))
        cards_data.append({
            "id": cid,
            "lang": "ru",
            "sec": sec,
            "ref": ref,
            "featured": FEATURED.get(cid, ""),
            "err_rows": sum(1 for r in rows if r[5] > 0),
            "rows": rows,
            "note": "",
        })

    for cid, lang_lbl, tiny_lbl, tiny_size, note in [
        ("it_it_1", "it", "TinyASR (file, en-es-it-pt)", "34 МБ*", "Проверка INT4: GigaAM-Multilingual-v2 INT4 теряет год «2017» в конце предложения и на HONOR, и на Linux, тогда как INT8 и TinyASR (file) его сохранили."),
        ("uz_uz_3", "uz", "TinyASR (file, uz-Latn)", "36 МБ*", "Пример расхождения ARM vs x86: на Linux INT8 WER оказался ниже (20,8% против 25% на HONOR), хотя в переводе с узбекского «35 мм» превратились в «30 мм». TinyASR (uz-Latn) использует диакритику ş/ç/ö вместо sh/ch/o' и пропустил «mm»."),
    ]:
        ref = h10_warm[cid]["ref"]
        sec = round(h10_warm[cid]["audioMs"] / 1000.0, 1)
        m3 = [
            ("GigaAM-Multilingual-v2 INT8 (HONOR)", "847 МБ", "HONOR · 10.12.2026", h10_warm[cid]["hyp"]),
            ("GigaAM-Multilingual-v2 INT4 (HONOR)", "578 МБ", "HONOR · ORT 1.28", v2_honor_int4_55[cid]),
            ("GigaAM-Multilingual-v2 INT8 (Linux)", "847 МБ", "hetz1 · ORT 1.28", v2_int8_55[cid]),
            ("GigaAM-Multilingual-v2 INT4 (Linux)", "578 МБ", "hetz1 · ORT", v2_int4_55[cid]),
            (tiny_lbl, tiny_size, "hetz1 · Rust AVX2 (GPL-3.0)", tiny_data["corpus55_file"][cid]["hyp"]),
        ]
        rows = []
        for mname, msize, mwhere, hyp in m3:
            wer, e, n = clip_wer(ref, hyp)
            rows.append((mname, msize, mwhere, hyp, wer, e, n))
        cards_data.append({
            "id": cid,
            "lang": lang_lbl,
            "sec": sec,
            "ref": ref,
            "featured": FEATURED.get(cid, ""),
            "err_rows": sum(1 for r in rows if r[5] > 0),
            "rows": rows,
            "note": note,
        })

    sum_html = md_tables_to_html((HABR / "summary_tables.md").read_text(encoding="utf-8"))

    jump_pills = " ".join(
        f'<a class="pill" href="#{esc(cid)}">{esc(cid)}</a>'
        for cid in FEATURED
    )

    cards_html = []
    for c in cards_data:
        mp3_rel = f"audio/{c['id']}.mp3"
        assert (AUDIO / f"{c['id']}.mp3").exists(), f"Missing {AUDIO / (c['id'] + '.mp3')}"
        feat_attr = "1" if c["featured"] else "0"
        badge_feat = f'<span class="tag-feat">★ {esc(c["featured"])}</span>' if c["featured"] else ""
        note_html = f'<p class="clip-note">{esc(c["note"])}</p>' if c["note"] else ""
        tr_html = []
        for mname, msize, mwhere, hyp, wer, e, n in c["rows"]:
            ws = f"{wer:.0f}%" if wer == int(wer) else f"{wer:.1f}%".replace(".", ",")
            row_err = "1" if e > 0 else "0"
            tr_html.append(
                f'<tr data-row-err="{row_err}"><td class="m-name">{esc(mname)} <span class="m-size">{esc(msize)}</span><div class="m-where">{esc(mwhere)}</div></td>'
                f'<td class="m-wer"><span class="badge {badge_cls(wer)}">{ws}</span><div class="m-err">{e}/{n}</div></td>'
                f'<td class="m-hyp">{highlight_diff(c["ref"], hyp)}</td></tr>'
            )
        cards_html.append(f'''
<section class="card" id="{esc(c['id'])}" data-featured="{feat_attr}" data-err-rows="{c['err_rows']}">
  <div class="card-head">
    <div>
      <a class="clip-id" href="#{esc(c['id'])}">{esc(c['id'])}</a>
      <span class="clip-meta">{esc(c['lang'].upper())} · {c['sec']:.1f} с</span>
      {badge_feat}
    </div>
    <audio controls preload="none" src="{esc(mp3_rel)}"></audio>
  </div>
  <div class="ref-box"><strong>Эталон FLEURS:</strong> {esc(c['ref'])}</div>
  {note_html}
  <div class="table-wrap">
    <table>
      <thead><tr><th>Модель</th><th>WER</th><th>Расшифровка (как вернула модель)</th></tr></thead>
      <tbody>{''.join(tr_html)}</tbody>
    </table>
  </div>
</section>''')

    page = f'''<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Офлайн-ASR на Android: 22 аудиодорожки, 19 вариантов и сводные таблицы</title>
<style>
  :root {{
    --bg: #f6f7f9;
    --card: #ffffff;
    --ink: #111827;
    --muted: #6b7280;
    --line: #e5e7eb;
    --accent: #2563eb;
    --ok-bg: #dcfce7; --ok-ink: #166534;
    --mid-bg: #fef3c7; --mid-ink: #92400e;
    --bad-bg: #fee2e2; --bad-ink: #991b1b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px 16px 48px;
    background: var(--bg); color: var(--ink);
    font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
  }}
  .wrap {{ max-width: 1020px; margin: 0 auto; }}
  header h1 {{ margin: 0 0 8px; font-size: 24px; line-height: 1.25; }}
  header p {{ margin: 0 0 12px; color: var(--muted); }}
  .quick-jumps {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 14px; font-size: 13px; color: var(--muted); }}
  .pill {{
    text-decoration: none; color: #1d4ed8; background: #eff6ff; border: 1px solid #bfdbfe;
    border-radius: 999px; padding: 3px 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
  }}
  details.summary-box {{
    background: var(--card); border: 1px solid var(--line); border-radius: 12px;
    padding: 12px 16px; margin-bottom: 14px;
  }}
  details.summary-box summary {{ cursor: pointer; font-weight: 700; color: var(--ink); }}
  .sum-tbl {{ font-size: 12.5px; margin-bottom: 10px; }}
  .sum-tbl th, .sum-tbl td {{ padding: 5px 7px; }}
  .sum-note {{ font-size: 12px; color: var(--muted); margin: 4px 0 12px; }}
  .controls {{
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    margin-bottom: 18px; position: sticky; top: 0; z-index: 5;
    background: rgba(246,247,249,0.95); padding: 10px 0; backdrop-filter: blur(6px);
  }}
  .btn {{
    border: 1px solid var(--line); background: #fff; color: var(--ink);
    border-radius: 999px; padding: 7px 14px; font-size: 13.5px; cursor: pointer; font-weight: 500;
  }}
  .btn.active {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
  .jump {{ margin-left: auto; font-size: 13px; color: var(--muted); }}
  .card {{
    background: var(--card); border: 1px solid var(--line); border-radius: 12px;
    padding: 16px; margin-bottom: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03);
    scroll-margin-top: 72px;
  }}
  .card-head {{
    display: flex; flex-wrap: wrap; gap: 12px; justify-content: space-between; align-items: center;
    margin-bottom: 10px;
  }}
  a.clip-id {{ font-weight: 700; color: var(--ink); text-decoration: none; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 14.5px; }}
  a.clip-id:hover {{ color: var(--accent); text-decoration: underline; }}
  .clip-meta {{ margin-left: 8px; font-size: 12.5px; color: var(--muted); }}
  .tag-feat {{
    display: inline-block; margin-left: 8px; padding: 2px 8px; border-radius: 999px;
    background: #eff6ff; color: #1d4ed8; font-size: 12px; font-weight: 600;
  }}
  audio {{ height: 34px; width: min(320px, 100%); }}
  .ref-box {{
    background: #f9fafb; border-left: 3px solid var(--accent);
    padding: 9px 12px; border-radius: 6px; margin-bottom: 10px; font-size: 14.5px;
  }}
  .clip-note {{ margin: 0 0 10px; font-size: 13px; color: #92400e; background: #fffbeb; padding: 6px 10px; border-radius: 6px; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th, td {{ text-align: left; padding: 7px 8px; border-top: 1px solid var(--line); vertical-align: top; }}
  th {{ font-size: 12px; color: var(--muted); font-weight: 600; border-top: none; }}
  .m-name {{ width: 265px; font-weight: 600; white-space: nowrap; }}
  .m-size {{ display: inline-block; margin-left: 5px; padding: 0 5px; border-radius: 4px; background: #f3f4f6; color: #374151; font-size: 11px; font-weight: 600; }}
  .m-where {{ font-weight: 400; font-size: 11.5px; color: var(--muted); }}
  .m-wer {{ width: 76px; white-space: nowrap; }}
  .m-err {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
  .badge {{ display: inline-block; padding: 1px 7px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .b-ok {{ background: var(--ok-bg); color: var(--ok-ink); }}
  .b-mid {{ background: var(--mid-bg); color: var(--mid-ink); }}
  .b-bad {{ background: var(--bad-bg); color: var(--bad-ink); }}
  .m-hyp {{ word-break: break-word; }}
  mark.d-sub {{ background: var(--bad-bg); color: var(--bad-ink); border-radius: 4px; padding: 0 3px; font-weight: 600; }}
  mark.d-ins {{ background: var(--mid-bg); color: var(--mid-ink); border-radius: 4px; padding: 0 3px; font-weight: 600; }}
  del.d-del {{ display: inline-block; background: #fff5f5; color: #b91c1c; border: 1px dashed #fca5a5; border-radius: 4px; padding: 0 3px; font-size: 12px; text-decoration: line-through; margin-right: 2px; }}
  .d-full-err {{ display: inline-block; background: var(--bad-bg); color: var(--bad-ink); border-radius: 6px; padding: 2px 6px; }}
  body.no-diff mark.d-sub, body.no-diff mark.d-ins {{ background: transparent; color: inherit; padding: 0; font-weight: inherit; }}
  body.no-diff del.d-del {{ display: none; }}
  body.no-diff .d-full-err {{ background: transparent; color: inherit; padding: 0; }}
  .diff-legend {{ font-size: 12px; color: var(--muted); margin: 0 0 10px; }}
  footer {{ margin-top: 24px; font-size: 12.5px; color: var(--muted); border-top: 1px solid var(--line); padding-top: 12px; }}
  footer a {{ color: #1d4ed8; }}
  .hidden {{ display: none !important; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Офлайн-распознавание речи на Android: прослушка тестовых дорожек</h1>
    <p>20 русских клипов FLEURS (<code>ru20</code>, 19 вариантов моделей, включая Telegram <code>TinyASR</code> и <code>T-one</code> от Т-Банка) + 2 показательных клипа (<code>it_it_1</code>, <code>uz_uz_3</code>) для сравнения <code>GigaAM-Multilingual-v2</code> INT8/INT4 и <code>TinyASR</code>. В карточках показаны расшифровки исходного сравнительного прогона (Таблица 1) плюс HONOR INT4 на <code>it_it_1</code> и <code>uz_uz_3</code>; нативные замеры скорости, памяти и WER на Android сведены в Таблице 4а выше. *Whisper: размер FP16 <code>model.bin</code> на диске (в RAM int8); TinyASR: сжатый пакет + Silero VAD (~35,3 МБ сжатый / ~40,5 МБ расп. для <code>en-ru-uk</code>). Нормализация WER: NFKC, нижний регистр, <code>ё→е</code>, знаки препинания отброшены (ошибки включают замены, удаления и вставки).</p>
    <div class="quick-jumps"><span>Быстрый переход:</span> {jump_pills}</div>
  </header>
  <details class="summary-box">
    <summary>Полные сводные таблицы (ru20 — 19 вариантов, 11 языков INT8/INT4, 9 общих языков, HONOR 4а/4б)</summary>
    {sum_html}
  </details>
  <div class="controls">
    <button class="btn active" data-filter="all">Все 22 клипа</button>
    <button class="btn" data-filter="featured">Топ-9 показательных</button>
    <button class="btn" data-filter="err">Только строки с ошибками (WER &gt; 0)</button>
    <button class="btn active" id="toggle-diff" type="button">Подсветка ошибок</button>
    <span class="jump" id="count">Показано: 22 клипа</span>
  </div>
  <p class="diff-legend">Легенда diff: <mark class="d-sub">замена</mark> (наведите, чтобы увидеть эталон) · <mark class="d-ins">вставка</mark> · <del class="d-del">пропуск</del></p>
  <main id="cards">
    {''.join(cards_html)}
  </main>
  <footer>
    Аудиофрагменты: <a href="https://huggingface.co/datasets/google/fleurs">Google FLEURS (test)</a>, лицензия <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Исходные 16 кГц моно WAV перекодированы в 64 кбит/с моно MP3 для веб-воспроизведения. Данные проекта «Я слышу» (декабрь 2026). Страница работает без внешних скриптов и CDN.
  </footer>
</div>
<script>
const btns = document.querySelectorAll('.btn[data-filter]');
const cards = document.querySelectorAll('.card');
const cnt = document.getElementById('count');
btns.forEach(b => b.addEventListener('click', () => {{
  btns.forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  const f = b.dataset.filter;
  let shownCards = 0, shownErrRows = 0;
  cards.forEach(c => {{
    const rows = c.querySelectorAll('tbody tr');
    let visibleRows = 0;
    rows.forEach(r => {{
      const showRow = f !== 'err' || r.dataset.rowErr === '1';
      r.classList.toggle('hidden', !showRow);
      if (showRow) visibleRows++;
    }});
    const showCard = (f === 'all') || (f === 'featured' && c.dataset.featured === '1') || (f === 'err' && visibleRows > 0);
    c.classList.toggle('hidden', !showCard);
    if (showCard) {{
      shownCards++;
      shownErrRows += visibleRows;
    }}
  }});
  cnt.textContent = f === 'err'
    ? ('Показано: ' + shownCards + ' клипов, ' + shownErrRows + ' строк с ошибками')
    : ('Показано: ' + shownCards + ' клипов');
}}));
document.getElementById('toggle-diff').addEventListener('click', (e) => {{
  const off = document.body.classList.toggle('no-diff');
  e.currentTarget.classList.toggle('active', !off);
}});
</script>
</body>
</html>
'''
    out = DEMO / "index.html"
    out.write_text("\n".join(line.rstrip() for line in page.splitlines()) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size} bytes, {len(cards_data)} clips)")


if __name__ == "__main__":
    main()
