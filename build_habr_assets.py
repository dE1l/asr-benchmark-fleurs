#!/usr/bin/env python3
"""Deterministic aggregation, Markdown tables, and standalone SVG charts for the Habr ASR article.

Reads all existing JSON/JSONL evaluation artifacts across the repo, neighboring worktrees,
local archives, and marketing/habr/data/ (new hetz1 GigaAM v2 INT4 + faster-whisper runs).
Zero LLM tokens used.
"""
from __future__ import annotations

import html
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path

from PIL import Image

HABR = Path(__file__).resolve().parent
DATA = HABR / "data"
CHARTS = HABR / "charts"
NOV = DATA / "november"
SOL_V2_HONOR = DATA / "archive-metrics.json"
SOL_V2_ACCEL = DATA / "corpus-metrics.json"
CODEX_HONOR_10 = DATA / "honor-speech-results.json"
CODEX_INT4_DIR = DATA
CODEX_DIMQ1 = DATA / "dimq1-comparison.json"
HONOR_BENCH = DATA / "honor_ru20_bench.json"

LANG_NAMES = {
    "de": "немецкий",
    "en": "английский",
    "es": "испанский",
    "fr": "французский",
    "it": "итальянский",
    "kk": "казахский",
    "ky": "киргизский",
    "pl": "польский",
    "pt": "португальский",
    "ru": "русский",
    "uz": "узбекский",
}
LANG_PREFIX = {
    "de": "de_de",
    "en": "en_us",
    "es": "es_419",
    "fr": "fr_fr",
    "it": "it_it",
    "kk": "kk_kz",
    "ky": "ky_kg",
    "pl": "pl_pl",
    "pt": "pt_br",
    "ru": "ru_ru",
    "uz": "uz_uz",
}
COMMON_9 = ["ru", "it", "es", "de", "kk", "en", "fr", "pl", "pt"]
ALL_11 = ["ru", "it", "es", "de", "kk", "ky", "uz", "en", "fr", "pl", "pt"]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl_clips(path: Path) -> dict[str, dict]:
    clips = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if "clip" in obj:
            cid = obj["clip"].removesuffix(".wav")
            clips[cid] = {"hyp": obj["text"].strip(), "sec": obj.get("decode_ns", 0) / 1e9}
    return clips


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower().replace("ё", "е")
    s = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in s)
    return re.sub(r"\s+", " ", s).strip()


def norm_word_keep_inner(w: str) -> str:
    return unicodedata.normalize("NFKC", w).lower().replace("ё", "е")


def edit_distance(a, b) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def tokenize_with_punct(text: str) -> tuple[list[str], list[str]]:
    """Return (words, boundaries) where len(boundaries) == len(words) + 1.

    Word-internal apostrophes and hyphens stay inside the word, matching gigaam-v2-honor/README.md.
    Boundaries hold raw Unicode punctuation chars (stripped of whitespace).
    """
    text = unicodedata.normalize("NFKC", text)
    word_pat = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)
    words: list[str] = []
    bounds: list[str] = []
    pos = 0
    for m in word_pat.finditer(text):
        gap = text[pos:m.start()]
        pchars = "".join(c for c in gap if unicodedata.category(c)[0] == "P")
        bounds.append(pchars)
        words.append(norm_word_keep_inner(m.group(0)))
        pos = m.end()
    tail = text[pos:]
    bounds.append("".join(c for c in tail if unicodedata.category(c)[0] == "P"))
    return words, bounds


def align_words(ref: list[str], hyp: list[str]) -> list[tuple[int, int]]:
    """Return list of matching (ref_idx, hyp_idx) pairs using Levenshtein DP."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row = dp[i]
        prow = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            row[j] = min(prow[j] + 1, row[j - 1] + 1, prow[j - 1] + cost)
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] == hyp[j - 1]:
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def punct_counts(ref_text: str, hyp_text: str) -> tuple[int, int, int, int, int]:
    """Return (tp, fp, fn, aligned_boundaries, total_ref_boundaries)."""
    rw, rb = tokenize_with_punct(ref_text)
    hw, hb = tokenize_with_punct(hyp_text)
    pairs = align_words(rw, hw)
    checked_bounds: list[tuple[str, str]] = []
    # start boundary matches if first word matches
    if pairs and pairs[0] == (0, 0):
        checked_bounds.append((rb[0], hb[0]))
    # internal boundaries between adjacent matched word pairs
    for (ri1, hi1), (ri2, hi2) in zip(pairs, pairs[1:]):
        if ri2 == ri1 + 1 and hi2 == hi1 + 1:
            checked_bounds.append((rb[ri2], hb[hi2]))
    # end boundary matches if last word matches
    if pairs and pairs[-1] == (len(rw) - 1, len(hw) - 1):
        checked_bounds.append((rb[-1], hb[-1]))

    tp = fp = fn = 0
    for rp, hp in checked_bounds:
        # multiset comparison by raw Unicode punct char
        rset: dict[str, int] = {}
        hset: dict[str, int] = {}
        for c in rp:
            rset[c] = rset.get(c, 0) + 1
        for c in hp:
            hset[c] = hset.get(c, 0) + 1
        for c in set(rset) | set(hset):
            rc, hc = rset.get(c, 0), hset.get(c, 0)
            m = min(rc, hc)
            tp += m
            fp += max(0, hc - rc)
            fn += max(0, rc - hc)
    return tp, fp, fn, len(checked_bounds), len(rb)


def has_marks(text: str) -> bool:
    return bool(re.search(r"[.,?!;:。，、？！।؟،]", text))


def score_set(refs: dict[str, str], hyps: dict[str, str], clip_ids: list[str]) -> dict:
    w_err = w_tot = c_err = c_tot = 0
    tp = fp = fn = aligned = total_b = 0
    with_marks = en_trans = 0
    for cid in clip_ids:
        r = refs[cid]
        h = hyps[cid]
        rn = norm(r).split()
        hn = norm(h).split()
        w_err += edit_distance(rn, hn)
        w_tot += len(rn)
        rc = list(norm(r).replace(" ", ""))
        hc = list(norm(h).replace(" ", ""))
        c_err += edit_distance(rc, hc)
        c_tot += len(rc)
        a, b, c_, al, tb = punct_counts(r, h)
        tp += a
        fp += b
        fn += c_
        aligned += al
        total_b += tb
        if has_marks(h):
            with_marks += 1
        if len(h) > 0 and len(re.findall(r"[a-z]", h.lower())) > 0.3 * len(h):
            en_trans += 1
    denom = 2 * tp + fp + fn
    f1 = (2 * tp / denom) if denom else None
    return {
        "clips": len(clip_ids),
        "w_err": w_err,
        "w_tot": w_tot,
        "wer": 100.0 * w_err / w_tot if w_tot else None,
        "c_err": c_err,
        "c_tot": c_tot,
        "cer": 100.0 * c_err / c_tot if c_tot else None,
        "punct_f1": 100.0 * f1 if f1 is not None else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "aligned": aligned,
        "boundaries": total_b,
        "with_marks": with_marks,
        "en_trans": en_trans,
    }


def fmt_pct(x: float | None, digits: int = 1) -> str:
    if x is None:
        return "—"
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(str(x)).quantize(Decimal("1").scaleb(-digits), rounding=ROUND_HALF_UP)
    return str(q).replace(".", ",") + "%"


def fmt_num(x: float | None, digits: int = 2) -> str:
    if x is None:
        return "—"
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(str(x)).quantize(Decimal("1").scaleb(-digits), rounding=ROUND_HALF_UP)
    return str(q).replace(".", ",")


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def write_svg_hbar(path: Path, title: str, subtitle: str, items: list[tuple[str, float, str, str]], unit: str = "%", max_val: float | None = None):
    """Horizontal bar chart SVG. items = (label, value, color, note)."""
    w = 980
    pad_l, pad_r, pad_t, pad_b = 320, 175, 86, 48
    row_h = 34
    chart_h = len(items) * row_h
    h = pad_t + chart_h + pad_b
    plot_w = w - pad_l - pad_r
    mv = max_val if max_val is not None else max(v for _, v, _, _ in items) * 1.15
    step = 5 if mv <= 30 else (10 if mv <= 60 else 20)
    ticks = list(range(0, int(math.ceil(mv / step) * step) + 1, step))
    mv_eff = max(ticks[-1], mv)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#ffffff" stroke="#e5e7eb"/>',
        f'<text x="28" y="36" font-size="19" font-weight="700" fill="#111827">{esc(title)}</text>',
        f'<text x="28" y="58" font-size="12.5" fill="#4b5563">{esc(subtitle)}</text>',
    ]
    for t in ticks:
        x = pad_l + plot_w * (t / mv_eff)
        lines.append(f'<line x1="{x:.1f}" y1="{pad_t - 6}" x2="{x:.1f}" y2="{pad_t + chart_h}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{x:.1f}" y="{pad_t + chart_h + 20}" font-size="11" fill="#6b7280" text-anchor="middle">{t}{esc(unit)}</text>')

    for idx, (label, val, color, note) in enumerate(items):
        y = pad_t + idx * row_h
        bw = max(2.0, plot_w * (val / mv_eff))
        lines.append(f'<text x="{pad_l - 12}" y="{y + 20}" font-size="12.5" fill="#1f2937" text-anchor="end">{esc(label)}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y + 6}" width="{bw:.1f}" height="20" rx="4" fill="{color}"/>')
        txt = f"{val:.1f}%".replace(".", ",") + (f" {note}" if note else "")
        lines.append(f'<text x="{pad_l + bw + 8:.1f}" y="{y + 20}" font-size="12" font-weight="600" fill="#111827">{esc(txt)}</text>')

    lines.append(f'<text x="28" y="{h - 14}" font-size="10.5" fill="#9ca3af">Источник: «Я слышу» (FLEURS, дек 2026). *Whisper: FP16 model.bin на диске (в RAM int8); TinyASR: сжатый en-ru-uk + Silero VAD (40 МБ расп.).</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_svg_grouped_bars(
    path: Path,
    title: str,
    subtitle: str,
    cats: list[str],
    series: list[tuple[str, str, list[float]]],
    unit: str = "%",
    delta_base_idx: int = 0,
    delta_cmp_idx: int = -1,
    footer: str = "Δ = INT4 − INT8 на HONOR Pad 10 (п.п.). По 5 клипов FLEURS на язык (скрининг). Меньше — лучше.",
    annotations: list[tuple[int, str]] | None = None,
):
    w = 960
    pad_l, pad_r, pad_t, pad_b = 64, 32, 108, 76
    h = 470
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    mv = max(v for _, _, vals in series for v in vals) * 1.24
    step = 2 if mv <= 12 else (5 if mv <= 25 else 10)
    mv_eff = math.ceil(mv / step) * step

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#ffffff" stroke="#e5e7eb"/>',
        f'<text x="28" y="36" font-size="19" font-weight="700" fill="#111827">{esc(title)}</text>',
        f'<text x="28" y="58" font-size="12.5" fill="#4b5563">{esc(subtitle)}</text>',
    ]
    # legend
    lx = 28
    for name, color, _ in series:
        lines.append(f'<rect x="{lx}" y="72" width="12" height="12" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{lx + 18}" y="82" font-size="12" fill="#374151">{esc(name)}</text>')
        lx += 22 + len(name) * 7.2 + 26

    # grid
    t = 0
    while t <= mv_eff + 1e-6:
        y = pad_t + plot_h * (1 - t / mv_eff)
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" font-size="11" fill="#6b7280" text-anchor="end">{t}{esc(unit)}</text>')
        t += step

    gw = plot_w / len(cats)
    ns = len(series)
    bw = min(24.0, (gw - 22) / ns)
    gap_in = 4.0 if ns <= 2 else 2.0
    total_bw = bw * ns + (ns - 1) * gap_in
    top_ys: list[float] = []
    for ci, cat in enumerate(cats):
        gx = pad_l + ci * gw + (gw - total_bw) / 2
        bar_tops = []
        for si, (_, color, vals) in enumerate(series):
            v = vals[ci]
            bh = max(2.0, plot_h * (v / mv_eff))
            x = gx + si * (bw + gap_in)
            y = pad_t + plot_h - bh
            bar_tops.append(y)
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
        top_ys.append(min(bar_tops))
        lines.append(f'<text x="{pad_l + ci * gw + gw / 2:.1f}" y="{pad_t + plot_h + 20}" font-size="12" font-weight="600" fill="#1f2937" text-anchor="middle">{esc(cat)}</text>')
        # compact value delta label
        delta = series[delta_cmp_idx][2][ci] - series[delta_base_idx][2][ci]
        ds = f"{delta:+.1f}".replace(".", ",")
        dc = "#15803d" if delta <= 0 else "#b45309"
        if abs(delta) < 0.05:
            dc = "#6b7280"
            ds = "0,0"
        lines.append(f'<text x="{pad_l + ci * gw + gw / 2:.1f}" y="{pad_t + plot_h + 36}" font-size="10.5" font-weight="600" fill="{dc}" text-anchor="middle">Δ {ds}</text>')

    if annotations:
        for idx, (ci, label) in enumerate(annotations):
            cx = pad_l + ci * gw + gw / 2
            bar_top = top_ys[ci]
            box_w = max(112, len(label) * 6.5 + 18)
            box_h = 22
            if idx == 0:
                by = min(bar_top - 52, pad_t + 36)
                bx = max(pad_l + 4, min(pad_l + plot_w - box_w - 4, cx - box_w / 2))
            else:
                # Keep PL callout clearly above the neighboring PT bar
                by = pad_t + 4
                bx = max(pad_l + 4, min(pad_l + plot_w - box_w - 4, cx - box_w / 2 - 22))
            lines.append(f'<line x1="{cx:.1f}" y1="{bar_top - 3:.1f}" x2="{cx:.1f}" y2="{by + box_h:.1f}" stroke="#d97706" stroke-width="1.3" stroke-dasharray="3,2"/>')
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{box_w:.1f}" height="{box_h}" rx="6" fill="#fef3c7" stroke="#f59e0b" stroke-width="1"/>')
            lines.append(f'<text x="{bx + box_w / 2:.1f}" y="{by + 15:.1f}" font-size="10.5" font-weight="700" fill="#92400e" text-anchor="middle">{esc(label)}</text>')

    lines.append(f'<text x="28" y="{h - 14}" font-size="10.5" fill="#4b5563">{esc(footer)}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_svg_scatter(path: Path, points: list[dict]):
    w, h = 1040, 560
    pad_l, pad_r, pad_t, pad_b = 76, 56, 92, 74
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    xmin_l, xmax_l = math.log10(0.016), math.log10(1.35)
    ymin, ymax = 0.0, 26.0

    sx = lambda v: pad_l + plot_w * (math.log10(max(v, 0.016)) - xmin_l) / (xmax_l - xmin_l)
    sy = lambda v: pad_t + plot_h * (1 - (v - ymin) / (ymax - ymin))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#ffffff" stroke="#e5e7eb"/>',
        '<text x="28" y="36" font-size="19" font-weight="700" fill="#111827">HONOR Pad 10 (ru20): скорость (RTF, лог. шкала) vs точность (WER)</text>',
        '<text x="28" y="58" font-size="12.5" fill="#4b5563">HONOR SM7550, Android 16, 4 потока CPU; Gemma 4 — GPU, TinyASR — ARM64. Размер маркера соответствует размеру пакета условно.</text>',
    ]
    # legend row
    legend = [
        ("GigaAM (ORT / sherpa)", "#1d4ed8"),
        ("TinyASR (Rust, GPL-3.0)", "#059669"),
        ("zipformer-ru", "#64748b"),
        ("T-one (8 кГц)", "#ca8a04"),
        ("Whisper (sherpa INT8)", "#ea580c"),
        ("Nemotron 3.5 INT4", "#dc2626"),
        ("Gemma 4 (LiteRT GPU)", "#7c3aed"),
    ]
    lx = 28
    for ltxt, lcol in legend:
        lines.append(f'<circle cx="{lx + 6}" cy="76" r="5.5" fill="{lcol}"/>')
        lines.append(f'<text x="{lx + 15}" y="80" font-size="11.2" fill="#374151">{esc(ltxt)}</text>')
        lx += 20 + len(ltxt) * 6.0

    # X grid (log scale)
    for xv in [0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]:
        x = sx(xv)
        lines.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + plot_h}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        lbl = f"{xv:.2f}".rstrip("0").rstrip(".").replace(".", ",")
        lines.append(f'<text x="{x:.1f}" y="{pad_t + plot_h + 20}" font-size="11" fill="#6b7280" text-anchor="middle">{lbl}</text>')
    # Y grid
    for yv in [0, 5, 10, 15, 20, 25]:
        y = sy(yv)
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{pad_l - 10}" y="{y + 4:.1f}" font-size="11" fill="#6b7280" text-anchor="end">{yv}%</text>')

    # real-time wall at RTF = 1.0
    x1 = sx(1.0)
    lines.append(f'<rect x="{x1:.1f}" y="{pad_t}" width="{sx(1.35) - x1:.1f}" height="{plot_h}" fill="#fef2f2" opacity="0.75"/>')
    lines.append(f'<line x1="{x1:.1f}" y1="{pad_t}" x2="{x1:.1f}" y2="{pad_t + plot_h}" stroke="#dc2626" stroke-width="2" stroke-dasharray="6,4"/>')
    lines.append(f'<text x="{x1 - 6:.1f}" y="{pad_t + 16}" font-size="11" font-weight="600" fill="#dc2626" text-anchor="end">RTF = 1,0 (граница реалтайма)</text>')

    # sweet spot box (RTF <= 0.06, WER <= 7.5%)
    bx2, by1, by0 = sx(0.06), sy(7.5), sy(0.0)
    lines.append(f'<rect x="{pad_l + 4:.1f}" y="{by1:.1f}" width="{bx2 - pad_l - 4:.1f}" height="{by0 - by1:.1f}" rx="8" fill="#ecfdf5" fill-opacity="0.45" stroke="#10b981" stroke-dasharray="4,4"/>')
    lines.append(f'<text x="{pad_l + 12:.1f}" y="{by0 - 10:.1f}" font-size="10.5" font-weight="600" fill="#047857">RTF ≤ 0,06 и WER ≤ 7,5%</text>')

    lines.append(f'<text x="{pad_l + plot_w / 2:.1f}" y="{h - 26}" font-size="12.5" font-weight="600" fill="#374151" text-anchor="middle">RTF (время декодирования / длительность аудио, логарифмическая шкала; левее — быстрее)</text>')
    lines.append(f'<text transform="translate(22,{pad_t + plot_h / 2:.1f}) rotate(-90)" font-size="12.5" font-weight="600" fill="#374151" text-anchor="middle">WER на ru20 (ниже — точнее)</text>')

    for pt in points:
        cx, cy = sx(pt["rtf"]), sy(pt["wer"])
        r = pt.get("r", 8)
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{pt["color"]}" fill-opacity="0.88" stroke="#ffffff" stroke-width="2"/>')
    # Draw leader lines & labels after circles so text sits cleanly above dots
    for pt in points:
        cx, cy = sx(pt["rtf"]), sy(pt["wer"])
        dx, dy, anchor = pt.get("dx", 12), pt.get("dy", 4), pt.get("anchor", "start")
        tx, ty = cx + dx, cy + dy
        if math.hypot(dx, dy) > 22:
            if "lx" in pt and "ly" in pt:
                ex, ey = cx + pt["lx"], cy + pt["ly"]
            elif anchor == "end":
                ex, ey = tx + 4, ty - 3
            else:
                ex, ey = tx - 4, ty - 3
            lines.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="#9ca3af" stroke-width="1"/>')
        lines.append(f'<text x="{tx:.1f}" y="{ty:.1f}" font-size="11.5" font-weight="700" fill="#111827" text-anchor="{anchor}">{esc(pt["label"])}</text>')
        if pt.get("sub"):
            lines.append(f'<text x="{tx:.1f}" y="{ty + 13:.1f}" font-size="10" fill="#4b5563" text-anchor="{anchor}">{esc(pt["sub"])}</text>')

    lines.append(f'<text x="28" y="{h - 7}" font-size="10.5" fill="#4b5563">Google ASR (~62 МБ, 11,1% WER) не показан: измерялся только в реальном темпе (1,03×, без вычислительного RTF). Источник: honor_ru20_bench.json + comparison.json.</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_svg_int4_panel(path: Path, m8: dict, m4: dict):
    """3-panel bar comparison for GigaAM-Multilingual-v2 INT8 vs INT4 on HONOR Pad 10."""
    w, h = 960, 390
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#ffffff" stroke="#e5e7eb"/>',
        '<text x="28" y="36" font-size="19" font-weight="700" fill="#111827">GigaAM-Multilingual-v2: переквантизация INT8 → INT4 на HONOR Pad 10</text>',
        '<text x="28" y="58" font-size="12.5" fill="#4b5563">203 узла энкодера, MatMulNBits блок 32, accuracy_level=4 · контрольный WAV 42,8 с · CPU 4 потока</text>',
        '<rect x="28" y="72" width="12" height="12" rx="2" fill="#94a3b8"/>',
        '<text x="46" y="82" font-size="12" fill="#374151">INT8 (847 МБ расп., 720 МБ матрицы)</text>',
        '<rect x="340" y="72" width="12" height="12" rx="2" fill="#2563eb"/>',
        '<text x="358" y="82" font-size="12" fill="#374151">INT4 (578 МБ расп., 450 МБ матрицы, −37,5%)</text>',
    ]

    panels = [
        ("Холодный старт, сек", 14.0, [
            ("Готовность\nмодели", m8["cold"]["load_ms"] / 1000, m4["cold"]["load_ms"] / 1000, "с"),
            ("1-е слово\nв кадре", m8["cold"]["first_visible_ms"] / 1000, m4["cold"]["first_visible_ms"] / 1000, "с"),
            ("Итог после\nStop", m8["cold"]["after_stop_ms"] / 1000, m4["cold"]["after_stop_ms"] / 1000, "с"),
        ]),
        ("Прогретый RTF и P95", 1.2, [
            ("RTF\n(без пауз)", m8["fast"]["rtf"], m4["fast"]["rtf"], ""),
            ("P95 слова,\nсек", m8["warm"]["words"]["p95_ms"] / 1000, m4["warm"]["words"]["p95_ms"] / 1000, "с"),
            ("Итог Stop,\nсек", m8["warm"]["after_stop_ms"] / 1000, m4["warm"]["after_stop_ms"] / 1000, "с"),
        ]),
        ("Пиковый PSS, МиБ", 1400.0, [
            ("Холодный\nстарт", m8["cold"]["pss_kb"]["max"] / 1024, m4["cold"]["pss_kb"]["max"] / 1024, ""),
            ("Прогретый\nстарт", m8["warm"]["pss_kb"]["max"] / 1024, m4["warm"]["pss_kb"]["max"] / 1024, ""),
        ]),
    ]

    pw_each = 292
    gap = 14
    x0 = 28
    top_y = 114
    bar_h = 195

    for pi, (ptitle, vmax, bars) in enumerate(panels):
        px = x0 + pi * (pw_each + gap)
        lines.append(f'<rect x="{px}" y="{top_y}" width="{pw_each}" height="248" rx="8" fill="#f9fafb" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{px + pw_each / 2:.1f}" y="{top_y + 22}" font-size="13" font-weight="700" fill="#111827" text-anchor="middle">{esc(ptitle)}</text>')
        base_y = top_y + bar_h
        gw = (pw_each - 16) / len(bars)
        bw = 24
        b_gap = 6
        for bi, (lbl, v8, v4, u) in enumerate(bars):
            cx = px + 8 + bi * gw + gw / 2
            h8 = max(2, (bar_h - 52) * (v8 / vmax))
            h4 = max(2, (bar_h - 52) * (v4 / vmax))
            x8 = cx - b_gap / 2 - bw
            x4 = cx + b_gap / 2
            lines.append(f'<rect x="{x8:.1f}" y="{base_y - h8:.1f}" width="{bw}" height="{h8:.1f}" rx="3" fill="#94a3b8"/>')
            lines.append(f'<rect x="{x4:.1f}" y="{base_y - h4:.1f}" width="{bw}" height="{h4:.1f}" rx="3" fill="#2563eb"/>')
            fmt = (lambda x: f"{x:.0f}") if vmax > 100 else ((lambda x: f"{x:.2f}".replace(".", ",")) if vmax < 5 else (lambda x: f"{x:.1f}".replace(".", ",")))
            lines.append(f'<text x="{x8 + bw / 2 - 2:.1f}" y="{base_y - h8 - 6:.1f}" font-size="10" fill="#475569" text-anchor="middle">{fmt(v8)}{u}</text>')
            lines.append(f'<text x="{x4 + bw / 2 + 2:.1f}" y="{base_y - h4 - 6:.1f}" font-size="10" font-weight="700" fill="#1d4ed8" text-anchor="middle">{fmt(v4)}{u}</text>')
            for li, ln in enumerate(lbl.split("\n")):
                lines.append(f'<text x="{cx:.1f}" y="{base_y + 16 + li * 13}" font-size="11" fill="#374151" text-anchor="middle">{esc(ln)}</text>')
        if pi == 0:
            lines.append(f'<text x="{px + 238:.1f}" y="{top_y + 68}" font-size="12" font-weight="700" fill="#15803d" text-anchor="middle">−4,3×</text>')

    lines.append(f'<text x="28" y="{h - 10}" font-size="10.5" fill="#9ca3af">Источник: metrics-int8-1.json и metrics-int4-1.json (2026-12-18). Очередь после Stop: 9,84 с (INT8) vs 2,20 с (INT4); один запуск на режим.</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")



def write_svg_size_and_ram(path: Path, rows: list[tuple[str, float, str, float, str, str]]):
    """06: Paired horizontal bars — disk size (MB) vs observed peak PSS (MiB) on HONOR Pad 10.
    rows = (label, disk_mb, disk_lbl, pss_mib, pss_lbl, color) sorted by pss ascending.
    """
    w = 980
    row_h = 30
    pad_t, pad_b = 104, 54
    h = pad_t + len(rows) * row_h + pad_b
    label_x = 228
    left_x, left_w = 242, 315
    right_x, right_w = 602, 315
    max_disk = 3900.0
    max_pss = 2400.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#ffffff" stroke="#e5e7eb"/>',
        '<text x="28" y="36" font-size="19" font-weight="700" fill="#111827">Цена на устройстве: размер на диске vs память (PSS) на HONOR Pad 10</text>',
        '<text x="28" y="58" font-size="12.5" fill="#4b5563">14 уникальных конфигураций на ru20 (сортировка по наблюдаемому PSS; меньше — легче для телефона)</text>',

        # Column titles + ratio badges
        f'<text x="{left_x}" y="86" font-size="12.5" font-weight="700" fill="#111827">Размер пакета (МБ, 10⁶ Б)</text>',
        f'<rect x="{left_x + 178}" y="71" width="136" height="20" rx="10" fill="#f3e8ff" stroke="#d8b4fe"/>',
        f'<text x="{left_x + 246}" y="85" font-size="10.5" font-weight="700" fill="#6b21a8" text-anchor="middle">126× (29 МБ vs 3,66 ГБ)</text>',

        f'<text x="{right_x}" y="86" font-size="12.5" font-weight="700" fill="#111827">Макс. набл. PSS (МиБ)</text>',
        f'<rect x="{right_x + 162}" y="71" width="144" height="20" rx="10" fill="#ffedd5" stroke="#fdba74"/>',
        f'<text x="{right_x + 234}" y="85" font-size="10.5" font-weight="700" fill="#9a3412" text-anchor="middle">42× (52 vs 2 181 МиБ)</text>',
    ]

    # Grid lines
    for tick in [0, 1000, 2000, 3000]:
        gx = left_x + left_w * (tick / max_disk)
        lines.append(f'<line x1="{gx:.1f}" y1="{pad_t - 6}" x2="{gx:.1f}" y2="{pad_t + len(rows) * row_h}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        lbl = f"{tick}" if tick < 1000 else f"{tick // 1000} ГБ"
        lines.append(f'<text x="{gx:.1f}" y="{pad_t + len(rows) * row_h + 16}" font-size="10.5" fill="#6b7280" text-anchor="middle">{lbl}</text>')
    for tick in [0, 500, 1000, 1500, 2000]:
        gx = right_x + right_w * (tick / max_pss)
        lines.append(f'<line x1="{gx:.1f}" y1="{pad_t - 6}" x2="{gx:.1f}" y2="{pad_t + len(rows) * row_h}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{gx:.1f}" y="{pad_t + len(rows) * row_h + 16}" font-size="10.5" fill="#6b7280" text-anchor="middle">{tick}</text>')

    for i, (label, dval, dlbl, pval, plbl, color) in enumerate(rows):
        y = pad_t + i * row_h
        if i % 2 == 0:
            lines.append(f'<rect x="20" y="{y + 1}" width="{w - 40}" height="{row_h - 2}" rx="4" fill="#f9fafb"/>')
        lines.append(f'<text x="{label_x}" y="{y + 19}" font-size="12" fill="#1f2937" text-anchor="end">{esc(label)}</text>')
        dw = max(3.0, left_w * (dval / max_disk))
        pw = max(3.0, right_w * (pval / max_pss))
        lines.append(f'<rect x="{left_x}" y="{y + 6}" width="{dw:.1f}" height="17" rx="3.5" fill="{color}" fill-opacity="0.72"/>')
        # Put disk value outside bar unless bar is very wide
        if dw > 245:
            lines.append(f'<text x="{left_x + dw - 6:.1f}" y="{y + 19}" font-size="10.5" font-weight="700" fill="#ffffff" text-anchor="end">{esc(dlbl)}</text>')
        else:
            lines.append(f'<text x="{left_x + dw + 6:.1f}" y="{y + 19}" font-size="10.5" font-weight="600" fill="#374151">{esc(dlbl)}</text>')

        lines.append(f'<rect x="{right_x}" y="{y + 6}" width="{pw:.1f}" height="17" rx="3.5" fill="{color}"/>')
        if pw > 245:
            lines.append(f'<text x="{right_x + pw - 6:.1f}" y="{y + 19}" font-size="10.5" font-weight="700" fill="#ffffff" text-anchor="end">{esc(plbl)}</text>')
        else:
            lines.append(f'<text x="{right_x + pw + 6:.1f}" y="{y + 19}" font-size="10.5" font-weight="600" fill="#111827">{esc(plbl)}</text>')

    lines.append(f'<text x="28" y="{h - 14}" font-size="10.5" fill="#6b7280">*TinyASR: 35,3 МБ сжат. / 40,5 МБ расп. с Silero VAD (GPL-3.0). *Gemma 4 (GPU): PSS процесса может не отражать всю память OpenCL-драйвера и ускорителя.</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_svg_first_text_timeline(path: Path, items: list[tuple[str, float, str, str]]):
    """07: Horizontal lollipop timeline — median time to first visible text in paced stream on HONOR."""
    w = 960
    pad_l, pad_r, pad_t, pad_b = 266, 76, 86, 58
    plot_w = w - pad_l - pad_r
    row_h = 30
    h = pad_t + len(items) * row_h + pad_b
    max_v = max((v for _, v, _, _ in items), default=2.0)
    if max_v <= 2.8:
        vmax = 3.0
        ticks = [i * 0.5 for i in range(0, 7)]
    else:
        vmax = float(math.ceil(max_v + 0.5))
        ticks = [float(i) for i in range(0, int(vmax) + 1)]

    sx = lambda v: pad_l + plot_w * (v / vmax)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#ffffff" stroke="#e5e7eb"/>',
        '<text x="28" y="36" font-size="19" font-weight="700" fill="#111827">Через сколько секунд появляется первое слово в потоке</text>',
        '<text x="28" y="58" font-size="12.5" fill="#4b5563">HONOR Pad 10, подача аудио в реальном темпе (paced), медиана по 3 WAV (ru_ru_9, ru_ru_1, ru_ru_13)</text>',
    ]

    for t in ticks:
        x = sx(t)
        tick_lbl = f"{int(t)} с" if float(t).is_integer() else f"{fmt_num(t, 1)} с"
        lines.append(f'<line x1="{x:.1f}" y1="{pad_t - 6}" x2="{x:.1f}" y2="{pad_t + len(items) * row_h}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{x:.1f}" y="{pad_t + len(items) * row_h + 18}" font-size="11" fill="#6b7280" text-anchor="middle">{esc(tick_lbl)}</text>')

    for i, (label, val, color, note) in enumerate(items):
        cy = pad_t + i * row_h + 15
        cx = sx(val)
        lines.append(f'<text x="{pad_l - 14}" y="{cy + 4}" font-size="12" fill="#1f2937" text-anchor="end">{esc(label)}</text>')
        lines.append(f'<line x1="{pad_l}" y1="{cy}" x2="{cx:.1f}" y2="{cy}" stroke="{color}" stroke-width="4" stroke-linecap="round"/>')
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy}" r="7" fill="{color}" stroke="#ffffff" stroke-width="2"/>')
        val_txt = fmt_num(val, 2) + " с"
        lines.append(f'<text x="{cx + 13:.1f}" y="{cy + 4}" font-size="12" font-weight="700" fill="#111827">{esc(val_txt)}</text>')
        if note:
            lines.append(f'<text x="{cx + 66:.1f}" y="{cy + 4}" font-size="10.5" fill="#6b7280">{esc(note)}</text>')

    lines.append(f'<text x="28" y="{h - 14}" font-size="10.5" fill="#6b7280">Источник: honor_ru20_bench.json и comparison.json. Левее — быстрее первый отклик (у TinyASR — Event::Partial; фиксация фразы Commit идёт на паузе).</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def approx_text_px(s: str, font_size: float, bold: bool = False) -> float:
    width = 0.0
    for ch in s:
        if ch in "ilI1.,:;'!|· ":
            width += 0.34
        elif ch in "mwMWШЩЖЮФшщжюф":
            width += 0.86
        elif ch.isupper():
            width += 0.68
        elif ch in "−→✓":
            width += 0.72
        else:
            width += 0.56
    return width * font_size * (1.07 if bold else 1.0)


def write_svg_real_errors_visual(path: Path):
    """08: Compact 2x2 visual card of 4 real error categories (short before -> after pills, zero walls of text)."""
    w, h = 960, 456
    cards = [
        (
            "#7c3aed", "#faf5ff",
            "1. Тихая ложь LLM",
            "текст гладкий, но факт сломан",
            [
                ("где-то ещё", [("в соматических клетках", "#fee2e2", "#991b1b", False)], "Gemma 4 E4B (HONOR / hetz1) · ru_ru_14"),
                ("53-летний", [("33-летний", "#fee2e2", "#991b1b", False)], "Gemma 4 E4B (HONOR / hetz1) · ru_ru_19"),
                ("Мадагаскар…", [("Madagascar… (EN)", "#fee2e2", "#991b1b", False)], "Gemma 4 E4B без языка · ru_ru_1"),
            ],
        ),
        (
            "#ea580c", "#fff7ed",
            "2. Акустические ослышки",
            "сразу режет глаз — легко поймать",
            [
                ("и Млечный Путь", [("им личный путь", "#fee2e2", "#991b1b", False)], "TinyASR (HONOR / hetz1) · ru_ru_17"),
                ("как мутации", [("коммутации", "#fee2e2", "#991b1b", False)], "Whisper turbo / zipformer · ru_ru_14"),
                ("через комаров", [("через комморок", "#fee2e2", "#991b1b", False)], "Whisper small · ru_ru_12"),
            ],
        ),
        (
            "#2563eb", "#eff6ff",
            "3. Бренды и латиница",
            "точно взяла только Gemma 4 E4B",
            [
                ("ASUS Eee PC", [("ASUS EI PC", "#fef3c7", "#92400e", False), ("АСУСИПси", "#fee2e2", "#991b1b", False)], "GigaAM-v4 · Nemotron · ru_ru_11"),
                ("Wild Card", [("WorldCard", "#fef3c7", "#92400e", False), ("вилл-карт", "#fef3c7", "#92400e", False)], "GigaAM-v4 · TinyASR · ru_ru_13"),
                ("set_context", [("Wild Card ✓", "#dcfce7", "#166534", False)], "подсказка терминов в TinyASR · ru_ru_13"),
            ],
        ),
        (
            "#dc2626", "#fef2f2",
            "4. Потеря цифр и «ложный» WER",
            "пропажа факта vs форма записи",
            [
                ("nel marzo 2017", [("2017", "#fee2e2", "#991b1b", True)], "ML-v2 INT4 (HONOR / Linux) · it_it_1"),
                ("(Оравек, 2002)", [("отрезано", "#fee2e2", "#991b1b", False)], "Gemma 4 E4B (HONOR; hetz1 → 2022) · ru_ru_7"),
                ("53-летний", [("Пятидесятитрёхлетний", "#fef3c7", "#92400e", False)], "GigaAM-v3/v4 (смысл полностью цел) · ru_ru_19"),
            ],
        ),
    ]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#ffffff" stroke="#e5e7eb"/>',
        '<text x="24" y="34" font-size="19" font-weight="700" fill="#111827">Четыре типа реальных ошибок: сказано → распознано</text>',
        '<text x="24" y="55" font-size="12" fill="#4b5563">Короткие пары из замеров на HONOR Pad 10 и hetz1 (полные цитаты, аудио и diff — в тексте и демо)</text>',
    ]

    cw, ch = 448, 174
    xs = [24, 24 + cw + 16]
    ys = [70, 70 + ch + 14]

    for idx, (accent, bg, title, sub, rows) in enumerate(cards):
        x, y = xs[idx % 2], ys[idx // 2]
        lines.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{ch}" rx="12" fill="{bg}" stroke="#e5e7eb"/>')
        lines.append(f'<rect x="{x + 12}" y="{y}" width="{cw - 24}" height="4" rx="2" fill="{accent}"/>')
        lines.append(f'<text x="{x + 16}" y="{y + 25}" font-size="13.5" font-weight="700" fill="#0f172a">{esc(title)}</text>')
        lines.append(f'<text x="{x + cw - 16}" y="{y + 24}" font-size="10.5" fill="#64748b" text-anchor="end">{esc(sub)}</text>')
        lines.append(f'<line x1="{x + 16}" y1="{y + 34}" x2="{x + cw - 16}" y2="{y + 34}" stroke="#d1d5db" stroke-dasharray="3,2"/>')

        for ri, (src, pills, tag) in enumerate(rows):
            ry = y + 58 + ri * 40
            px = x + 16
            lines.append(f'<text x="{px}" y="{ry}" font-size="12.5" font-weight="500" fill="#374151">{esc(src)}</text>')
            px += approx_text_px(src, 12.5, bold=False) + 8
            lines.append(f'<text x="{px:.1f}" y="{ry}" font-size="12.5" font-weight="700" fill="#9ca3af">→</text>')
            px += 18
            for ptxt, pbg, pfg, strike in pills:
                pw = max(48.0, approx_text_px(ptxt, 11.5, bold=True) + 18)
                lines.append(f'<rect x="{px:.1f}" y="{ry - 16}" width="{pw:.1f}" height="22" rx="6" fill="{pbg}" stroke="{pfg}" stroke-opacity="0.28" stroke-width="1"/>')
                deco = ' text-decoration="line-through"' if strike else ""
                label = f"−{ptxt}" if strike else ptxt
                if strike:
                    lines.append(
                        f'<text x="{px + pw / 2:.1f}" y="{ry - 1}" font-size="11.5" font-weight="700" fill="{pfg}" text-anchor="middle">'
                        f'<tspan>− </tspan><tspan{deco}>{esc(ptxt)}</tspan></text>'
                    )
                else:
                    lines.append(f'<text x="{px + pw / 2:.1f}" y="{ry - 1}" font-size="11.5" font-weight="700" fill="{pfg}" text-anchor="middle">{esc(label)}</text>')
                px += pw + 8
            lines.append(f'<text x="{x + 16}" y="{ry + 14}" font-size="9.8" fill="#6b7280">{esc(tag)}</text>')

    lines.append(f'<text x="24" y="{h - 12}" font-size="10" fill="#6b7280">Цвета: красный — искажение смысла или потеря данных, жёлтый — сбой формы/транслит, зелёный — сработала подсказка терминов.</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_svg_error_risk_matrix(path: Path):
    """11: Compact 6x5 risk matrix showing what failure modes to expect from each ASR family."""
    w, h = 960, 396
    cols = ["Ослышки", "Тихая ложь", "Бренды / EN", "Числа и концовки", "Сбой языка"]
    # level: 'ok' | 'mid' | 'bad'
    rows = [
        ("GigaAM-v3 / v4", [("редко", "ok"), ("нет", "ok"), ("ошибки EN", "mid"), ("словами", "mid"), ("нет", "ok")]),
        ("GigaAM-ML-v2 INT4", [("редко", "ok"), ("нет", "ok"), ("транслит", "mid"), ("−2017 (IT)", "bad"), ("нет", "ok")]),
        ("TinyASR (GPL-3.0)", [("есть", "mid"), ("нет", "ok"), ("set_context ✓", "mid"), ("ок", "ok"), ("→ uk без яз.", "bad")]),
        ("Gemma 4 E4B (LLM)", [("редко", "ok"), ("подмена!", "bad"), ("лучшая ✓", "ok"), ("сдвиг / срез", "bad"), ("→ EN / hi", "bad")]),
        ("Whisper small / turbo", [("есть", "mid"), ("галлюц. (base)", "bad"), ("микс", "mid"), ("обрыв >30 с", "bad"), ("редко", "ok")]),
        ("Nemotron / zipformer", [("частые", "bad"), ("нет", "ok"), ("транслит", "mid"), ("словами", "mid"), ("multi-8 → vi", "bad")]),
    ]
    palette = {
        "ok": ("#dcfce7", "#166534"),
        "mid": ("#fef9c3", "#854d0e"),
        "bad": ("#fee2e2", "#991b1b"),
    }

    pad_l, pad_r, pad_t = 216, 28, 122
    cw = (w - pad_l - pad_r) / len(cols)
    ch = 35
    gap_y = 5

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#ffffff" stroke="#e5e7eb"/>',
        '<text x="28" y="34" font-size="19" font-weight="700" fill="#111827">Каких ошибок ждать от каждого семейства</text>',
        '<text x="28" y="55" font-size="12" fill="#4b5563">Сводка типичных рисков по тестам FLEURS (ru20, 11/22 языков) и живым диктовкам</text>',
        '<rect x="28" y="69" width="13" height="12" rx="2" fill="#dcfce7" stroke="#86efac"/>',
        '<text x="46" y="79" font-size="11" fill="#374151">низкий риск / хорошо</text>',
        '<rect x="190" y="69" width="13" height="12" rx="2" fill="#fef9c3" stroke="#fde047"/>',
        '<text x="208" y="79" font-size="11" fill="#374151">сбой формы / видно глазами</text>',
        '<rect x="386" y="69" width="13" height="12" rx="2" fill="#fee2e2" stroke="#fca5a5"/>',
        '<text x="404" y="79" font-size="11" fill="#374151">риск потери смысла / данных</text>',
    ]

    for ci, cname in enumerate(cols):
        cx = pad_l + ci * cw + cw / 2
        lines.append(f'<text x="{cx:.1f}" y="{pad_t - 12}" font-size="11.5" font-weight="700" fill="#1f2937" text-anchor="middle">{esc(cname)}</text>')

    for ri, (label, cells) in enumerate(rows):
        ry = pad_t + ri * (ch + gap_y)
        lines.append(f'<text x="{pad_l - 14}" y="{ry + 22}" font-size="12.5" font-weight="600" fill="#1f2937" text-anchor="end">{esc(label)}</text>')
        for ci, (txt, lvl) in enumerate(cells):
            rx = pad_l + ci * cw + 3
            bg, fg = palette[lvl]
            lines.append(f'<rect x="{rx:.1f}" y="{ry}" width="{cw - 6:.1f}" height="{ch}" rx="6" fill="{bg}"/>')
            lines.append(f'<text x="{rx + (cw - 6) / 2:.1f}" y="{ry + 22}" font-size="11.5" font-weight="700" fill="{fg}" text-anchor="middle">{esc(txt)}</text>')

    lines.append(f'<text x="28" y="{h - 14}" font-size="10" fill="#6b7280">Примечание: у Whisper обрыв >30 с наблюдался без внешнего VAD и нарезки на окна; у Gemma 4 перевод → EN/hi исчезает при явном указании языка в промпте.</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_svg_multilingual_heatmap(
    path: Path,
    langs: list[tuple[str, str]],
    cols: list[str],
    matrix: list[list[float | None]],
):
    """09: Heatmap of WER across 9 overlapping FLEURS languages x 5 engines."""
    w, h = 960, 446
    pad_l, pad_t = 186, 128
    cw = (w - pad_l - 34) / len(cols)
    ch = 29

    def cell_style(v: float | None) -> tuple[str, str]:
        if v is None:
            return "#f3f4f6", "#9ca3af"
        if v <= 4.0:
            return "#dcfce7", "#166534"
        if v <= 8.0:
            return "#fef9c3", "#854d0e"
        if v <= 15.0:
            return "#ffedd5", "#9a3412"
        return "#fee2e2", "#991b1b"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#ffffff" stroke="#e5e7eb"/>',
        '<text x="28" y="36" font-size="19" font-weight="700" fill="#111827">WER на 9 общих языках FLEURS (скрининг, по 5 клипов)</text>',
        '<text x="28" y="58" font-size="12.5" fill="#4b5563">Зелёный — лучше, красный — хуже; лучший результат в каждой строке отмечен точкой и жирным шрифтом</text>',

        # Color scale legend
        '<rect x="28" y="72" width="14" height="12" rx="2" fill="#dcfce7" stroke="#86efac"/>',
        '<text x="47" y="82" font-size="11" fill="#374151">≤ 4%</text>',
        '<rect x="92" y="72" width="14" height="12" rx="2" fill="#fef9c3" stroke="#fde047"/>',
        '<text x="111" y="82" font-size="11" fill="#374151">4,1–8%</text>',
        '<rect x="168" y="72" width="14" height="12" rx="2" fill="#ffedd5" stroke="#fdba74"/>',
        '<text x="187" y="82" font-size="11" fill="#374151">8,1–15%</text>',
        '<rect x="252" y="72" width="14" height="12" rx="2" fill="#fee2e2" stroke="#fca5a5"/>',
        '<text x="271" y="82" font-size="11" fill="#374151">> 15%</text>',
        '<rect x="328" y="72" width="14" height="12" rx="2" fill="#f3f4f6" stroke="#d1d5db"/>',
        '<text x="347" y="82" font-size="11" fill="#374151">нет модели / языка</text>',
    ]

    for ci, cname in enumerate(cols):
        cx = pad_l + ci * cw + cw / 2
        parts = cname.split("\n")
        for li, part in enumerate(parts):
            lines.append(f'<text x="{cx:.1f}" y="{pad_t - 22 + li * 13}" font-size="11.5" font-weight="700" fill="#1f2937" text-anchor="middle">{esc(part)}</text>')

    for ri, ((code, lname), row_vals) in enumerate(zip(langs, matrix)):
        ry = pad_t + ri * (ch + 3)
        lines.append(f'<text x="{pad_l - 14}" y="{ry + 19}" font-size="12.5" font-weight="600" fill="#1f2937" text-anchor="end">{esc(lname)} ({code})</text>')
        valid = [v for v in row_vals if v is not None]
        best = min(valid) if valid else None
        for ci, v in enumerate(row_vals):
            rx = pad_l + ci * cw + 2
            bg, fg = cell_style(v)
            is_best = best is not None and v is not None and abs(v - best) < 0.05
            stroke = f'stroke="{fg}" stroke-width="1.5"' if is_best else 'stroke="#ffffff" stroke-width="1"'
            lines.append(f'<rect x="{rx:.1f}" y="{ry}" width="{cw - 4:.1f}" height="{ch}" rx="5" fill="{bg}" {stroke}/>')
            if v is None:
                txt = "—"
            else:
                txt = fmt_pct(v)
                if code == "ru" and ci == 2:
                    txt += "*"
            fw = "700" if is_best else "500"
            lines.append(f'<text x="{rx + (cw - 4) / 2:.1f}" y="{ry + 19}" font-size="12" font-weight="{fw}" fill="{fg}" text-anchor="middle">{esc(txt)}</text>')
            if is_best:
                lines.append(f'<circle cx="{rx + 12:.1f}" cy="{ry + ch / 2:.1f}" r="3" fill="{fg}"/>')

    lines.append(f'<text x="28" y="{h - 14}" font-size="10" fill="#6b7280">*Gemma 4 E4B (ru): 19,3% из-за перевода ru_ru_1 на EN; с языком на ru20 — 5,4% (H) / 6,4% (L). На 22 языках: 9 &lt;10% WER + ko 7,9% CER.</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_svg_decision_flowchart(path: Path):
    """10: Bookmarkable 10-second decision guide for Android offline ASR (late 2026)."""
    w, h = 1000, 500
    cards = [
        ("#1d4ed8", "#eff6ff", "Русский или RU + EN", "новый проект, с чего начать тест", "GigaAM-v4 e2e", "253 МБ · 3,9% RU / 4,8% EN · 20× RT", "MIT; в тесте файловый ONNX (умеет и в поток)"),
        ("#2563eb", "#eff6ff", "Только русский", "готовый sherpa-onnx, меньше RAM", "GigaAM-v3 e2e", "226 МБ · 4,1% WER · 404 МиБ RAM", "F1 пункт. 91,6%; проверять на своих записях"),
        ("#0284c7", "#f0f9ff", "Русский + СНГ (kk/ky/uz)", "поток со знаками, 21 язык", "GigaAM-ML-v2 INT4", "578 МБ · 7,4% (11 яз.) · 160 мс", "Экономит ~224 МиБ vs INT8; следить за цифрами"),
        ("#059669", "#ecfdf5", "GPL-3.0, минимум веса", "мало RAM и слабый CPU", "TinyASR (движок Telegram)", "35 МБ* · 52 МиБ RAM · 44× RT", "Задавать язык явно; 6,7–6,9% WER на RU"),
        ("#7c3aed", "#faf5ff", "Уже есть LLM (20+ языков)", "или критичны IT-термины", "Gemma 4 E4B (LiteRT GPU)", "3,66 ГБ · 5,4% RU · F1 92,3%", "Обязательно указывать язык в промпте!"),
        ("#ea580c", "#fff7ed", "До ~100 языков без LLM", "офлайн и приличная точность", "Whisper large-v3-turbo", "1,04 ГБ · 4,9% RU · RTF 0,84", "2 181 МиБ PSS; проверять нарезку >30 с"),
    ]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#ffffff" stroke="#e5e7eb"/>',
        '<text x="28" y="36" font-size="19" font-weight="700" fill="#111827">Какой офлайн-ASR выбрать для Android в конце 2026 года</text>',
        '<text x="28" y="58" font-size="12.5" fill="#4b5563">Шпаргалка по замерам на HONOR Pad 10 (Snapdragon SM7550, Android 16, 4 потока CPU; Gemma 4 — GPU+AudioCPU)</text>',

        # Root question box
        '<rect x="330" y="76" width="340" height="42" rx="21" fill="#0f172a"/>',
        '<text x="500" y="102" font-size="13.5" font-weight="700" fill="#ffffff" text-anchor="middle">Что главное для вашего приложения?</text>',

        # Connector spine down from root to row 1
        '<line x1="500" y1="118" x2="500" y2="140" stroke="#94a3b8" stroke-width="2"/>',
        '<line x1="178" y1="140" x2="822" y2="140" stroke="#94a3b8" stroke-width="2"/>',
        '<line x1="178" y1="140" x2="178" y2="158" stroke="#94a3b8" stroke-width="2"/>',
        '<line x1="500" y1="140" x2="500" y2="158" stroke="#94a3b8" stroke-width="2"/>',
        '<line x1="822" y1="140" x2="822" y2="158" stroke="#94a3b8" stroke-width="2"/>',
    ]

    cw, ch = 296, 138
    xs = [30, 352, 674]
    ys = [158, 318]
    for idx, (accent, bg, qtitle, qsub, pick, stats, note) in enumerate(cards):
        col = idx % 3
        row = idx // 3
        x, y = xs[col], ys[row]
        lines.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{ch}" rx="12" fill="{bg}" stroke="{accent}" stroke-width="1.5"/>')
        lines.append(f'<rect x="{x + 12}" y="{y}" width="{cw - 24}" height="4" rx="2" fill="{accent}"/>')
        lines.append(f'<text x="{x + 16}" y="{y + 28}" font-size="13.5" font-weight="700" fill="#0f172a">{esc(qtitle)}</text>')
        lines.append(f'<text x="{x + 16}" y="{y + 45}" font-size="10.8" fill="#64748b">{esc(qsub)}</text>')
        lines.append(f'<line x1="{x + 16}" y1="{y + 56}" x2="{x + cw - 16}" y2="{y + 56}" stroke="#cbd5e1" stroke-dasharray="3,2"/>')
        lines.append(f'<text x="{x + 16}" y="{y + 78}" font-size="13.5" font-weight="700" fill="{accent}">→ {esc(pick)}</text>')
        lines.append(f'<text x="{x + 16}" y="{y + 100}" font-size="11.2" font-weight="600" fill="#1f2937">{esc(stats)}</text>')
        lines.append(f'<text x="{x + 16}" y="{y + 120}" font-size="10.2" fill="#4b5563">{esc(note)}</text>')

    lines.append(f'<text x="28" y="{h - 14}" font-size="10.5" fill="#6b7280">*TinyASR: ~35,3 МБ сжат. / ~40,5 МБ расп. с Silero VAD (лицензия GPL-3.0-or-later на код и веса). Замеры на чистой начитанной речи FLEURS (ru20: 389 слов).</text>')
    lines.append('</svg>')
    path.write_text("\n".join(lines), encoding="utf-8")


def render_svg_to_png(svg_path: Path, png_path: Path, width: int, height: int):
    """Rasterize SVG to 2x PNG via headless Google Chrome and crop cleanly with Pillow."""
    chrome = os.environ.get("CHROME") or shutil.which("google-chrome") or shutil.which("chromium")
    if chrome is None:
        chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    svg_markup = svg_path.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        html_path = Path(tmp) / "chart.html"
        raw_png = Path(tmp) / "raw.png"
        html_path.write_text(
            f'<!doctype html><html><head><meta charset="utf-8">'
            f'<style>html,body{{margin:0;padding:0;background:transparent;overflow:hidden;}}'
            f'svg{{display:block;width:{width}px;height:{height}px;}}</style></head>'
            f'<body>{svg_markup}</body></html>',
            encoding="utf-8",
        )
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--default-background-color=00000000",
            "--force-device-scale-factor=2",
            f"--window-size={width},{height + 160}",
            f"--screenshot={raw_png}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        im = Image.open(raw_png).convert("RGBA")
        cropped = im.crop((0, 0, width * 2, height * 2))
        cropped.save(png_path, format="PNG", optimize=True)


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)

    # Load refs
    refs_nov_110 = load_json(NOV / "fleurs_refs.json")
    refs_ru20_raw = load_json(NOV / "ru20" / "fleurs_ru20_refs.json")
    ru20_ids = sorted(refs_ru20_raw.keys(), key=lambda s: int(s.rsplit("_", 1)[1]))
    ru20_refs = {k: refs_ru20_raw[k]["ref"] for k in ru20_ids}

    # Load HONOR 10 Dec 55 warm clips (gives exact refs + hyps for all 11 langs including ky, uz)
    h10_raw = load_json(CODEX_HONOR_10)
    h10_warm = {row["clip"]: row for row in h10_raw if row["phase"] == "warm"}
    assert len(h10_warm) == 55, len(h10_warm)
    refs_55 = {k: v["ref"] for k, v in h10_warm.items()}
    v2_honor_55 = {k: v["hyp"] for k, v in h10_warm.items()}

    # Load INT8 Linux & INT4 Linux 55-clip corpus
    v2_int8_55 = {k: v["hyp"] for k, v in load_jsonl_clips(DATA / "host-corpus-results.jsonl").items()}
    v2_int4_55 = {k: v["hyp"] for k, v in load_jsonl_clips(DATA / "gigaam_v2_int4_corpus55.jsonl").items()}
    assert set(v2_int8_55) == set(refs_55) and set(v2_int4_55) == set(refs_55)

    # Load ru20 models
    loc20 = load_json(NOV / "ru20" / "ru20_local.json")
    ml_all = load_json(NOV / "gigaam_ml_hetz1.json")
    g4_ru20 = load_json(NOV / "ru20" / "ru_e4b.json")
    g2_ru20 = load_json(NOV / "ru20" / "ru_e2b.json")
    sys_ru20 = load_json(NOV / "ru20" / "system_honor_ru20.json")
    dim = load_json(CODEX_DIMQ1)
    hb = load_json(HONOR_BENCH) if HONOR_BENCH.exists() else None
    v2_int4_ru20 = {k: v["hyp"] for k, v in load_jsonl_clips(DATA / "gigaam_v2_int4_ru20.jsonl").items()}
    whisper_ru20 = load_json(DATA / "whisper_ru20.json") if (DATA / "whisper_ru20.json").exists() else {}
    v4_data = load_json(DATA / "gigaam_v4_ru20.json") if (DATA / "gigaam_v4_ru20.json").exists() else None
    tiny_path = DATA / "tinyasr_eval.json"
    tiny_data = load_json(tiny_path) if tiny_path.exists() else None
    tone_hetz = load_json(DATA / "tone_ru20_hetz1.json") if (DATA / "tone_ru20_hetz1.json").exists() else None

    ru20_models: list[tuple[str, dict[str, str], str]] = [
        ("GigaAM-v3 e2e (INT8)", {k: v["hyp"] for k, v in loc20["gigaam-v3"].items()}, "hetz1 CPU, sherpa-onnx"),
        ("GigaAM-Multilingual-v2 (INT8, 160 мс)", {k: v["hyp"] for k, v in dim["giga"]["clips"].items()}, "HONOR, ORT 1.28.0"),
        ("GigaAM-Multilingual-v2 (INT4, 160 мс)", v2_int4_ru20, "hetz1 CPU, ORT"),
        ("Gemma 4 E4B (с языком)", {k: v["hyp"] for k, v in g4_ru20["lang"].items()}, "hetz1 CPU, LiteRT-LM"),
        ("GigaAM-Multilingual (CTC)", {k: v["hyp"] for k, v in ml_all["ru20"].items()}, "hetz1 CPU, без знаков"),
        ("Gemma 4 E4B (без языка)", {k: v["hyp"] for k, v in g4_ru20["plain"].items()}, "hetz1 CPU, LiteRT-LM"),
        ("Gemma 4 E2B (без языка)", {k: v["hyp"] for k, v in g2_ru20["plain"].items()}, "hetz1 CPU, LiteRT-LM"),
        ("Gemma 4 E2B (с языком)", {k: v["hyp"] for k, v in g2_ru20["lang"].items()}, "hetz1 CPU, LiteRT-LM"),
        ("Системный Google ASR", {k: v["hyp"] for k, v in sys_ru20.items()}, "HONOR, live, без знаков"),
        ("zipformer-ru (вживую)", {k: v["hyp"] for k, v in loc20["zipformer-ru"].items()}, "hetz1 CPU, без знаков"),
        ("Nemotron 3.5 INT4 (560 мс)", {k: v["hyp"] for k, v in dim["dim560"]["clips"].items()}, "HONOR, ORT 1.28.0"),
        ("Nemotron 3.5 INT4 (1120 мс)", {k: v["hyp"] for k, v in dim["dim1120"]["clips"].items()}, "HONOR, ORT 1.28.0"),
    ]
    if v4_data:
        ru20_models.append(("GigaAM-v4 e2e (INT8)", {k: v["hyp"] for k, v in v4_data["ru20"].items()}, f"hetz1 CPU, onnx-asr ({v4_data['model_id']})"))
    if tiny_data:
        ru20_models.append(("TinyASR (live, en-ru-uk)", {k: v["hyp"] for k, v in tiny_data["ru20_live"].items()}, "hetz1 CPU, Rust AVX2 (GPL-3.0)"))
        ru20_models.append(("TinyASR (file, en-ru-uk)", {k: v["hyp"] for k, v in tiny_data["ru20_file"].items()}, "hetz1 CPU, Rust AVX2 (GPL-3.0)"))
    if tone_hetz:
        ru20_models.append(("T-one (вживую, 8 кГц)", {k: v["hyp"] for k, v in tone_hetz["sherpa_onnx"]["stream_16k_internal"]["clips"].items()}, "hetz1 CPU, sherpa-onnx, без знаков"))
    for wname, wdata in whisper_ru20.items():
        ru20_models.append((f"Whisper {wname} (int8)", {k: v["hyp"] for k, v in wdata.items()}, "hetz1 CPU, faster-whisper"))

    MODEL_SIZES = {
        "GigaAM-v4 e2e (INT8)": "253 МБ",
        "GigaAM-v3 e2e (INT8)": "226 МБ",
        "GigaAM-Multilingual-v2 (INT8, 160 мс)": "847 МБ",
        "GigaAM-Multilingual-v2 (INT4, 160 мс)": "578 МБ",
        "Whisper large-v3-turbo (int8)": "1,62 ГБ*",
        "Gemma 4 E4B (с языком)": "3,66 ГБ",
        "Gemma 4 E4B (без языка)": "3,66 ГБ",
        "TinyASR (live, en-ru-uk)": "35 МБ*",
        "TinyASR (file, en-ru-uk)": "35 МБ*",
        "Whisper small (int8)": "484 МБ*",
        "GigaAM-Multilingual (CTC)": "225 МБ",
        "Gemma 4 E2B (без языка)": "2,59 ГБ",
        "Gemma 4 E2B (с языком)": "2,59 ГБ",
        "Системный Google ASR": "~62 МБ",
        "zipformer-ru (вживую)": "29 МБ",
        "T-one (вживую, 8 кГц)": "144 МБ",
        "Nemotron 3.5 INT4 (560 мс)": "794 МБ",
        "Nemotron 3.5 INT4 (1120 мс)": "794 МБ",
        "Whisper base (int8)": "145 МБ*",
    }

    ru20_rows = []
    for name, hyps, where in ru20_models:
        sc = score_set(ru20_refs, hyps, ru20_ids)
        ru20_rows.append((name, sc, where))
    ru20_rows.sort(key=lambda x: x[1]["wer"])

    # Quick sanity check against archive-metrics.json
    arch = load_json(SOL_V2_HONOR)
    corp = load_json(SOL_V2_ACCEL)["by_language"]

    # Build Markdown
    md: list[str] = [
        "# Сводные таблицы для статьи на Хабре (автосборка)",
        "",
        "Сгенерировано детерминированным скриптом `build_habr_assets.py` из сырых JSON/JSONL-артефактов проекта и прогонов на `hetz1` от 2026-12-19.",
        "",
        "## Таблица 1. Единое сравнение на русском `ru20` (FLEURS, 20 клипов, 389 слов)",
        "",
        "Нормализация для WER и CER — NFKC, нижний регистр, `ё→е`, знаки/символы отброшены. F1 пунктуации считается по совпавшим границам слов (сырые Unicode-знаки, апостроф и дефис внутри слова сохраняются).",
        "",
        "| Модель | Размер | WER (ош./слов) | CER | F1 пунктуации (границы) | Клипов со знаками | Переводов на EN | Где считали качество |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, sc, where in ru20_rows:
        f1s = f"{fmt_pct(sc['punct_f1'])} ({sc['aligned']}/{sc['boundaries']})" if sc["punct_f1"] is not None else "—"
        md.append(
            f"| {name} | {MODEL_SIZES[name]} | {fmt_pct(sc['wer'])} ({sc['w_err']}/{sc['w_tot']}) | {fmt_pct(sc['cer'])} | {f1s} | "
            f"{sc['with_marks']}/{sc['clips']} | {sc['en_trans']}/{sc['clips']} | {where} |"
        )

    # Table 2: GigaAM-Multilingual-v2 INT8 (HONOR / Linux) vs INT4 (HONOR / Linux) across 11 langs
    v2_honor_int4_55 = {k: v["hyp"] for k, v in hb["gigaam_v2_int4_corpus55"]["clips"].items()} if hb and hb.get("gigaam_v2_int4_corpus55") else None
    md += [
        "",
        "## Таблица 2. `GigaAM-Multilingual-v2`: INT8 (HONOR / Linux) vs INT4 (HONOR / Linux), 11 языков (55 клипов)",
        "",
        "| Язык | Клипы | HONOR INT8 (847 МБ) | HONOR INT4 (578 МБ) | Δ (HONOR) | Linux INT8 / INT4 | F1 пункт. HONOR INT4 (Linux INT8/INT4) | Совпало досл. / норм. (INT4 vs INT8 Linux) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cats_11, honor_w11, honor4_w11, linux8_w11, linux4_w11 = [], [], [], [], []
    tot_exact = tot_norm = 0
    tot_w8 = tot_w4 = tot_wh4 = tot_wt = tot_c8 = tot_c4 = tot_ch4 = tot_ct = 0
    tot_tp8 = tot_fp8 = tot_fn8 = tot_al8 = tot_b8 = 0
    tot_tp4 = tot_fp4 = tot_fn4 = tot_al4 = tot_b4 = 0
    tot_tph4 = tot_fph4 = tot_fnh4 = tot_alh4 = tot_bh4 = 0
    for code in ALL_11:
        cids = sorted(k for k in refs_55 if k.startswith(code + "_"))
        sc_h = score_set(refs_55, v2_honor_55, cids)
        sc_h4 = score_set(refs_55, v2_honor_int4_55, cids) if v2_honor_int4_55 else None
        sc_8 = score_set(refs_55, v2_int8_55, cids)
        sc_4 = score_set(refs_55, v2_int4_55, cids)
        exact = sum(v2_int8_55[k] == v2_int4_55[k] for k in cids)
        neq = sum(norm(v2_int8_55[k]) == norm(v2_int4_55[k]) for k in cids)
        tot_exact += exact; tot_norm += neq
        tot_w8 += sc_8["w_err"]; tot_w4 += sc_4["w_err"]; tot_wt += sc_8["w_tot"]
        tot_c8 += sc_8["c_err"]; tot_c4 += sc_4["c_err"]; tot_ct += sc_8["c_tot"]
        tot_tp8 += sc_8["tp"]; tot_fp8 += sc_8["fp"]; tot_fn8 += sc_8["fn"]; tot_al8 += sc_8["aligned"]; tot_b8 += sc_8["boundaries"]
        tot_tp4 += sc_4["tp"]; tot_fp4 += sc_4["fp"]; tot_fn4 += sc_4["fn"]; tot_al4 += sc_4["aligned"]; tot_b4 += sc_4["boundaries"]
        if sc_h4:
            tot_wh4 += sc_h4["w_err"]; tot_ch4 += sc_h4["c_err"]
            tot_tph4 += sc_h4["tp"]; tot_fph4 += sc_h4["fp"]; tot_fnh4 += sc_h4["fn"]
            tot_alh4 += sc_h4["aligned"]; tot_bh4 += sc_h4["boundaries"]
        assert v2_honor_int4_55 is not None and sc_h4 is not None, "Missing HONOR INT4 corpus55 data"
        delta_h = sc_h4["wer"] - sc_h["wer"]
        ds = f"{delta_h:+.1f}".replace(".", ",") + " п.п."
        cats_11.append(code.upper())
        honor_w11.append(sc_h["wer"])
        honor4_w11.append(sc_h4["wer"])
        linux8_w11.append(sc_8["wer"])
        linux4_w11.append(sc_4["wer"])
        f1_col = f"{fmt_pct(sc_h4['punct_f1'])} ({fmt_pct(sc_8['punct_f1'])} / {fmt_pct(sc_4['punct_f1'])})" if sc_h4 else f"— ({fmt_pct(sc_8['punct_f1'])} / {fmt_pct(sc_4['punct_f1'])})"
        md.append(
            f"| {LANG_NAMES[code]} (`{code}`) | {len(cids)} | {fmt_pct(sc_h['wer'])} | {fmt_pct(sc_h4['wer']) if sc_h4 else '—'} | "
            f"{ds} | {fmt_pct(sc_8['wer'])} / {fmt_pct(sc_4['wer'])} | {f1_col} | {exact}/{len(cids)} / {neq}/{len(cids)} |"
        )
    tot_h_err = sum(score_set(refs_55, v2_honor_55, [k for k in refs_55 if k.startswith(c + "_")])["w_err"] for c in ALL_11)
    tot_h_wer = 100.0 * tot_h_err / tot_wt
    tot_h4_wer = 100.0 * tot_wh4 / tot_wt if v2_honor_int4_55 else 0.0
    tot_8_wer = 100.0 * tot_w8 / tot_wt
    tot_4_wer = 100.0 * tot_w4 / tot_wt
    tot_f1_8 = 200.0 * tot_tp8 / (2 * tot_tp8 + tot_fp8 + tot_fn8)
    tot_f1_4 = 200.0 * tot_tp4 / (2 * tot_tp4 + tot_fp4 + tot_fn4)
    tot_f1_h4 = 200.0 * tot_tph4 / (2 * tot_tph4 + tot_fph4 + tot_fnh4) if v2_honor_int4_55 else 0.0
    md.append(
        f"| **ИТОГО (55 клипов, {tot_wt} слов)** | **55** | **{fmt_pct(tot_h_wer)}** | **{fmt_pct(tot_h4_wer) if v2_honor_int4_55 else '—'}** | "
        f"**{f'{tot_h4_wer - tot_h_wer:+.1f}'.replace('.', ',')} п.п.** | "
        f"**{fmt_pct(tot_8_wer)} / {fmt_pct(tot_4_wer)}** | "
        f"**{fmt_pct(tot_f1_h4)} ({fmt_pct(tot_f1_8)} / {fmt_pct(tot_f1_4)})** | "
        f"**{tot_exact}/55 / {tot_norm}/55** |"
    )

    # Table 3: 9 overlapping FLEURS languages
    e4b = load_json(NOV / "gemma_e4b_hetz1.json")
    e2b = load_json(NOV / "gemma_e2b_hetz1.json")
    sys_h = load_json(NOV / "system_honor.json")
    zf = load_json(NOV / "zipformer_hetz1.json")
    own_zf = {k: v["hyp"] for n, r in zf.items() if n != "multi-8" for k, v in r["clips"].items()}
    refs_nov_txt = {k: v["ref"] for k, v in refs_nov_110.items()}

    md += [
        "",
        "## Таблица 3. 9 общих языков FLEURS (по 5 клипов на язык, WER)",
        "",
        "| Язык | GigaAM-Multilingual-v2 INT8 (847 МБ, HONOR) | GigaAM-Multilingual-v2 INT8 (847 МБ, Linux) | GigaAM-Multilingual-v2 INT4 (578 МБ, Linux) | TinyASR (34–40 МБ/пак, Linux) | Gemma 4 E4B (3,66 ГБ, без языка) | Gemma 4 E2B (2,59 ГБ, без языка) | Система Google ASR (~62 МБ/яз.) | Своя zipformer (29–156 МБ) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tiny_55 = {k: v["hyp"] for k, v in tiny_data["corpus55_file"].items()} if tiny_data else {}
    for code in COMMON_9:
        pref = LANG_PREFIX[code]
        cids_55 = sorted(k for k in refs_55 if k.startswith(code + "_"))
        cids_nov = [f"{pref}_{i}" for i in range(5)]
        w_v2h = score_set(refs_55, v2_honor_55, cids_55)["wer"]
        w_v2l8 = score_set(refs_55, v2_int8_55, cids_55)["wer"]
        w_v2l4 = score_set(refs_55, v2_int4_55, cids_55)["wer"]
        w_tiny = score_set(refs_55, tiny_55, cids_55)["wer"] if tiny_55 and all(k in tiny_55 for k in cids_55) else None
        w_e4 = score_set(refs_nov_txt, {k: v["hyp"] for k, v in e4b.items()}, cids_nov)["wer"]
        w_e2 = score_set(refs_nov_txt, {k: v["hyp"] for k, v in e2b.items()}, cids_nov)["wer"]
        w_sys = score_set(refs_nov_txt, {k: v["hyp"] for k, v in sys_h.items()}, cids_nov)["wer"] if all(k in sys_h for k in cids_nov) else None
        w_zf = score_set(refs_nov_txt, own_zf, cids_nov)["wer"] if all(k in own_zf for k in cids_nov) else None
        md.append(
            f"| {LANG_NAMES[code]} (`{code}`) | {fmt_pct(w_v2h)} | {fmt_pct(w_v2l8)} | {fmt_pct(w_v2l4)} | "
            f"{fmt_pct(w_tiny)} | {fmt_pct(w_e4)} | {fmt_pct(w_e2)} | {fmt_pct(w_sys)} | {fmt_pct(w_zf)} |"
        )
    if v4_data and v4_data.get("en5"):
        en_ids = sorted(v4_data["en5"].keys())
        sc_v4_en = score_set(refs_nov_txt, {k: v["hyp"] for k, v in v4_data["en5"].items()}, en_ids)
        md += [
            "",
            f"*Справочно: `GigaAM-v4 e2e (INT8)` (253 МБ, `{v4_data['model_id']}`, `onnx-asr`, `hetz1`) поддерживает только `ru` и `en` — на тех же 5 английских клипах (`en_us_0..4`) показала WER **{fmt_pct(sc_v4_en['wer'])}** ({sc_v4_en['w_err']}/{sc_v4_en['w_tot']}), CER {fmt_pct(sc_v4_en['cer'])}, F1 пунктуации {fmt_pct(sc_v4_en['punct_f1'])} ({sc_v4_en['aligned']}/{sc_v4_en['boundaries']}). На HONOR Pad 10 (`ORT 1.28.0 CPU`) те же 5 клипов дали тот же WER **4,8% (5/104)**, F1 **62,5%**, CER **1,9%**, RTF **0,049**, макс. набл. PSS **437 МиБ**.*",
        ]
    if tiny_data:
        md.append(
            "*Также по `TinyASR` (34–40 МБ/пак с VAD, `hetz1`, `file`, GPL-3.0): `ky` — **12,1%** (11/91), `uz-Latn` — **49,0%** (51/104) на сырых эталонах FLEURS из-за орфографии `ş/ç/ö` (после замены на `sh/ch/o'` — **12,5%**, 13/104); `ru20` без фиксации языка (`en/ru/uk`) — **36,8%** (143/389), в 10/20 клипов появились украинские буквы.*"
        )

    # Table 4a & 4b: HONOR Pad 10 (HEY3-W00) split cleanly by measurement setup
    m8 = load_json(CODEX_INT4_DIR / "metrics-int8-1.json")
    m4 = load_json(CODEX_INT4_DIR / "metrics-int4-1.json")
    md += [
        "",
        "## Таблица 4а. HONOR Pad 10 (`HEY3-W00`), все замеры на `ru20` (SM7550, Android 16, 4 потока CPU; Gemma 4 — GPU+AudioCPU)",
        "",
        "| Движок | Размер | Рантайм | WER `ru20` | F1 пункт. | RTF | Старт (хол./тёпл.) | 1-й ответ paced | Макс. набл. PSS |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    t4_entries = [
        ("GigaAM-v4 e2e (INT8)", "253 МБ", hb["ru20"]["gigaam_v4_e2e"], "ORT 1.28 CPU"),
        ("GigaAM-v3 e2e (INT8)", "226 МБ", hb["ru20"]["gigaam_v3_e2e"], "sherpa 2.0 CPU"),
        ("GigaAM-Multilingual-v2 INT8 (160 мс)", "847 МБ", None, "ORT 1.28 CPU"),
        ("GigaAM-Multilingual-v2 INT4 (160 мс)", "578 МБ", hb["ru20"]["gigaam_v2_int4"], "ORT 1.28 CPU"),
        ("Whisper large-v3-turbo (greedy)", "1,04 ГБ", hb["ru20"]["whisper_turbo"], "sherpa 2.0 CPU"),
        ("Gemma 4 E4B (с языком)", "3,66 ГБ", hb["ru20"]["gemma_e4b_gpu"], "LiteRT 0.18 GPU*"),
        ("TinyASR live (low_cpu, GPL-3.0)", "35 МБ*", hb["ru20"]["tinyasr_live_lowcpu"], "Rust ARM64 NEON"),
        ("TinyASR live (default, GPL-3.0)", "35 МБ*", hb["ru20"]["tinyasr_live"], "Rust ARM64 NEON"),
        ("TinyASR file, beam=1 (GPL-3.0)", "35 МБ*", hb["ru20"]["tinyasr_file_beam1"], "Rust ARM64 NEON"),
        ("TinyASR file, beam=4 (GPL-3.0)", "35 МБ*", hb["ru20"]["tinyasr_file"], "Rust ARM64 NEON"),
        ("GigaAM-Multilingual (CTC)", "225 МБ", hb["ru20"]["gigaam_ml_ctc"], "sherpa 2.0 CPU"),
        ("Whisper small (greedy)", "375 МБ", hb["ru20"]["whisper_small"], "sherpa 2.0 CPU"),
        ("zipformer-ru (вживую)", "29 МБ", hb["ru20"]["zipformer_ru"], "sherpa 2.0 CPU"),
        ("T-one (вживую, 8 кГц)", "144 МБ", hb["ru20"]["t_one_ru"], "sherpa 2.0 CPU"),
        ("Gemma 4 E2B (с языком)", "2,59 ГБ", hb["ru20"]["gemma_e2b_gpu"], "LiteRT 0.18 GPU*"),
        ("Nemotron 3.5 INT4 (560 мс)", "794 МБ", None, "ORT 1.28 CPU"),
        ("Nemotron 3.5 INT4 (1120 мс)", "794 МБ", None, "ORT 1.28 CPU"),
        ("Whisper base (greedy)", "161 МБ", hb["ru20"]["whisper_base"], "sherpa 2.0 CPU"),
    ]
    # Add archival ORT rows from dimq1-honor comparison.json
    arch_map = {
        "GigaAM-Multilingual-v2 INT8 (160 мс)": (dim["giga"]["summary"], "1,74 с", 89.3),
        "Nemotron 3.5 INT4 (560 мс)": (dim["dim560"]["summary"], "1,93 с", 74.4),
        "Nemotron 3.5 INT4 (1120 мс)": (dim["dim1120"]["summary"], "2,57 с", 72.2),
    }
    t4_rows = []
    for label, sz, obj, rt in t4_entries:
        if obj is not None:
            f1s = fmt_pct(obj["punct_f1_pct"]) if obj["punct_f1_pct"] else "0,0%"
            init_s = f"{fmt_num(obj['session_init_cold_s'], 2)} / {fmt_num(obj['session_init_warm_s'], 2)} с" if "session_init_cold_s" in obj else f"{fmt_num(obj['session_init_s'], 2)} с"
            paced_s = f"{fmt_num(obj['first_text_paced_s'], 2)} с" if "first_text_paced_s" in obj else "—"
            t4_rows.append((obj["wer_pct"], obj["rtf"], f"| **{label}** | {sz} | {rt} | {fmt_pct(obj['wer_pct'])} ({obj['w_err']}/{obj['w_tot']}) | {f1s} | {fmt_num(obj['rtf'], 3)} | {init_s} | {paced_s} | {obj['max_pss_mib']:.0f} МиБ |"))
        else:
            sm, pc, f1v = arch_map[label]
            t4_rows.append((sm["wer"]*100, sm["rtf"], f"| **{label}** | {sz} | {rt} | {fmt_pct(sm['wer']*100)} ({sm['errors']}/{sm['words']}) | {fmt_pct(f1v)} | {fmt_num(sm['rtf'], 3)} | {fmt_num(sm['session_init_s'], 2)} с | {pc} | {fmt_num(sm['largest_after_clip_pss_mib'], 0)} МиБ |"))
    t4_rows.sort(key=lambda x: (x[0], x[1]))
    md += [r[2] for r in t4_rows]
    md += [
        "",
        (
            "*Примечания: все прогоны — в свежем процессе, 1 прогревочный клип исключён. "
            "`Gemma 4` (`LiteRT-LM 0.18.1`): текстовый декодер на `Adreno 720 GPU` (OpenCL), аудиоэнкодер на 4 потоках CPU; "
            "генерация текста — с жадным `SamplerConfig(topK=1, temp=0)` (старт указан по отдельным наблюдениям холодной и повторной загрузки: "
            "у `E4B` 23,19 с из `ru20` / 12,89 с из `ur5`, у `E2B` 15,28 с из smoke-теста / 5,98 с из `ru20`; "
            "на `ur5` с явным языком в промпте `E2B` — 27,5% WER и 5/5 арабское письмо, `E4B` — 21,9% WER и 5/5 арабское письмо). "
            "PSS снимался после клипов: кратковременные пики внутри декодирования и полная память GPU-драйвера/ускорителя могут не отражаться в PSS процесса. "
            "`Whisper` на HONOR: `sherpa-onnx 2.0.0` `int8` ONNX с `greedy_search` (на сервере `hetz1` — `faster-whisper` с `beam=5`). "
            "`TinyASR`: `en-ru-uk` ~35,3 МБ сжатый / ~40,5 МБ расп. с Silero VAD (GPL-3.0; `tinylid` 3,9 МБ — 19/20, старт 47,8 мс, медиана 72,1 мс, PSS 12,8 МиБ); "
            "в колонке «1-й ответ paced» для TinyASR указано появление первого видимого текста (`Event::Partial`), "
            "тогда как фиксация целого предложения (`Event::Commit`) идёт на паузе (медиана 5,56 с в `default` и 5,69 с в `low_cpu`). "
            "`T-one` (`t-tech/T-one`, Apache 2.0): телефонная модель 8 кГц (`sherpa-onnx 2.0.0` со встроенным ресемплингом 16→8 кГц), "
            "жадный CTC без серверного 5,2-ГБ `kenlm.bin`, словарь только из 33 русских букв, пробела и `<blk>` (без пунктуации и латиницы); "
            "прогон чанками 100 мс (в таблице) и 300 мс дал одинаковый текст (20/20), WER 14,9%, RTF 0,172 и 1-й ответ 2,18 с. "
            "Медиана 1-го ответа paced измерена на 3 WAV (`ru_ru_9`, `ru_ru_1`, `ru_ru_13`). "
            "Системный Google ASR (~62 МБ/язык): 11,1% WER на `ru20`, ~1,03× — подача в реальном темпе, не вычислительный RTF.*"
        ),
        "",
        "## Таблица 4б. HONOR Pad 10 (`HEY3-W00`), прогон в приложении на одном синтетическом WAV Milena (42,814 с)",
        "",
        "По одному полному прогону на вариант, Wi-Fi включён, файловый кэш ОС не очищался, CPU 4 потока (`metrics-int8-1.json`, `metrics-int4-1.json`).",
        "",
        "| Режим | RTF (без пауз) | Готовность модели | 1-й кадр (прогр.) | P95 слова (103 общих) | Итог Stop (хол. / прогр.) | Пик PSS (прогр.) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **GigaAM-Multilingual-v2 INT8 (160 мс, 847 МБ)** | {fmt_num(m8['fast']['rtf'], 3)} | {fmt_num(m8['cold']['load_ms']/1000, 2)} с | {fmt_num(m8['warm']['first_visible_ms']/1000, 2)} с | {m8['warm']['words']['p95_ms']:.0f} мс | {fmt_num(m8['cold']['after_stop_ms']/1000, 2)} с / {m8['warm']['after_stop_ms']:.0f} мс | {m8['warm']['pss_kb']['max']/1024:.0f} МиБ |",
        f"| **GigaAM-Multilingual-v2 INT4 (160 мс, 578 МБ)** | **{fmt_num(m4['fast']['rtf'], 3)}** | {fmt_num(m4['cold']['load_ms']/1000, 2)} с | {fmt_num(m4['warm']['first_visible_ms']/1000, 2)} с | **{m4['warm']['words']['p95_ms']:.0f} мс** | **{fmt_num(m4['cold']['after_stop_ms']/1000, 2)} с** / {m4['warm']['after_stop_ms']:.0f} мс | **{m4['warm']['pss_kb']['max']/1024:.0f} МиБ** |",
        "| GigaAM-Multilingual-v2 INT8 (847 МБ) + **NNAPI** (смешанный) | 1,331 (56,96 с vs 40,89 с CPU) | — | — | — | — | — |",
        "",
        "*Примечание: WER `GigaAM-Multilingual-v2 INT4` на `ru20` (4,1%) и на 55 клипах (7,4%) подтверждён и на HONOR Pad 10 (ARM64, ORT 1.28.0) — см. Таблицы 2 и 4а.*",
    ]

    # Section 5: exact diffs INT4 vs INT8 (Linux 55 clips & ru20 vs HONOR INT8)
    md += [
        "",
        "## Раздел 5. Диффы `GigaAM-Multilingual-v2 INT4` vs `INT8` и примеры ошибок",
        "",
        "### 5.1. Все расхождения `INT4 (Linux)` vs `INT8 (Linux)` на 55 клипах (11 языков)",
        "",
    ]
    diff_55 = []
    for k in sorted(refs_55):
        if v2_int8_55[k] != v2_int4_55[k]:
            same_norm = norm(v2_int8_55[k]) == norm(v2_int4_55[k])
            diff_55.append((k, same_norm, refs_55[k], v2_int8_55[k], v2_int4_55[k]))
    md.append(f"Всего расхождений дословно: **{len(diff_55)} из 55** (из них только пунктуация/регистр: **{sum(x[1] for x in diff_55)}**, словарные/числовые: **{sum(not x[1] for x in diff_55)}**).")
    md.append("")
    for k, same_norm, r, h8, h4 in diff_55:
        tag = "пунктуация/регистр" if same_norm else "СЛОВА/ЧИСЛА"
        md.append(f"- **`{k}`** [{tag}]")
        md.append(f"  - REF: {r}")
        md.append(f"  - INT8: {h8}")
        md.append(f"  - INT4: {h4}")

    md += [
        "",
        "### 5.2. Расхождения `INT4 (Linux)` vs `INT8 (HONOR)` на `ru20`",
        "",
    ]
    giga_ru20_int8 = {k: v["hyp"] for k, v in dim["giga"]["clips"].items()}
    diff_ru20 = [k for k in ru20_ids if giga_ru20_int8[k] != v2_int4_ru20[k]]
    md.append(f"Всего расхождений дословно: **{len(diff_ru20)} из 20** (норм. совпадений: **{sum(norm(giga_ru20_int8[k]) == norm(v2_int4_ru20[k]) for k in ru20_ids)}/20**).")
    md.append("")
    for k in diff_ru20:
        tag = "пунктуация/регистр" if norm(giga_ru20_int8[k]) == norm(v2_int4_ru20[k]) else "СЛОВА/ЧИСЛА"
        md.append(f"- **`{k}`** [{tag}]")
        md.append(f"  - REF: {ru20_refs[k]}")
        md.append(f"  - Multilingual-v2 INT8 (HONOR): {giga_ru20_int8[k]}")
        md.append(f"  - Multilingual-v2 INT4 (Linux): {v2_int4_ru20[k]}")

    md += [
        "",
        "### 5.3. Показательные примеры side-by-side (`ru_ru_1`, `ru_ru_11`, `ru_ru_12`, `ru_ru_13`)",
        "",
    ]
    sample_models = [
        ("GigaAM-v3", {k: v["hyp"] for k, v in loc20["gigaam-v3"].items()}),
        ("GigaAM-Multilingual-v2 INT8 (HONOR)", giga_ru20_int8),
        ("GigaAM-Multilingual-v2 INT4 (Linux)", v2_int4_ru20),
    ]
    if v4_data:
        sample_models.append(("GigaAM-v4 e2e (INT8)", {k: v["hyp"] for k, v in v4_data["ru20"].items()}))
    if tiny_data:
        sample_models.append(("TinyASR (file)", {k: v["hyp"] for k, v in tiny_data["ru20_file"].items()}))
        sample_models.append(("TinyASR (live)", {k: v["hyp"] for k, v in tiny_data["ru20_live"].items()}))
    sample_models += [
        ("Gemma 4 E4B (без языка)", {k: v["hyp"] for k, v in g4_ru20["plain"].items()}),
        ("Gemma 4 E4B (с языком)", {k: v["hyp"] for k, v in g4_ru20["lang"].items()}),
        ("Nemotron 3.5 INT4 (560 мс)", {k: v["hyp"] for k, v in dim["dim560"]["clips"].items()}),
        ("Система Google ASR", {k: v["hyp"] for k, v in sys_ru20.items()}),
    ]
    if tone_hetz:
        sample_models.append(("T-one (вживую, 8 кГц)", {k: v["hyp"] for k, v in tone_hetz["sherpa_onnx"]["stream_16k_internal"]["clips"].items()}))
    for wn in ("base", "small", "large-v3-turbo"):
        if wn in whisper_ru20:
            sample_models.append((f"Whisper {wn}", {k: v["hyp"] for k, v in whisper_ru20[wn].items()}))

    for cid in ["ru_ru_1", "ru_ru_11", "ru_ru_12", "ru_ru_13"]:
        md.append(f"#### `{cid}`")
        md.append(f"- **Эталон:** {ru20_refs[cid]}")
        for mn, mp in sample_models:
            md.append(f"- **{mn}:** {mp[cid]}")
        md.append("")

    # Also log sanity check vs archive-metrics.json
    ru_arch_cer = arch["ru"]["cer"] * 100
    ru_ours_cer = score_set(refs_55, v2_honor_55, [k for k in refs_55 if k.startswith("ru_")])["cer"]
    print(f"Sanity check HONOR ru CER: ours={ru_ours_cer:.2f}% vs archive={ru_arch_cer:.2f}% (corp host_linux de WER={corp['de']['host_linux']['wer']*100:.1f}%)")

    (HABR / "summary_tables.md").write_text("\n".join(md).rstrip() + "\n", encoding="utf-8")

    # Charts
    def bar_color(name: str) -> str:
        if name.startswith("GigaAM-Multilingual-v2"):
            return "#2563eb"
        if name.startswith("GigaAM"):
            return "#1d4ed8"
        if name.startswith("TinyASR"):
            return "#059669"
        if name.startswith("T-one"):
            return "#ca8a04"
        if name.startswith("Gemma"):
            return "#7c3aed"
        if name.startswith("Whisper"):
            return "#ea580c"
        if name.startswith("Nemotron"):
            return "#dc2626"
        return "#64748b"

    write_svg_hbar(
        CHARTS / "01_ru20_wer.svg",
        "WER на русском наборе ru20 (FLEURS, 20 клипов, 389 слов)",
        "Сравнение 19 вариантов (8 семейств): WER и размер файлов модели на диске (1 МБ = 10⁶ Б; меньше WER — лучше)",
        [(name, sc["wer"], bar_color(name), f"({sc['w_err']}/{sc['w_tot']}) · {MODEL_SIZES[name]}") for name, sc, _ in ru20_rows],
    )

    # Compute Poland punctuation F1 on HONOR INT8 -> INT4 dynamically for chart callout
    pl_ids = sorted(k for k in refs_55 if k.startswith("pl_"))
    pl_f1_h8 = score_set(refs_55, v2_honor_55, pl_ids)["punct_f1"]
    pl_f1_h4 = score_set(refs_55, v2_honor_int4_55, pl_ids)["punct_f1"]
    write_svg_grouped_bars(
        CHARTS / "02_int8_vs_int4_11langs.svg",
        "GigaAM-Multilingual-v2 — WER на 11 языках: INT8 (847 МБ) vs INT4 (578 МБ)",
        "55 клипов FLEURS на HONOR Pad 10 (ARM64) · матричные веса −37,5%, пакет −31,8%",
        cats_11,
        [
            ("INT8 HONOR (847 МБ)", "#94a3b8", honor_w11),
            ("INT4 HONOR (578 МБ)", "#2563eb", honor4_w11),
        ],
        delta_base_idx=0,
        delta_cmp_idx=1,
        footer=f"Δ = INT4 − INT8 на HONOR (п.п.). ИТОГО (1 210 слов): HONOR {fmt_pct(tot_h_wer)} ({tot_h_err}) → {fmt_pct(tot_h4_wer)} ({tot_wh4}); Linux {fmt_pct(tot_8_wer)} → {fmt_pct(tot_4_wer)}. Меньше — лучше.",
        annotations=[
            (cats_11.index("IT"), "пропал год 2017"),
            (cats_11.index("PL"), f"F1 пункт. {pl_f1_h8:.0f}% → {pl_f1_h4:.0f}%"),
        ],
    )

    write_svg_scatter(
        CHARTS / "03_honor_wer_vs_rtf.svg",
        [
            {"label": "TinyASR beam=1", "sub": f"35 МБ · {fmt_pct(hb['ru20']['tinyasr_file_beam1']['wer_pct'])}", "rtf": hb["ru20"]["tinyasr_file_beam1"]["rtf"], "wer": hb["ru20"]["tinyasr_file_beam1"]["wer_pct"], "color": "#059669", "r": 5.2, "dx": 4, "dy": 32, "lx": 12, "ly": 19, "anchor": "start"},
            {"label": "TinyASR beam=4", "sub": f"35 МБ · {fmt_pct(hb['ru20']['tinyasr_file']['wer_pct'])}", "rtf": hb["ru20"]["tinyasr_file"]["rtf"], "wer": hb["ru20"]["tinyasr_file"]["wer_pct"], "color": "#059669", "r": 5.2, "dx": 8, "dy": -98, "anchor": "start"},
            {"label": "GigaAM-v3", "sub": f"226 МБ · {fmt_pct(hb['ru20']['gigaam_v3_e2e']['wer_pct'])}", "rtf": hb["ru20"]["gigaam_v3_e2e"]["rtf"], "wer": hb["ru20"]["gigaam_v3_e2e"]["wer_pct"], "color": "#1d4ed8", "r": 6.5, "dx": -18, "dy": 22, "anchor": "end"},
            {"label": "GigaAM-v4 e2e", "sub": f"253 МБ · {fmt_pct(hb['ru20']['gigaam_v4_e2e']['wer_pct'])}", "rtf": hb["ru20"]["gigaam_v4_e2e"]["rtf"], "wer": hb["ru20"]["gigaam_v4_e2e"]["wer_pct"], "color": "#1d4ed8", "r": 6.8, "dx": 44, "dy": 16, "anchor": "start"},
            {"label": "GigaAM-ML CTC", "sub": f"225 МБ · {fmt_pct(hb['ru20']['gigaam_ml_ctc']['wer_pct'])}", "rtf": hb["ru20"]["gigaam_ml_ctc"]["rtf"], "wer": hb["ru20"]["gigaam_ml_ctc"]["wer_pct"], "color": "#2563eb", "r": 6.5, "dx": 20, "dy": -12, "anchor": "start"},
            {"label": "zipformer-ru", "sub": f"29 МБ · {fmt_pct(hb['ru20']['zipformer_ru']['wer_pct'])}", "rtf": hb["ru20"]["zipformer_ru"]["rtf"], "wer": hb["ru20"]["zipformer_ru"]["wer_pct"], "color": "#64748b", "r": 5.2, "dx": 14, "dy": -28, "anchor": "start"},
            {"label": "T-one (8 кГц)", "sub": f"144 МБ · {fmt_pct(hb['ru20']['t_one_ru']['wer_pct'])}", "rtf": hb["ru20"]["t_one_ru"]["rtf"], "wer": hb["ru20"]["t_one_ru"]["wer_pct"], "color": "#ca8a04", "r": 6.0, "dx": -14, "dy": 36, "anchor": "end"},
            {"label": "TinyASR live (low_cpu)", "sub": f"{fmt_pct(hb['ru20']['tinyasr_live_lowcpu']['wer_pct'])} · 4,6× RT", "rtf": hb["ru20"]["tinyasr_live_lowcpu"]["rtf"], "wer": hb["ru20"]["tinyasr_live_lowcpu"]["wer_pct"], "color": "#059669", "r": 5.2, "dx": -12, "dy": 26, "anchor": "end"},
            {"label": "TinyASR live (default)", "sub": f"{fmt_pct(hb['ru20']['tinyasr_live']['wer_pct'])} · 2,4× RT", "rtf": hb["ru20"]["tinyasr_live"]["rtf"], "wer": hb["ru20"]["tinyasr_live"]["wer_pct"], "color": "#059669", "r": 5.2, "dx": -22, "dy": -34, "anchor": "end"},
            {"label": "Whisper base", "sub": f"161 МБ · {fmt_pct(hb['ru20']['whisper_base']['wer_pct'])}", "rtf": hb["ru20"]["whisper_base"]["rtf"], "wer": hb["ru20"]["whisper_base"]["wer_pct"], "color": "#ea580c", "r": 6.0, "dx": 14, "dy": 2, "anchor": "start"},
            {"label": "Nemotron 1120 мс", "sub": f"794 МБ · {fmt_pct(dim['dim1120']['summary']['wer']*100)}", "rtf": dim["dim1120"]["summary"]["rtf"], "wer": dim["dim1120"]["summary"]["wer"]*100, "color": "#dc2626", "r": 8.0, "dx": -14, "dy": -26, "anchor": "end"},
            {"label": "Nemotron 560 мс", "sub": f"794 МБ · {fmt_pct(dim['dim560']['summary']['wer']*100)}", "rtf": dim["dim560"]["summary"]["rtf"], "wer": dim["dim560"]["summary"]["wer"]*100, "color": "#dc2626", "r": 8.0, "dx": 16, "dy": -22, "anchor": "start"},
            {"label": "Gemma 4 E2B (GPU)", "sub": f"2,59 ГБ · {fmt_pct(hb['ru20']['gemma_e2b_gpu']['wer_pct'])}", "rtf": hb["ru20"]["gemma_e2b_gpu"]["rtf"], "wer": hb["ru20"]["gemma_e2b_gpu"]["wer_pct"], "color": "#7c3aed", "r": 10.5, "dx": -20, "dy": 4, "anchor": "end"},
            {"label": "Whisper small", "sub": f"375 МБ · {fmt_pct(hb['ru20']['whisper_small']['wer_pct'])}", "rtf": hb["ru20"]["whisper_small"]["rtf"], "wer": hb["ru20"]["whisper_small"]["wer_pct"], "color": "#ea580c", "r": 7.0, "dx": -16, "dy": -26, "anchor": "end"},
            {"label": "Gemma 4 E4B (GPU)", "sub": f"3,66 ГБ · {fmt_pct(hb['ru20']['gemma_e4b_gpu']['wer_pct'])}", "rtf": hb["ru20"]["gemma_e4b_gpu"]["rtf"], "wer": hb["ru20"]["gemma_e4b_gpu"]["wer_pct"], "color": "#7c3aed", "r": 11.5, "dx": -26, "dy": -40, "anchor": "end"},
            {"label": "Whisper turbo", "sub": f"1,04 ГБ · {fmt_pct(hb['ru20']['whisper_turbo']['wer_pct'])}", "rtf": hb["ru20"]["whisper_turbo"]["rtf"], "wer": hb["ru20"]["whisper_turbo"]["wer_pct"], "color": "#ea580c", "r": 8.5, "dx": -88, "dy": -4, "anchor": "end"},
            {"label": "ML-v2 INT4 sym4", "sub": "RTF 0,770 · 4,1%", "rtf": 0.770, "wer": 100 * 16 / 389, "color": "#0891b2", "r": 6.5, "dx": -290, "dy": 30, "anchor": "end"},
            {"label": "ML-v2 INT4 (база)", "sub": f"578 МБ · {fmt_pct(hb['ru20']['gigaam_v2_int4']['wer_pct'])}", "rtf": hb["ru20"]["gigaam_v2_int4"]["rtf"], "wer": hb["ru20"]["gigaam_v2_int4"]["wer_pct"], "color": "#1d4ed8", "r": 7.5, "dx": -72, "dy": 38, "anchor": "end"},
            {"label": "ML-v2 INT8", "sub": f"847 МБ · {fmt_pct(dim['giga']['summary']['wer']*100)}", "rtf": dim["giga"]["summary"]["rtf"], "wer": dim["giga"]["summary"]["wer"]*100, "color": "#1d4ed8", "r": 8.2, "dx": 8, "dy": 38, "anchor": "end"},
        ],
    )

    write_svg_int4_panel(CHARTS / "04_int8_vs_int4_cold_stop.svg", m8, m4)


    # 06: Disk size vs observed peak PSS on HONOR Pad 10 (14 unique configs, sorted by PSS)
    size_ram_rows = [
        ("TinyASR (en-ru-uk, GPL-3.0)", 35.3, "35 МБ*", hb["ru20"]["tinyasr_file_beam1"]["max_pss_mib"], f"{hb['ru20']['tinyasr_file_beam1']['max_pss_mib']:.0f} МиБ", "#059669"),
        ("zipformer-ru", 29.0, "29 МБ", hb["ru20"]["zipformer_ru"]["max_pss_mib"], f"{hb['ru20']['zipformer_ru']['max_pss_mib']:.0f} МиБ", "#64748b"),
        ("T-one (8 кГц, Apache 2.0)", 144.2, "144 МБ", hb["ru20"]["t_one_ru"]["max_pss_mib"], f"{hb['ru20']['t_one_ru']['max_pss_mib']:.0f} МиБ", "#ca8a04"),
        ("GigaAM-v3 e2e", 226.0, "226 МБ", hb["ru20"]["gigaam_v3_e2e"]["max_pss_mib"], f"{hb['ru20']['gigaam_v3_e2e']['max_pss_mib']:.0f} МиБ", "#1d4ed8"),
        ("GigaAM-Multilingual (CTC)", 225.0, "225 МБ", hb["ru20"]["gigaam_ml_ctc"]["max_pss_mib"], f"{hb['ru20']['gigaam_ml_ctc']['max_pss_mib']:.0f} МиБ", "#2563eb"),
        ("GigaAM-v4 e2e", 253.0, "253 МБ", hb["ru20"]["gigaam_v4_e2e"]["max_pss_mib"], f"{hb['ru20']['gigaam_v4_e2e']['max_pss_mib']:.0f} МиБ", "#1d4ed8"),
        ("Gemma 4 E4B (GPU)*", 3660.0, "3,66 ГБ", hb["ru20"]["gemma_e4b_gpu"]["max_pss_mib"], f"{hb['ru20']['gemma_e4b_gpu']['max_pss_mib']:.0f} МиБ*", "#7c3aed"),
        ("Whisper base", 161.0, "161 МБ", hb["ru20"]["whisper_base"]["max_pss_mib"], f"{hb['ru20']['whisper_base']['max_pss_mib']:.0f} МиБ", "#ea580c"),
        ("Gemma 4 E2B (GPU)*", 2590.0, "2,59 ГБ", hb["ru20"]["gemma_e2b_gpu"]["max_pss_mib"], f"{hb['ru20']['gemma_e2b_gpu']['max_pss_mib']:.0f} МиБ*", "#7c3aed"),
        ("GigaAM-ML-v2 INT4", 578.0, "578 МБ", hb["ru20"]["gigaam_v2_int4"]["max_pss_mib"], f"{hb['ru20']['gigaam_v2_int4']['max_pss_mib']:.0f} МиБ", "#2563eb"),
        ("Nemotron 3.5 INT4", 794.0, "794 МБ", dim["dim560"]["summary"]["largest_after_clip_pss_mib"], f"{dim['dim560']['summary']['largest_after_clip_pss_mib']:.0f} МиБ", "#dc2626"),
        ("GigaAM-ML-v2 INT8", 847.0, "847 МБ", dim["giga"]["summary"]["largest_after_clip_pss_mib"], f"{dim['giga']['summary']['largest_after_clip_pss_mib']:.0f} МиБ".replace("1074", "1 074"), "#2563eb"),
        ("Whisper small", 375.0, "375 МБ", hb["ru20"]["whisper_small"]["max_pss_mib"], f"{hb['ru20']['whisper_small']['max_pss_mib']:.0f} МиБ".replace("1276", "1 276"), "#ea580c"),
        ("Whisper large-v3-turbo", 1040.0, "1,04 ГБ", hb["ru20"]["whisper_turbo"]["max_pss_mib"], f"{hb['ru20']['whisper_turbo']['max_pss_mib']:.0f} МиБ".replace("2181", "2 181"), "#ea580c"),
    ]
    size_ram_rows.sort(key=lambda r: r[3])
    write_svg_size_and_ram(CHARTS / "06_size_and_ram.svg", size_ram_rows)

    # 07: Time to first visible text in paced stream on HONOR
    first_text_items = sorted(
        [
            ("zipformer-ru (29 МБ)", hb["ru20"]["zipformer_ru"]["first_text_paced_s"], "#64748b", ""),
            ("TinyASR live low_cpu (35 МБ)", hb["ru20"]["tinyasr_live_lowcpu"]["first_text_paced_s"], "#10b981", ""),
            ("TinyASR live default (35 МБ)", hb["ru20"]["tinyasr_live"]["first_text_paced_s"], "#059669", ""),
            ("GigaAM-ML-v2 INT8 (847 МБ)", 1.74, "#2563eb", ""),
            ("GigaAM-ML-v2 INT4 (578 МБ)", hb["ru20"]["gigaam_v2_int4"]["first_text_paced_s"], "#2563eb", ""),
            ("Nemotron 3.5 INT4 (560 мс)", 1.93, "#dc2626", ""),
            ("T-one (144 МБ, 8 кГц)", hb["ru20"]["t_one_ru"]["first_text_paced_s"], "#ca8a04", ""),
            ("Nemotron 3.5 INT4 (1120 мс)", 2.57, "#dc2626", ""),
        ],
        key=lambda x: x[1],
    )
    write_svg_first_text_timeline(CHARTS / "07_first_text_timeline.svg", first_text_items)

    # 08: Compact 2x2 real errors visual (short before -> after pills)
    write_svg_real_errors_visual(CHARTS / "08_real_errors_visual.svg")

    # 11: 6x5 risk matrix per ASR family
    write_svg_error_risk_matrix(CHARTS / "11_error_risk_matrix.svg")

    # 09: Multilingual heatmap (9 overlapping FLEURS languages x 5 engines)
    hm_langs = [(c, LANG_NAMES[c].capitalize()) for c in COMMON_9]
    hm_cols = [
        "ML-v2 INT8\n(HONOR)",
        "TinyASR\n(Linux)",
        "Gemma 4 E4B\n(без яз.)",
        "Google ASR\n(HONOR)",
        "Своя\nzipformer",
    ]
    hm_matrix = []
    for code in COMMON_9:
        pref = LANG_PREFIX[code]
        cids_55 = sorted(k for k in refs_55 if k.startswith(code + "_"))
        cids_nov = [f"{pref}_{i}" for i in range(5)]
        w_v2h = score_set(refs_55, v2_honor_55, cids_55)["wer"]
        w_tiny = score_set(refs_55, tiny_55, cids_55)["wer"] if tiny_55 and all(k in tiny_55 for k in cids_55) else None
        w_e4 = score_set(refs_nov_txt, {k: v["hyp"] for k, v in e4b.items()}, cids_nov)["wer"]
        w_sys = score_set(refs_nov_txt, {k: v["hyp"] for k, v in sys_h.items()}, cids_nov)["wer"] if all(k in sys_h for k in cids_nov) else None
        w_zf = score_set(refs_nov_txt, own_zf, cids_nov)["wer"] if all(k in own_zf for k in cids_nov) else None
        hm_matrix.append([w_v2h, w_tiny, w_e4, w_sys, w_zf])
    write_svg_multilingual_heatmap(CHARTS / "09_multilingual_heatmap.svg", hm_langs, hm_cols, hm_matrix)

    # 10: Decision flowchart
    write_svg_decision_flowchart(CHARTS / "10_decision_flowchart.svg")

    # Rasterize the SVGs to crisp 2x PNGs via headless Chrome
    svg_dims = [
        ("01_ru20_wer", 980, None),
        ("02_int8_vs_int4_11langs", 960, 470),
        ("03_honor_wer_vs_rtf", 1040, 560),
        ("04_int8_vs_int4_cold_stop", 960, 390),
        ("06_size_and_ram", 980, None),
        ("07_first_text_timeline", 960, None),
        ("08_real_errors_visual", 960, 456),
        ("09_multilingual_heatmap", 960, 446),
        ("10_decision_flowchart", 1000, 500),
        ("11_error_risk_matrix", 960, 396),
    ]
    print("Wrote:", HABR / "summary_tables.md")
    for stem, sw, sh in svg_dims:
        svg_p = CHARTS / f"{stem}.svg"
        png_p = CHARTS / f"{stem}.png"
        if sh is None:
            m_h = re.search(r'height="(\d+)"', svg_p.read_text(encoding="utf-8"))
            sh = int(m_h.group(1))
        render_svg_to_png(svg_p, png_p, sw, sh)
        print("Wrote:", svg_p.name, svg_p.stat().st_size, "B ->", png_p.name, png_p.stat().st_size, "B")


if __name__ == "__main__":
    main()
