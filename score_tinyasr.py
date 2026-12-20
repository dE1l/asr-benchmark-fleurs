#!/usr/bin/env python3
"""Score TinyASR evaluation outputs (data/tinyasr_eval.json)
using the exact same WER, space-stripped CER, aligned-boundary Unicode Punct F1,
and >30%-Latin heuristic as build_habr_assets.py.

Usage:
  python3 score_tinyasr.py
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
TINY_JSON = DATA / "tinyasr_eval.json"
RU20_REFS = DATA / "november" / "ru20" / "fleurs_ru20_refs.json"
CODEX_HONOR_10 = DATA / "honor-speech-results.json"
V2_INT4_55 = DATA / "gigaam_v2_int4_corpus55.jsonl"
V4_JSON = DATA / "gigaam_v4_ru20.json"

ALL_11 = ["ru", "it", "es", "de", "kk", "ky", "uz", "en", "fr", "pl", "pt"]
LANG_PREFIX = {
    "de": "de_de", "en": "en_us", "es": "es_419", "fr": "fr_fr", "it": "it_it",
    "kk": "kk_kz", "ky": "ky_kg", "pl": "pl_pl", "pt": "pt_br", "ru": "ru_ru", "uz": "uz_uz",
}
SHOWCASE = ["ru_ru_1", "ru_ru_11", "ru_ru_12", "ru_ru_13", "it_it_1", "uz_uz_3"]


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
    text = unicodedata.normalize("NFKC", text)
    word_pat = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)
    words: list[str] = []
    bounds: list[str] = []
    pos = 0
    for m in word_pat.finditer(text):
        gap = text[pos:m.start()]
        bounds.append("".join(c for c in gap if unicodedata.category(c)[0] == "P"))
        words.append(norm_word_keep_inner(m.group(0)))
        pos = m.end()
    bounds.append("".join(c for c in text[pos:] if unicodedata.category(c)[0] == "P"))
    return words, bounds


def align_words(ref: list[str], hyp: list[str]) -> list[tuple[int, int]]:
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prow = dp[i], dp[i - 1]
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
    rw, rb = tokenize_with_punct(ref_text)
    hw, hb = tokenize_with_punct(hyp_text)
    pairs = align_words(rw, hw)
    checked_bounds: list[tuple[str, str]] = []
    if pairs and pairs[0] == (0, 0):
        checked_bounds.append((rb[0], hb[0]))
    for (ri1, hi1), (ri2, hi2) in zip(pairs, pairs[1:]):
        if ri2 == ri1 + 1 and hi2 == hi1 + 1:
            checked_bounds.append((rb[ri2], hb[hi2]))
    if pairs and pairs[-1] == (len(rw) - 1, len(hw) - 1):
        checked_bounds.append((rb[-1], hb[-1]))
    tp = fp = fn = 0
    for rp, hp in checked_bounds:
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
        r, h = refs[cid], hyps[cid]
        rn, hn = norm(r).split(), norm(h).split()
        w_err += edit_distance(rn, hn)
        w_tot += len(rn)
        rc, hc = list(norm(r).replace(" ", "")), list(norm(h).replace(" ", ""))
        c_err += edit_distance(rc, hc)
        c_tot += len(rc)
        a, b, c_, al, tb = punct_counts(r, h)
        tp += a; fp += b; fn += c_; aligned += al; total_b += tb
        if has_marks(h):
            with_marks += 1
        if len(h) > 0 and len(re.findall(r"[a-z]", h.lower())) > 0.3 * len(h):
            en_trans += 1
    denom = 2 * tp + fp + fn
    f1 = (2 * tp / denom) if denom else None
    return {
        "clips": len(clip_ids),
        "w_err": w_err, "w_tot": w_tot, "wer": 100.0 * w_err / w_tot if w_tot else None,
        "c_err": c_err, "c_tot": c_tot, "cer": 100.0 * c_err / c_tot if c_tot else None,
        "punct_f1": 100.0 * f1 if f1 is not None else None,
        "aligned": aligned, "boundaries": total_b,
        "with_marks": with_marks, "en_trans": en_trans,
    }


def load_jsonl_hyps(p: Path) -> dict[str, str]:
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            o = json.loads(line)
            if "clip" in o:
                out[o["clip"].removesuffix(".wav")] = o["text"].strip()
    return out


def fmt_pct(v: float | None) -> str:
    return "—" if v is None else f"{v:.1f}%"


def main() -> None:
    d = json.loads(TINY_JSON.read_text(encoding="utf-8"))
    meta = d["meta"]
    print("=== META ===")
    print(f"repo={meta['repo']} commit={meta['git_commit']} tinyasr_v={meta['tinyasr_version']} rustc={meta['rustc_version']}")
    print(f"cpu={meta['cpu']} threads={meta['threads']} beam={meta['beam']} vad_gz={meta['vad_gz_bytes']}B vad_raw={meta['vad_raw_bytes']}B")
    for p, info in meta["models"].items():
        print(f"  pack {p:14s}: gz={info['gz_bytes']/1024/1024:.2f} MiB, raw={info['raw_bytes']/1024/1024:.2f} MiB, load={info['load_sec']:.3f}s, langs={info['langs']}")

    ru20_raw = json.loads(RU20_REFS.read_text(encoding="utf-8"))
    ru20_ids = sorted(ru20_raw.keys(), key=lambda s: int(s.rsplit("_", 1)[1]))
    ru20_refs = {k: ru20_raw[k]["ref"] for k in ru20_ids}

    print("\n=== RU20 (389 words) ===")
    for key in ["ru20_file", "ru20_live", "ru20_auto"]:
        clips = d[key]
        hyps = {k: clips[k]["hyp"] for k in ru20_ids}
        s = score_set(ru20_refs, hyps, ru20_ids)
        tot_sec = sum(clips[k]["sec"] for k in ru20_ids)
        tot_aud = sum(clips[k]["audio_sec"] for k in ru20_ids)
        rtf = tot_sec / tot_aud if tot_aud else 0.0
        print(
            f"{key:10s}: WER={fmt_pct(s['wer'])} ({s['w_err']}/{s['w_tot']}), "
            f"CER={fmt_pct(s['cer'])} ({s['c_err']}/{s['c_tot']}), "
            f"F1={fmt_pct(s['punct_f1'])} ({s['aligned']}/{s['boundaries']}), "
            f"marks={s['with_marks']}/20, trans={s['en_trans']}/20, "
            f"dec={tot_sec:.2f}s / {tot_aud:.2f}s (RTF={rtf:.4f}, {1/rtf:.1f}x RT)"
        )

    if CODEX_HONOR_10.exists():
        h10_warm = {r["clip"]: r for r in json.loads(CODEX_HONOR_10.read_text(encoding="utf-8")) if r["phase"] == "warm"}
        refs55 = {k: v["ref"] for k, v in h10_warm.items()}
        v2_h8 = {k: v["hyp"] for k, v in h10_warm.items()}
        v2_i4 = load_jsonl_hyps(V2_INT4_55) if V2_INT4_55.exists() else {}
        tiny55 = {k: v["hyp"] for k, v in d["corpus55_file"].items()}

        print("\n=== 55-CLIP 11-LANG CORPUS (1,210 words) ===")
        print(f"{'lang':4s} {'TinyWER':>14s} {'TinyCER':>7s} {'TinyF1':>7s} {'RTF':>7s} | {'v2H8':>7s} {'v2I4L':>7s}")
        all_ids = []
        tot_t_sec = tot_t_aud = 0.0
        for lang in ALL_11:
            ids = [f"{LANG_PREFIX[lang]}_{i}" for i in range(5)]
            all_ids.extend(ids)
            st = score_set(refs55, tiny55, ids)
            sh = score_set(refs55, v2_h8, ids)
            si = score_set(refs55, v2_i4, ids) if v2_i4 else None
            ls = sum(d["corpus55_file"][k]["sec"] for k in ids)
            la = sum(d["corpus55_file"][k]["audio_sec"] for k in ids)
            tot_t_sec += ls; tot_t_aud += la
            print(
                f"{lang:4s} {fmt_pct(st['wer']):>6s} ({st['w_err']:2d}/{st['w_tot']:3d}) "
                f"{fmt_pct(st['cer']):>7s} {fmt_pct(st['punct_f1']):>7s} {ls/la:7.4f} | "
                f"{fmt_pct(sh['wer']):>7s} {fmt_pct(si['wer']) if si else '—':>7s}"
            )
        st_all = score_set(refs55, tiny55, all_ids)
        sh_all = score_set(refs55, v2_h8, all_ids)
        si_all = score_set(refs55, v2_i4, all_ids) if v2_i4 else None
        print(
            f"ALL  {fmt_pct(st_all['wer']):>6s} ({st_all['w_err']:2d}/{st_all['w_tot']:4d}) "
            f"{fmt_pct(st_all['cer']):>7s} {fmt_pct(st_all['punct_f1']):>7s} {tot_t_sec/tot_t_aud:7.4f} | "
            f"{fmt_pct(sh_all['wer']):>7s} {fmt_pct(si_all['wer']) if si_all else '—':>7s}"
        )
        print(f"Total 55-clip: dec={tot_t_sec:.2f}s / {tot_t_aud:.2f}s ({tot_t_aud/tot_t_sec:.1f}x RT), F1 bounds={st_all['aligned']}/{st_all['boundaries']}")

        en_ids = [f"en_us_{i}" for i in range(5)]
        st_en = score_set(refs55, tiny55, en_ids)
        v4_en_str = ""
        if V4_JSON.exists():
            v4 = json.loads(V4_JSON.read_text(encoding="utf-8"))
            v4_en_hyps = {k: v["hyp"] for k, v in v4.get("en5", {}).items()}
            if len(v4_en_hyps) == 5:
                sv4 = score_set(refs55, v4_en_hyps, en_ids)
                v4_en_str = f" | GigaAM v4: WER={fmt_pct(sv4['wer'])} ({sv4['w_err']}/{sv4['w_tot']}), CER={fmt_pct(sv4['cer'])}, F1={fmt_pct(sv4['punct_f1'])} ({sv4['aligned']}/{sv4['boundaries']})"
        print(f"\n=== EN5 (104 words) ===\nTinyASR (en-ru-uk): WER={fmt_pct(st_en['wer'])} ({st_en['w_err']}/{st_en['w_tot']}), CER={fmt_pct(st_en['cer'])} ({st_en['c_err']}/{st_en['c_tot']}), F1={fmt_pct(st_en['punct_f1'])} ({st_en['aligned']}/{st_en['boundaries']}){v4_en_str}")

        print("\n=== SHOWCASE TRANSCRIPTS ===")
        for cid in SHOWCASE:
            ref = ru20_refs[cid] if cid in ru20_refs else refs55[cid]
            print(f"\n[{cid}]\n  REF : {ref}")
            if cid in d["ru20_file"]:
                print(f"  FILE: {d['ru20_file'][cid]['hyp']}")
                print(f"  LIVE: {d['ru20_live'][cid]['hyp']}")
                print(f"  AUTO: {d['ru20_auto'][cid]['hyp']}")
            else:
                print(f"  FILE: {d['corpus55_file'][cid]['hyp']}")
    else:
        print(f"\n[WARN] {CODEX_HONOR_10} not found — skipping 55-clip scoring.")

    ext_path = DATA / "tinyasr_ext_eval.json"
    if ext_path.exists():
        import statistics
        ext = json.loads(ext_path.read_text(encoding="utf-8"))
        em = ext["meta"]
        print(f"\n=== EXTENDED TESTS ({ext_path.name}) ===")
        print(f"tinylid: gz={em['tinylid_gz_bytes']/1024/1024:.2f} MiB, raw={em['tinylid_raw_bytes']/1024/1024:.2f} MiB, langs={em['tinylid_num_langs']}, load={em['tinylid_load_sec']*1000:.1f} ms")
        for lbl, rows, exp_fn in [
            ("ru20", ext["lid_ru20"], lambda k: "ru"),
            ("corp55", ext["lid_corp55"], lambda k: k.split("_", 1)[0]),
            ("uk5", ext["lid_uk5"], lambda k: "uk"),
            ("ur5", ext["lid_ur5"], lambda k: "ur"),
        ]:
            ok = sum(1 for k, r in rows.items() if r["top"][0][0] == exp_fn(k))
            med = statistics.median(r["sec"] * 1000.0 for r in rows.values())
            print(f"  LID {lbl:6s}: {ok}/{len(rows)} ({100*ok/len(rows):.1f}%), median={med:.1f} ms")
        la = ext["ru20_lid_asr"]
        sla = score_set(ru20_refs, {k: la[k]["hyp"] for k in ru20_ids}, ru20_ids)
        t_la = sum(la[k]["lid_sec"] + la[k]["asr_sec"] for k in ru20_ids)
        t_aud = sum(la[k]["audio_sec"] for k in ru20_ids)
        print(f"  ru20_lid_asr: WER={fmt_pct(sla['wer'])} ({sla['w_err']}/{sla['w_tot']}), CER={fmt_pct(sla['cer'])}, F1={fmt_pct(sla['punct_f1'])} ({sla['aligned']}/{sla['boundaries']}), dec={t_la:.2f}s (RTF={t_la/t_aud:.4f}, {t_aud/t_la:.1f}x RT)")
        for mn in ["file_beam1", "live_clock", "live_lowcpu"]:
            mp = ext["ru20_modes"][mn]
            sm = score_set(ru20_refs, {k: mp[k]["hyp"] for k in ru20_ids}, ru20_ids)
            tm = sum(mp[k]["sec"] for k in ru20_ids)
            am = sum(mp[k]["audio_sec"] for k in ru20_ids)
            print(f"  {mn:12s}: WER={fmt_pct(sm['wer'])} ({sm['w_err']}/{sm['w_tot']}), CER={fmt_pct(sm['cer'])}, F1={fmt_pct(sm['punct_f1'])} ({sm['aligned']}/{sm['boundaries']}), dec={tm:.2f}s (RTF={tm/am:.4f}, {am/tm:.1f}x RT)")
        fl_path = DATA / "november" / "fleurs_refs.json"
        if fl_path.exists():
            fl_refs = {k: v["ref"] for k, v in json.loads(fl_path.read_text(encoding="utf-8")).items()}
            for nm, pref, grp in [("uk5", "uk_ua", ext["uk5_file"]), ("ur5", "ur_pk", ext["ur5_file"])]:
                ids = [f"{pref}_{i}" for i in range(5)]
                sg = score_set(fl_refs, {k: grp[k]["hyp"] for k in ids}, ids)
                tg = sum(grp[k]["sec"] for k in ids)
                ag = sum(grp[k]["audio_sec"] for k in ids)
                print(f"  {nm:12s}: WER={fmt_pct(sg['wer'])} ({sg['w_err']}/{sg['w_tot']}), CER={fmt_pct(sg['cer'])}, F1={fmt_pct(sg['punct_f1'])} ({sg['aligned']}/{sg['boundaries']}), dec={tg:.2f}s (RTF={tg/ag:.4f}, {ag/tg:.1f}x RT)")


    honor_path = DATA / "tinyasr_honor_eval.json"
    if honor_path.exists():
        hd = json.loads(honor_path.read_text(encoding="utf-8"))
        hm = hd["meta"]
        print(f"\n=== HONOR PAD 10 ({honor_path.name}) ===")
        print(f"device={hm['device']} arch={hm['arch']} threads={hm['threads']}")
        for mn in ["tinyasr_file", "tinyasr_file_beam1", "tinyasr_live_lowcpu", "tinyasr_live", "tinyasr_live_lowcpu_paced", "tinyasr_live_paced", "tinylid_ru20"]:
            if mn not in hd["modes"]:
                continue
            obj = hd["modes"][mn]
            hdr, rows = obj["header"], obj["clips"]
            max_pss = max(r["pss_kib"] for r in rows) / 1024.0
            if mn == "tinylid_ru20":
                ok = sum(r["top_lang"] == "ru" for r in rows)
                med = statistics.median(r["decode_sec"] * 1000.0 for r in rows)
                print(f"  {mn:24s}: {ok}/{len(rows)}, init={hdr['session_init_s']*1000:.1f} ms, med={med:.1f} ms, max_pss={max_pss:.1f} MiB")
            elif mn in ("tinyasr_live_lowcpu_paced", "tinyasr_live_paced"):
                fts = sorted(r["first_text_s"] for r in rows)
                extra = ""
                if all("first_commit_s" in r for r in rows):
                    fcs = sorted(r["first_commit_s"] for r in rows)
                    extra = f", first_commit={[round(x, 2) for x in fcs]}, commit_med={statistics.median(fcs):.2f}s"
                print(f"  {mn:24s}: init={hdr['session_init_s']:.3f}s, first_text={[round(x, 2) for x in fts]}, med={statistics.median(fts):.2f}s{extra}, max_pss={max_pss:.1f} MiB")
            else:
                sm = score_set(ru20_refs, {r["clip"]: r["hyp"] for r in rows}, ru20_ids)
                tm = sum(r["decode_sec"] for r in rows)
                am = sum(r["audio_sec"] for r in rows)
                print(
                    f"  {mn:24s}: WER={fmt_pct(sm['wer'])} ({sm['w_err']}/{sm['w_tot']}), "
                    f"CER={fmt_pct(sm['cer'])}, F1={fmt_pct(sm['punct_f1'])} ({sm['aligned']}/{sm['boundaries']}), "
                    f"init={hdr['session_init_s']:.3f}s, dec={tm:.2f}s/{am:.2f}s (RTF={tm/am:.4f}, {am/tm:.1f}x RT), max_pss={max_pss:.1f} MiB"
                )

if __name__ == "__main__":
    main()
