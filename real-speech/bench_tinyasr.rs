use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use tinyasr::{Event, Models, Options, Session, Transcription, Word};

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn read_wav_pcm16_16k_mono(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("{}: not a RIFF/WAVE file", path.display()));
    }
    let mut pos = 12usize;
    let mut fmt_ok = false;
    let mut samples: Option<Vec<f32>> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            return Err(format!("{}: truncated chunk {:?}", path.display(), id));
        }
        let chunk = &bytes[pos..pos + size];
        if id == b"fmt " {
            if size < 16 {
                return Err(format!("{}: fmt chunk too short", path.display()));
            }
            let audio_fmt = u16::from_le_bytes(chunk[0..2].try_into().unwrap());
            let channels = u16::from_le_bytes(chunk[2..4].try_into().unwrap());
            let sample_rate = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let bits = u16::from_le_bytes(chunk[14..16].try_into().unwrap());
            if audio_fmt != 1 || channels != 1 || sample_rate != 16_000 || bits != 16 {
                return Err(format!(
                    "{}: unsupported WAV format (fmt={audio_fmt}, ch={channels}, sr={sample_rate}, bits={bits})",
                    path.display()
                ));
            }
            fmt_ok = true;
        } else if id == b"data" {
            if !fmt_ok {
                return Err(format!("{}: data chunk before fmt chunk", path.display()));
            }
            let n = size / 2;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let s = i16::from_le_bytes([chunk[2 * i], chunk[2 * i + 1]]);
                out.push(s as f32 / 32768.0);
            }
            samples = Some(out);
            break;
        }
        pos += size + (size & 1);
    }
    samples.ok_or_else(|| format!("{}: missing data chunk", path.display()))
}

fn append_words(out: &mut String, words: &[Word]) {
    for w in words {
        if !out.is_empty() && !w.join {
            out.push(' ');
        }
        out.push_str(&w.text);
    }
}

fn join_words(words: &[Word]) -> String {
    let mut out = String::new();
    append_words(&mut out, words);
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 7 {
        eprintln!(
            "usage: {} <file|live> <vad.onnx> <model.tzf> <langs_csv_or_empty> <threads> <wav1> [wav2 ...]",
            args[0]
        );
        std::process::exit(2);
    }
    let mode = &args[1];
    if mode != "file" && mode != "live" {
        eprintln!("invalid mode: {mode} (expected file or live)");
        std::process::exit(2);
    }
    let vad_path = &args[2];
    let tzf_path = &args[3];
    let langs_arg = &args[4];
    let threads: usize = args[5].parse().expect("threads must be integer");
    let wavs = &args[6..];

    let lang_refs: Vec<&str> = langs_arg
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    let t0 = Instant::now();
    let mut models = Models::load_file(tzf_path, vad_path)
        .unwrap_or_else(|e| panic!("Models::load_file failed: {e}"));
    let load_sec = t0.elapsed().as_secs_f64();
    models.set_threads(threads);

    let model_langs: Vec<String> = models
        .langs()
        .into_iter()
        .map(json_escape)
        .collect();
    println!(
        "{{\"header\":true,\"tinyasr_version\":{},\"model_langs\":[{}],\"mode\":{},\"langs_arg\":{},\"threads\":{},\"load_sec\":{:.6}}}",
        tinyasr::version(),
        model_langs.join(","),
        json_escape(mode),
        json_escape(langs_arg),
        threads,
        load_sec
    );

    for wav in wavs {
        let p = Path::new(wav);
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or(wav);
        let pcm = read_wav_pcm16_16k_mono(p)
            .unwrap_or_else(|e| panic!("failed to read WAV: {e}"));
        let audio_sec = pcm.len() as f64 / 16_000.0;

        let ts = Instant::now();
        let hyp = if mode == "file" {
            let mut t = Transcription::new(&models, &lang_refs, 4);
            for chunk in pcm.chunks(16_000) {
                t.push(chunk);
            }
            t.finish();
            let mut all_words = Vec::new();
            for ws in &mut t {
                all_words.extend(ws);
            }
            join_words(&all_words)
        } else {
            let mut s = Session::new(&models, &lang_refs, Options::default());
            let mut all_words = Vec::new();
            for chunk in pcm.chunks(5_120) {
                for ev in s.push(chunk) {
                    match ev {
                        Event::Commit(ws) => all_words.extend(ws),
                        Event::Replace(ws) => all_words = ws,
                        _ => {}
                    }
                }
            }
            for ev in s.finish() {
                match ev {
                    Event::Commit(ws) => all_words.extend(ws),
                    Event::Replace(ws) => all_words = ws,
                    _ => {}
                }
            }
            join_words(&all_words)
        };
        let sec = ts.elapsed().as_secs_f64();

        println!(
            "{{\"clip\":{},\"audio_sec\":{:.6},\"sec\":{:.6},\"hyp\":{}}}",
            json_escape(stem),
            audio_sec,
            sec,
            json_escape(&hyp)
        );
    }
}
