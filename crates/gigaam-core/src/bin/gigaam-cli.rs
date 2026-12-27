//! CLI for verifying and benchmarking the GigaAM-v4 Rust backend.
//!
//! Single file:
//!   gigaam-cli --model-dir models/gigaam-v4-onnx --audio one.wav --threads 8 --runs 3
//! Corpus (many files, model loaded once, JSON for eval_corpus.py):
//!   gigaam-cli --model-dir models/gigaam-v4-onnx --audio a.wav --audio b.wav \
//!       --runs 1 --json-out corpus-rust.json

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use gigaam_core::features::N_MELS;
use gigaam_core::{GigaAm, MelFeatures, StreamingGigaAm};
use serde_json::json;

const USAGE: &str = "\
gigaam-cli — GigaAM-v4 ONNX backend check/benchmark

USAGE:
    gigaam-cli --model-dir <DIR> --audio <WAV> [--audio <WAV> ...] [OPTIONS]

OPTIONS:
    --model-dir <DIR>     Directory with v4_rnnt_encoder.onnx, v4_rnnt_advance.onnx and tokenizers
    --audio <WAV>         16 kHz WAV file; repeat the flag to run several files with one model load
    --threads <N>         ONNX Runtime intra-op threads (default: 8)
    --language <CODE>     Language for Multilingual v2 (e.g. en, kk; default: auto)
    --runs <N>            Timed runs per file (default: 3; one warmup before the first file)
    --dump-features <F>   Write raw f32 little-endian log-mel features (64 x frames) to this file
                          (single audio only)
    --json-out <F>        Write per-file timings and texts as JSON
    --streaming           Treat --model-dir as a streaming export (streaming.json + *stream*.onnx)
    --chunk-ms <N>        Audio packet size fed to the streaming model (default: 160)
    --print-partials      Print every non-empty streaming text update
    -h, --help            Print help
";

struct Args {
    model_dir: PathBuf,
    audio: Vec<PathBuf>,
    threads: usize,
    runs: usize,
    dump_features: Option<PathBuf>,
    json_out: Option<PathBuf>,
    streaming: bool,
    chunk_ms: u32,
    print_partials: bool,
    language: Option<String>,
}

fn parse_args() -> Result<Args> {
    let mut model_dir: Option<PathBuf> = None;
    let mut audio: Vec<PathBuf> = Vec::new();
    let mut threads = 8usize;
    let mut runs = 3usize;
    let mut dump_features = None;
    let mut json_out = None;
    let mut streaming = false;
    let mut chunk_ms = 160u32;
    let mut print_partials = false;
    let mut language = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            "--model-dir" => model_dir = Some(PathBuf::from(next_value(&mut args, &arg)?)),
            "--audio" => audio.push(PathBuf::from(next_value(&mut args, &arg)?)),
            "--threads" => threads = next_value(&mut args, &arg)?.parse()?,
            "--runs" => runs = next_value(&mut args, &arg)?.parse()?,
            "--dump-features" => dump_features = Some(PathBuf::from(next_value(&mut args, &arg)?)),
            "--json-out" => json_out = Some(PathBuf::from(next_value(&mut args, &arg)?)),
            "--streaming" => streaming = true,
            "--chunk-ms" => chunk_ms = next_value(&mut args, &arg)?.parse()?,
            "--print-partials" => print_partials = true,
            "--language" => language = Some(next_value(&mut args, &arg)?),
            other => bail!("unknown argument: {other}\n\n{USAGE}"),
        }
    }

    if audio.is_empty() {
        bail!("--audio is required\n\n{USAGE}");
    }
    if dump_features.is_some() && audio.len() != 1 {
        bail!("--dump-features requires exactly one --audio");
    }

    Ok(Args {
        model_dir: model_dir.context("--model-dir is required")?,
        audio,
        threads: threads.max(1),
        runs: runs.max(1),
        dump_features,
        json_out,
        streaming,
        chunk_ms: chunk_ms.max(1),
        print_partials,
        language,
    })
}

fn next_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String> {
    args.next()
        .with_context(|| format!("{flag} requires a value"))
}

/// Decode a WAV file to mono f32 samples; requires 16 kHz.
fn read_wav_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let mut reader =
        hound::WavReader::open(path).with_context(|| format!("open {}", path.display()))?;
    let spec = reader.spec();
    if spec.sample_rate != 16_000 {
        bail!(
            "{}: expected 16 kHz audio, got {} Hz (resample first)",
            path.display(),
            spec.sample_rate
        );
    }
    let channels = spec.channels as usize;
    let samples: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, _) => reader.samples::<f32>().collect::<Result<_, _>>()?,
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0))
            .collect::<Result<_, _>>()?,
        (hound::SampleFormat::Int, 24) => reader
            .samples::<i32>()
            .map(|s| s.map(|v| v as f32 / 8_388_608.0))
            .collect::<Result<_, _>>()?,
        (hound::SampleFormat::Int, 32) => reader
            .samples::<i32>()
            .map(|s| s.map(|v| v as f32 / 2_147_483_648.0))
            .collect::<Result<_, _>>()?,
        other => bail!("{}: unsupported WAV format {other:?}", path.display()),
    };

    if channels <= 1 {
        return Ok(samples);
    }
    Ok(samples
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect())
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    sorted[sorted.len() / 2]
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let audios: Vec<(PathBuf, Vec<f32>)> = args
        .audio
        .iter()
        .map(|path| Ok((path.clone(), read_wav_16k_mono(path)?)))
        .collect::<Result<_>>()?;

    if let Some(dump_path) = &args.dump_features {
        let feats = MelFeatures::compute(&audios[0].1)?;
        let mut bytes = Vec::with_capacity(feats.data.len() * 4);
        for value in &feats.data {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(dump_path, bytes)
            .with_context(|| format!("write {}", dump_path.display()))?;
        println!(
            "features: {N_MELS} x {} -> {}",
            feats.frames,
            dump_path.display()
        );
    }

    if args.streaming {
        return run_streaming(&args, &audios);
    }

    let load_started = Instant::now();
    let mut model = GigaAm::load(&args.model_dir, args.threads)?;
    let load_s = load_started.elapsed().as_secs_f64();

    let mut cases = Vec::with_capacity(audios.len());
    let mut warmed = false;
    for (index, (path, audio)) in audios.iter().enumerate() {
        let duration_s = audio.len() as f64 / 16_000.0;
        if !warmed {
            model
                .transcribe_with_language(audio, args.language.as_deref())
                .context("warmup transcription")?;
            warmed = true;
        }
        let mut timings = Vec::with_capacity(args.runs);
        let mut last = None;
        for _ in 0..args.runs {
            let started = Instant::now();
            let transcription = model.transcribe_with_language(audio, args.language.as_deref())?;
            timings.push(started.elapsed().as_secs_f64());
            last = Some(transcription);
        }
        let transcription = last.expect("at least one run");
        let median_s = median(&timings);
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("audio")
            .to_string();
        let rtf = duration_s / median_s.max(f64::EPSILON);
        println!(
            "[{}/{}] {} | {:.2}s | median {:.4}s | RTF {:.1}x",
            index + 1,
            audios.len(),
            name,
            duration_s,
            median_s,
            rtf
        );
        println!("  e2e: {}", transcription.e2e);
        println!("  raw: {}", transcription.raw);
        cases.push(json!({
            "audio": name,
            "path": path.to_string_lossy(),
            "duration_s": (duration_s * 1000.0).round() / 1000.0,
            "timings_s": timings.iter().map(|t| (t * 10000.0).round() / 10000.0).collect::<Vec<_>>(),
            "median_s": (median_s * 10000.0).round() / 10000.0,
            "rtf": (rtf * 10.0).round() / 10.0,
            "e2e": transcription.e2e,
            "raw": transcription.raw,
        }));
    }

    println!(
        "load: {load_s:.3}s | threads: {} | runs: {} | files: {}",
        args.threads,
        args.runs,
        audios.len()
    );

    if let Some(json_path) = &args.json_out {
        let report = json!({
            "model_dir": args.model_dir.to_string_lossy(),
            "threads": args.threads,
            "runs": args.runs,
            "load_seconds": (load_s * 1000.0).round() / 1000.0,
            "cases": cases,
        });
        if let Some(parent) = json_path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
        std::fs::write(json_path, serde_json::to_string_pretty(&report)? + "\n")
            .with_context(|| format!("write {}", json_path.display()))?;
        println!("JSON: {}", json_path.display());
    }
    Ok(())
}

fn run_streaming(args: &Args, audios: &[(PathBuf, Vec<f32>)]) -> Result<()> {
    let load_started = Instant::now();
    let mut model = StreamingGigaAm::load(&args.model_dir, args.threads)?;
    let load_s = load_started.elapsed().as_secs_f64();
    let chunk_samples = (16_000usize * args.chunk_ms as usize / 1000).max(1);
    let mut cases = Vec::with_capacity(audios.len());
    let mut warmed = false;

    for (index, (path, audio)) in audios.iter().enumerate() {
        let duration_s = audio.len() as f64 / 16_000.0;
        let run_once =
            |model: &mut StreamingGigaAm| -> Result<(String, usize, Vec<(f64, String)>)> {
                model.reset();
                let mut updates = Vec::new();
                for (chunk_index, chunk) in audio.chunks(chunk_samples).enumerate() {
                    let update = model.feed(chunk)?;
                    if !update.delta.is_empty() {
                        let t =
                            ((chunk_index + 1) * chunk_samples).min(audio.len()) as f64 / 16_000.0;
                        updates.push((t, update.delta));
                    }
                }
                let last = model.finish()?;
                if !last.delta.is_empty() {
                    let t = audio.len() as f64 / 16_000.0;
                    updates.push((t, last.delta));
                }
                let total = updates.len();
                Ok((last.text, total, updates))
            };
        if !warmed {
            let _ = run_once(&mut model).context("streaming warmup")?;
            warmed = true;
        }
        let mut timings = Vec::with_capacity(args.runs);
        let mut last = None;
        for _ in 0..args.runs {
            let started = Instant::now();
            let outcome = run_once(&mut model)?;
            timings.push(started.elapsed().as_secs_f64());
            last = Some(outcome);
        }
        let (text, updates_count, updates) = last.expect("at least one run");
        let median_s = median(&timings);
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("audio")
            .to_string();
        let rtf = duration_s / median_s.max(f64::EPSILON);
        println!(
            "[{}/{}] {} | {:.2}s | median {:.4}s | RTF {:.1}x | updates: {}",
            index + 1,
            audios.len(),
            name,
            duration_s,
            median_s,
            rtf,
            updates_count
        );
        println!("  e2e: {text}");
        if args.print_partials {
            for (t, delta) in &updates {
                println!("    t={t:.2}s delta={delta:?}");
            }
        }
        cases.push(json!({
            "audio": name,
            "path": path.to_string_lossy(),
            "duration_s": (duration_s * 1000.0).round() / 1000.0,
            "timings_s": timings.iter().map(|t| (t * 10000.0).round() / 10000.0).collect::<Vec<_>>(),
            "median_s": (median_s * 10000.0).round() / 10000.0,
            "rtf": (rtf * 10.0).round() / 10.0,
            "e2e": text,
            "raw": "",
            "updates": updates_count,
            "streaming": true,
        }));
    }

    println!(
        "load: {load_s:.3}s | threads: {} | runs: {} | files: {} | streaming: true | context: {}ms | chunk: {}ms",
        args.threads,
        args.runs,
        audios.len(),
        model.future_context_ms(),
        args.chunk_ms
    );

    if let Some(json_path) = &args.json_out {
        let report = json!({
            "model_dir": args.model_dir.to_string_lossy(),
            "streaming": true,
            "future_context_ms": model.future_context_ms(),
            "chunk_ms": args.chunk_ms,
            "threads": args.threads,
            "runs": args.runs,
            "load_seconds": (load_s * 1000.0).round() / 1000.0,
            "cases": cases,
        });
        if let Some(parent) = json_path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
        std::fs::write(json_path, serde_json::to_string_pretty(&report)? + "\n")
            .with_context(|| format!("write {}", json_path.display()))?;
        println!("JSON: {}", json_path.display());
    }
    Ok(())
}
