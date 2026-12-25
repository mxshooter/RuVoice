//! GigaAM-v4 RNN-T (dual-head `e2e` + `raw`) ONNX Runtime backend for RuVoice.
//!
//! Pipeline: 16 kHz PCM -> log-mel features (64 bins) -> encoder ONNX graph
//! (`head_outputs` projections for both heads) -> advance ONNX graph (greedy
//! RNN-T decode to token ids) -> SentencePiece decode.
//!
//! No Python in the runtime: `ort` runs ONNX Runtime directly.

pub mod features;
pub mod streaming;

use std::path::Path;
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Context, Result};
use ort::environment::Environment;
use ort::inputs;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use sentencepiece_rs::SentencePieceProcessor;

pub use features::MelFeatures;
pub use streaming::{StreamUpdate, StreamingGigaAm};

/// Head order in the encoder `head_outputs` stack (`onnx_fc: [e2e, raw]`).
pub const HEAD_E2E: usize = 0;
pub const HEAD_RAW: usize = 1;
pub const NUM_HEADS: usize = 2;

/// `joint.enc.out_features` from the v4_rnnt config.
const JOINT_DIM: usize = 320;

/// Result for both heads. `e2e` has punctuation and casing, `raw` is plain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transcription {
    pub e2e: String,
    pub raw: String,
}

impl Transcription {
    pub fn head(&self, head: usize) -> &str {
        match head {
            HEAD_E2E => &self.e2e,
            HEAD_RAW => &self.raw,
            _ => "",
        }
    }
}

pub struct GigaAm {
    encoder: Session,
    advance: Session,
    /// Index 0 = e2e tokenizer, 1 = raw tokenizer.
    tokenizers: Vec<SentencePieceProcessor>,
    /// Width of the optional `language_vector` encoder input (GigaAM
    /// Multilingual v2); `None` for models without language conditioning.
    language_slots: Option<usize>,
}

/// Find the `{prefix}_encoder.onnx` file in a model directory and return its
/// prefix (`v4_rnnt`, `multilingual_v2_rnnt`, ...).
fn detect_model_prefix(dir: &Path) -> Result<String> {
    let mut prefixes: Vec<String> = std::fs::read_dir(dir)
        .with_context(|| format!("read model directory {}", dir.display()))?
        .filter_map(|entry| entry.ok())
        .filter(|entry| entry.path().is_file())
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            name.strip_suffix("_encoder.onnx").map(str::to_string)
        })
        .collect();
    prefixes.sort();
    match prefixes.len() {
        1 => Ok(prefixes.remove(0)),
        0 => bail!(
            "no '*_encoder.onnx' file in {} (export with scripts/gigaam/export_onnx.py)",
            dir.display()
        ),
        _ => bail!(
            "multiple encoder models in {}: {} (expected one bundle per directory)",
            dir.display(),
            prefixes.join(", ")
        ),
    }
}

/// GigaAM Multilingual v2 conditions the encoder on a per-slot language
/// vector. Slot 0 is "auto"; models without it have no such input.
fn encoder_language_slots(encoder: &Session) -> Result<Option<usize>> {
    let Some(input) = encoder
        .inputs()
        .iter()
        .find(|input| input.name() == "language_vector")
    else {
        return Ok(None);
    };
    let slots = input
        .dtype()
        .tensor_shape()
        .and_then(|shape| shape.last().copied())
        .filter(|&dim| dim > 0);
    match slots {
        Some(slots) => Ok(Some(slots as usize)),
        None => bail!("encoder input 'language_vector' has no static slot dimension"),
    }
}

/// ONNX Runtime allows only one environment per process; share it.
fn environment() -> Result<Environment> {
    static ENV: OnceLock<Environment> = OnceLock::new();
    if let Some(env) = ENV.get() {
        return Ok(env.clone());
    }
    let env = ort::init()
        .with_name("ruvoice")
        .build()
        .map_err(|e| anyhow!("init ONNX Runtime environment: {e}"))?;
    let _ = ENV.set(env.clone());
    Ok(env)
}

pub(crate) fn open_session(path: &Path, threads: usize) -> Result<Session> {
    let env = environment()?;
    let builder =
        Session::builder(&env).map_err(|e| anyhow!("create ONNX Runtime session builder: {e}"))?;
    let builder = builder
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("set ONNX optimization level: {e}"))?
        .with_intra_threads(threads.max(1))
        .map_err(|e| anyhow!("set ONNX intra-op threads: {e}"))?;
    let mut builder = builder;
    builder
        .commit_from_file(path)
        .map_err(|e| anyhow!("load {}: {e}", path.display()))
}

impl GigaAm {
    /// Load an exported GigaAM ONNX bundle from `model_dir` (the encoder,
    /// advance and tokenizer files are discovered by their shared prefix, so
    /// both `v4_rnnt` and `multilingual_v2_rnnt` bundles load the same way).
    pub fn load(model_dir: impl AsRef<Path>, threads: usize) -> Result<Self> {
        let dir = model_dir.as_ref();
        let prefix = detect_model_prefix(dir)?;
        let encoder = open_session(&dir.join(format!("{prefix}_encoder.onnx")), threads)?;
        let advance = open_session(&dir.join(format!("{prefix}_advance.onnx")), threads)?;
        let language_slots = encoder_language_slots(&encoder)?;

        let names = [
            format!("{prefix}_e2e_tokenizer.model"),
            format!("{prefix}_raw_tokenizer.model"),
        ];
        let tokenizers = names
            .iter()
            .map(|name| {
                let path = dir.join(name);
                SentencePieceProcessor::open(&path)
                    .map_err(|e| anyhow!("load tokenizer {}: {e}", path.display()))
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            encoder,
            advance,
            tokenizers,
            language_slots,
        })
    }

    /// Transcribe 16 kHz mono PCM in `[-1, 1]`; returns both heads.
    pub fn transcribe(&mut self, audio_16k: &[f32]) -> Result<Transcription> {
        let features = MelFeatures::compute(audio_16k)?;
        let frames = features.frames as i64;

        // --- encoder: [1, 64, T] + [1] -> encoded_len [1], head_outputs [2, 1, F, 320]
        let (enc_len, projected) = {
            let audio_ref = TensorRef::from_array_view((
                vec![1i64, features::N_MELS as i64, frames],
                features.data.as_slice(),
            ))?;
            let length = [frames];
            let len_ref = TensorRef::from_array_view((vec![1i64], length.as_slice()))?;
            let outputs = if let Some(slots) = self.language_slots {
                // Slot 0 is "auto": the multilingual model picks the language.
                let mut language = vec![0.0f32; slots];
                if slots > 0 {
                    language[0] = 1.0;
                }
                let language_ref =
                    TensorRef::from_array_view((vec![1i64, slots as i64], language.as_slice()))?;
                self.encoder.run(inputs![
                    "audio_signal" => audio_ref,
                    "length" => len_ref,
                    "language_vector" => language_ref
                ])?
            } else {
                self.encoder.run(inputs![
                    "audio_signal" => audio_ref,
                    "length" => len_ref
                ])?
            };

            let (_shape, encoded_len) = outputs["encoded_len"].try_extract_tensor::<i64>()?;
            let enc_len = *encoded_len
                .first()
                .context("encoder returned no encoded_len")?;
            if enc_len <= 0 {
                bail!("encoder returned empty sequence (encoded_len={enc_len})");
            }
            let (_shape, data) = outputs["head_outputs"].try_extract_tensor::<f32>()?;
            let expected = NUM_HEADS * enc_len as usize * JOINT_DIM;
            if data.len() != expected {
                bail!(
                    "unexpected encoder output size: {} floats, expected {expected}",
                    data.len()
                );
            }
            (enc_len, data.to_vec())
        };

        // --- advance: projected [2, 1, F, 320] + lengths [1] -> tokens [steps, 2, 1]
        let tokens = {
            let projected_ref = TensorRef::from_array_view((
                vec![NUM_HEADS as i64, 1i64, enc_len, JOINT_DIM as i64],
                projected.as_slice(),
            ))?;
            let lengths = [enc_len];
            let lengths_ref = TensorRef::from_array_view((vec![1i64], lengths.as_slice()))?;
            let outputs = self.advance.run(inputs![
                "projected" => projected_ref,
                "lengths" => lengths_ref
            ])?;
            let (_shape, data) = outputs["tokens"].try_extract_tensor::<i64>()?;
            data.to_vec()
        };

        if tokens.len() % NUM_HEADS != 0 {
            bail!(
                "unexpected advance output size: {} tokens (not divisible by {NUM_HEADS})",
                tokens.len()
            );
        }
        let steps = tokens.len() / NUM_HEADS; // batch is always 1
        let mut decoded = Vec::with_capacity(NUM_HEADS);
        for tokenizer in &self.tokenizers {
            let ids: Vec<usize> = (0..steps)
                .map(|step| tokens[step * NUM_HEADS + decoded.len()])
                .filter(|&id| id >= 0)
                .map(|id| id as usize)
                .collect();
            let text = tokenizer
                .decode_ids(&ids)
                .map_err(|e| anyhow!("tokenizer decode failed: {e}"))?;
            decoded.push(text);
        }

        let mut iter = decoded.into_iter();
        let e2e = iter.next().unwrap_or_default();
        let raw = iter.next().unwrap_or_default();
        Ok(Transcription { e2e, raw })
    }
}
