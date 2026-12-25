//! Chunked (streaming) GigaAM-v4 inference on ONNX Runtime.
//!
//! Mirrors GigaAM's `GigaAMStreaming` with the ONNX export produced by
//! `scripts/gigaam/export_onnx.py --streaming --context-ms <160|320|640>`:
//!
//! 16 kHz PCM -> non-overlapping log-mel frames (10 ms hop, `center=false`)
//! -> packets of `subsampling * chunk_size` frames (16 frames = 160 ms)
//! -> streaming frontend ONNX (4 cached tensors)
//! -> encoder step ONNX (54 cached tensors: attention/conv/position states)
//! -> greedy RNN-T decode of the emitted frames (`e2e` decoder + joint)
//! -> incremental SentencePiece text (same publication rule as upstream).
//!
//! Only the `e2e` head is decoded; `raw` needs a second decoder/joint pair and
//! is not used by live preview.

use std::borrow::Cow;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use ort::session::{Session, SessionInputValue};
use ort::value::TensorRef;
use sentencepiece_rs::SentencePieceProcessor;
use serde_json::Value;

use crate::features::{MelFeatures, HOP_LENGTH, N_FFT, N_MELS};
use crate::open_session;

const ENCODER_DIM: usize = 768;
const PRED_DIM: usize = 320;
const MAX_SYMBOLS_PER_STEP: usize = 10;
/// `num_classes - 1` for GigaAM-v4 RNN-T (joint vocab is 1025).
const DEFAULT_BLANK_ID: i64 = 1024;

/// Result of one `feed`/`finish` call.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamUpdate {
    /// Newly published text since the previous update.
    pub delta: String,
    /// Full text published so far.
    pub text: String,
    /// `true` for the final update returned by [`StreamingGigaAm::finish`].
    pub is_final: bool,
}

pub struct StreamingGigaAm {
    frontend: Session,
    step: Session,
    decoder: Session,
    joint: Session,
    tokenizer: SentencePieceProcessor,

    /// Encoder frames per step (`future_context_ms / frame_shift_ms`).
    chunk_size: usize,
    /// Mel frames per step (`subsampling_factor * chunk_size`).
    chunk_mel_frames: usize,

    front_shapes: Vec<Vec<i64>>,
    front_states: Vec<Vec<f32>>,
    cache_shapes: Vec<Vec<i64>>,
    caches: Vec<Vec<f32>>,
    position: i64,
    cache_valid: i64,

    audio_buf: Vec<f32>,
    pending: Vec<[f32; N_MELS]>,

    // Greedy RNN-T decoder state for the e2e head.
    tokens: Vec<i64>,
    published: String,
    previous: Option<i64>,
    hidden: Option<(Vec<f32>, Vec<f32>)>,
    prediction: Option<Vec<f32>>,
    prediction_hidden: Option<(Vec<f32>, Vec<f32>)>,
    blank_id: i64,

    finished: bool,
}

fn parse_state_shapes(meta: &Value, field: &str) -> Result<Vec<Vec<i64>>> {
    let entries = meta
        .get(field)
        .and_then(Value::as_array)
        .with_context(|| format!("streaming.json: missing '{field}'"))?;
    let mut shapes = Vec::with_capacity(entries.len());
    for entry in entries {
        if let Some(dtype) = entry.get("dtype").and_then(Value::as_str) {
            if dtype != "float32" {
                bail!("streaming.json: unsupported state dtype '{dtype}' in '{field}'");
            }
        }
        let shape = entry
            .get("shape")
            .and_then(Value::as_array)
            .with_context(|| format!("streaming.json: '{field}' entry without shape"))?
            .iter()
            .map(|d| d.as_i64().context("streaming.json: non-integer shape dim"))
            .collect::<Result<Vec<_>>>()?;
        shapes.push(shape);
    }
    Ok(shapes)
}

fn numel(shape: &[i64]) -> usize {
    shape.iter().map(|&d| d.max(0) as usize).product()
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, &value) in values.iter().enumerate() {
        if value > best_value {
            best_value = value;
            best = index;
        }
    }
    best
}

impl StreamingGigaAm {
    /// Load a streaming export directory (`streaming.json`, frontend/step and
    /// e2e decoder/joint graphs plus the e2e tokenizer).
    pub fn load(model_dir: impl AsRef<Path>, threads: usize) -> Result<Self> {
        let dir = model_dir.as_ref();
        let manifest_path = dir.join("streaming.json");
        let text = std::fs::read_to_string(&manifest_path)
            .with_context(|| format!("read {}", manifest_path.display()))?;
        let manifest: Value = serde_json::from_str(&text)
            .with_context(|| format!("parse {}", manifest_path.display()))?;

        let prefix = manifest
            .get("model_name")
            .and_then(Value::as_str)
            .context("streaming.json: missing model_name")?
            .to_string();
        let future_context_ms = manifest
            .get("future_context_ms")
            .and_then(Value::as_f64)
            .context("streaming.json: missing future_context_ms")?;
        let frame_shift_ms = manifest
            .get("frame_shift_ms")
            .and_then(Value::as_f64)
            .context("streaming.json: missing frame_shift_ms")?;
        let subsampling = manifest
            .get("subsampling_factor")
            .and_then(Value::as_u64)
            .context("streaming.json: missing subsampling_factor")?
            as usize;
        let chunk_size = (future_context_ms / frame_shift_ms).round() as usize;
        if chunk_size == 0 || subsampling == 0 {
            bail!(
                "invalid streaming geometry: context={future_context_ms}ms shift={frame_shift_ms}ms sub={subsampling}"
            );
        }

        let frontend_meta = manifest
            .get("frontend")
            .context("streaming.json: missing frontend")?;
        let frontend_file = frontend_meta
            .get("file")
            .and_then(Value::as_str)
            .context("streaming.json: missing frontend.file")?;
        let step_file = manifest
            .pointer("/step/file")
            .and_then(Value::as_str)
            .context("streaming.json: missing step.file")?;
        let front_shapes = parse_state_shapes(frontend_meta, "states")?;
        let cache_shapes = parse_state_shapes(&manifest, "states")?;

        let frontend = open_session(&dir.join(frontend_file), threads)?;
        let step = open_session(&dir.join(step_file), threads)?;
        let decoder = open_session(&dir.join(format!("{prefix}_e2e_decoder.onnx")), threads)?;
        let joint = open_session(&dir.join(format!("{prefix}_e2e_joint.onnx")), threads)?;
        let tokenizer_path = dir.join(format!("{prefix}_e2e_tokenizer.model"));
        let tokenizer = SentencePieceProcessor::open(&tokenizer_path)
            .map_err(|e| anyhow!("load tokenizer {}: {e}", tokenizer_path.display()))?;

        let front_states = front_shapes
            .iter()
            .map(|shape| vec![0.0f32; numel(shape)])
            .collect();
        let caches = cache_shapes
            .iter()
            .map(|shape| vec![0.0f32; numel(shape)])
            .collect();

        Ok(Self {
            frontend,
            step,
            decoder,
            joint,
            tokenizer,
            chunk_size,
            chunk_mel_frames: subsampling * chunk_size,
            front_shapes,
            front_states,
            cache_shapes,
            caches,
            position: 0,
            cache_valid: 0,
            audio_buf: Vec::new(),
            pending: Vec::new(),
            tokens: Vec::new(),
            published: String::new(),
            previous: None,
            hidden: None,
            prediction: None,
            prediction_hidden: None,
            blank_id: 0,
            finished: false,
        })
    }

    /// Context (lookahead) in milliseconds this export was produced with.
    pub fn future_context_ms(&self) -> usize {
        self.chunk_size * 40
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Reset all recurrent state for a new utterance without reloading models.
    pub fn reset(&mut self) {
        for (state, shape) in self.front_states.iter_mut().zip(&self.front_shapes) {
            state.clear();
            state.resize(numel(shape), 0.0);
        }
        for (state, shape) in self.caches.iter_mut().zip(&self.cache_shapes) {
            state.clear();
            state.resize(numel(shape), 0.0);
        }
        self.position = 0;
        self.cache_valid = 0;
        self.audio_buf.clear();
        self.pending.clear();
        self.tokens.clear();
        self.published.clear();
        self.previous = None;
        self.hidden = None;
        self.prediction = None;
        self.prediction_hidden = None;
        self.blank_id = 0;
        self.finished = false;
    }

    /// Feed 16 kHz mono PCM (any packet size; internally buffered).
    pub fn feed(&mut self, samples: &[f32]) -> Result<StreamUpdate> {
        if self.finished {
            return Ok(StreamUpdate {
                delta: String::new(),
                text: self.published.clone(),
                is_final: true,
            });
        }
        if !samples.is_empty() {
            self.push_audio(samples)?;
        }
        while self.pending.len() >= self.chunk_mel_frames {
            let rest = self.pending.split_off(self.chunk_mel_frames);
            let chunk = std::mem::replace(&mut self.pending, rest);
            let (encoded, frames) = self.process_chunk(&chunk, self.chunk_mel_frames)?;
            self.decode_frames(&encoded, frames)?;
        }
        let delta = self.publish(false)?;
        Ok(StreamUpdate {
            delta,
            text: self.published.clone(),
            is_final: false,
        })
    }

    /// Flush the remaining buffered audio and publish the final text.
    pub fn finish(&mut self) -> Result<StreamUpdate> {
        if self.finished {
            return Ok(StreamUpdate {
                delta: String::new(),
                text: self.published.clone(),
                is_final: true,
            });
        }
        if !self.pending.is_empty() {
            let valid = self.pending.len();
            let physical = valid.div_ceil(self.chunk_mel_frames) * self.chunk_mel_frames;
            let mut chunk = std::mem::take(&mut self.pending);
            chunk.resize(physical, [0.0f32; N_MELS]);
            let (encoded, frames) = self.process_chunk(&chunk, valid)?;
            self.decode_frames(&encoded, frames)?;
        }
        self.finished = true;
        let delta = self.publish(true)?;
        Ok(StreamUpdate {
            delta,
            text: self.published.clone(),
            is_final: true,
        })
    }

    fn push_audio(&mut self, samples: &[f32]) -> Result<()> {
        self.audio_buf.extend_from_slice(samples);
        while self.audio_buf.len() >= N_FFT {
            let features = MelFeatures::compute(&self.audio_buf)?;
            for t in 0..features.frames {
                let mut frame = [0.0f32; N_MELS];
                for (m, slot) in frame.iter_mut().enumerate() {
                    *slot = features.data[m * features.frames + t];
                }
                self.pending.push(frame);
            }
            self.audio_buf.drain(..features.frames * HOP_LENGTH);
        }
        Ok(())
    }

    /// Run the frontend and encoder step for one packet of mel frames.
    /// `valid_mel` is the number of real (unpadded) frames in `mel_frames`.
    fn process_chunk(
        &mut self,
        mel_frames: &[[f32; N_MELS]],
        valid_mel: usize,
    ) -> Result<(Vec<f32>, usize)> {
        let n = mel_frames.len();
        let mut mel = vec![0.0f32; N_MELS * n];
        for (t, frame) in mel_frames.iter().enumerate() {
            for (m, &value) in frame.iter().enumerate() {
                mel[m * n + t] = value;
            }
        }
        let mel_ref =
            TensorRef::from_array_view((vec![1i64, N_MELS as i64, n as i64], mel.as_slice()))?;
        let len_value = [valid_mel as i64];
        let len_ref = TensorRef::from_array_view((vec![1i64], len_value.as_slice()))?;

        let front_states = std::mem::take(&mut self.front_states);
        let front_shapes = std::mem::take(&mut self.front_shapes);
        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(2 + front_states.len());
        inputs.push(("features".into(), mel_ref.into()));
        inputs.push(("feature_lengths".into(), len_ref.into()));
        for (i, (shape, data)) in front_shapes.iter().zip(front_states.iter()).enumerate() {
            let view = TensorRef::from_array_view((shape.clone(), data.as_slice()))?;
            inputs.push((format!("front_{i}").into(), view.into()));
        }
        let front_outputs = match self.frontend.run(inputs) {
            Ok(outputs) => outputs,
            Err(error) => {
                self.front_states = front_states;
                self.front_shapes = front_shapes;
                return Err(anyhow!("stream frontend run failed: {error}"));
            }
        };

        let pre_data = front_outputs["pre_encoded"]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("stream frontend pre_encoded: {e}"))?
            .1
            .to_vec();
        let pre_valid = front_outputs["encoded_lengths"]
            .try_extract_tensor::<i64>()
            .map_err(|e| anyhow!("stream frontend encoded_lengths: {e}"))?
            .1
            .first()
            .copied()
            .unwrap_or(0);
        let mut next_front_states = Vec::with_capacity(front_states.len());
        let mut next_front_shapes = Vec::with_capacity(front_states.len());
        for i in 0..front_states.len() {
            let key = format!("next_front_{i}");
            let (shape, data) = front_outputs[key.as_str()]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("stream frontend {key}: {e}"))?;
            next_front_shapes.push(shape.iter().copied().collect::<Vec<i64>>());
            next_front_states.push(data.to_vec());
        }
        drop(front_outputs);
        self.front_states = next_front_states;
        self.front_shapes = next_front_shapes;

        // --- encoder step ---
        let pre_frames = pre_data.len() / ENCODER_DIM;
        let pre_ref = TensorRef::from_array_view((
            vec![1i64, pre_frames as i64, ENCODER_DIM as i64],
            pre_data.as_slice(),
        ))?;
        let pre_len = [pre_valid];
        let pre_len_ref = TensorRef::from_array_view((vec![1i64], pre_len.as_slice()))?;
        let context = [self.chunk_size as i64];
        let context_ref = TensorRef::from_array_view((vec![1i64], context.as_slice()))?;
        let pos = [self.position];
        let pos_ref = TensorRef::from_array_view((vec![1i64], pos.as_slice()))?;
        let cache_valid = [self.cache_valid];
        let cache_valid_ref = TensorRef::from_array_view((vec![1i64], cache_valid.as_slice()))?;

        let caches = std::mem::take(&mut self.caches);
        let cache_shapes = std::mem::take(&mut self.cache_shapes);
        let mut step_inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(5 + caches.len());
        step_inputs.push(("features".into(), pre_ref.into()));
        step_inputs.push(("feature_lengths".into(), pre_len_ref.into()));
        step_inputs.push(("context_frames".into(), context_ref.into()));
        step_inputs.push(("position".into(), pos_ref.into()));
        step_inputs.push(("cache_valid".into(), cache_valid_ref.into()));
        for (i, (shape, data)) in cache_shapes.iter().zip(caches.iter()).enumerate() {
            let view = TensorRef::from_array_view((shape.clone(), data.as_slice()))?;
            step_inputs.push((format!("cache_{i}").into(), view.into()));
        }
        let step_outputs = match self.step.run(step_inputs) {
            Ok(outputs) => outputs,
            Err(error) => {
                self.caches = caches;
                self.cache_shapes = cache_shapes;
                return Err(anyhow!("stream step run failed: {error}"));
            }
        };

        let (_, encoded) = step_outputs["encoded"]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("stream step encoded: {e}"))?;
        let encoded = encoded.to_vec();
        let total_frames = encoded.len() / ENCODER_DIM;
        let valid = step_outputs["encoded_lengths"]
            .try_extract_tensor::<i64>()
            .map_err(|e| anyhow!("stream step encoded_lengths: {e}"))?
            .1
            .first()
            .copied()
            .unwrap_or(0)
            .max(0) as usize;
        let next_position = step_outputs["next_position"]
            .try_extract_tensor::<i64>()
            .map_err(|e| anyhow!("stream step next_position: {e}"))?
            .1
            .first()
            .copied()
            .unwrap_or(0);
        let next_cache_valid = step_outputs["next_cache_valid"]
            .try_extract_tensor::<i64>()
            .map_err(|e| anyhow!("stream step next_cache_valid: {e}"))?
            .1
            .first()
            .copied()
            .unwrap_or(0);
        let mut next_caches = Vec::with_capacity(caches.len());
        let mut next_shapes = Vec::with_capacity(caches.len());
        for i in 0..caches.len() {
            let key = format!("next_cache_{i}");
            let (shape, data) = step_outputs[key.as_str()]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("stream step {key}: {e}"))?;
            next_shapes.push(shape.iter().copied().collect::<Vec<i64>>());
            next_caches.push(data.to_vec());
        }
        drop(step_outputs);
        self.caches = next_caches;
        self.cache_shapes = next_shapes;
        self.position = next_position;
        self.cache_valid = next_cache_valid;

        let frames = valid.min(total_frames);
        Ok((encoded, frames))
    }

    /// Greedy RNN-T decode of the emitted encoder frames.
    ///
    /// The step graph returns `encoded` channel-first: `[1, 768, T]`, so the
    /// feature vector of frame `t` is strided by `T` (`encoded[d * T + t]`).
    fn decode_frames(&mut self, encoded: &[f32], frames: usize) -> Result<()> {
        let total_frames = encoded.len() / ENCODER_DIM;
        let limit = frames.min(total_frames);
        if limit == 0 {
            return Ok(());
        }
        let mut position = 0usize;
        let mut repeats = 0usize;
        let mut row = vec![0.0f32; ENCODER_DIM];
        while position < limit {
            if self.prediction.is_none() {
                self.predict()?;
            }
            for (d, slot) in row.iter_mut().enumerate() {
                *slot = encoded[d * total_frames + position];
            }
            let row = row.as_slice();
            let prediction = self.prediction.as_ref().expect("prediction is warmed");
            let output = self
                .joint
                .run(ort::inputs![
                    "enc" => TensorRef::from_array_view((vec![1i64, ENCODER_DIM as i64, 1i64], row))?,
                    "dec" => TensorRef::from_array_view((vec![1i64, PRED_DIM as i64, 1i64], prediction.as_slice()))?,
                ])
                .map_err(|e| anyhow!("stream joint run failed: {e}"))?;
            let (shape, logits) = output["joint"]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("stream joint output: {e}"))?;
            let vocab = *shape
                .last()
                .context("stream joint output has no vocab dimension")?
                as usize;
            if vocab == 0 || logits.len() < vocab {
                bail!("stream joint output has unexpected shape");
            }
            let blank = (vocab - 1) as i64;
            self.blank_id = blank;
            let token = argmax(&logits[..vocab]) as i64;
            if token == blank {
                position += 1;
                repeats = 0;
            } else {
                self.tokens.push(token);
                self.previous = Some(token);
                self.hidden = self.prediction_hidden.take();
                self.prediction = None;
                repeats += 1;
                if repeats >= MAX_SYMBOLS_PER_STEP {
                    position += 1;
                    repeats = 0;
                }
            }
        }
        Ok(())
    }

    /// Run the LSTM predictor (fresh blank state or from the last emitted token).
    fn predict(&mut self) -> Result<()> {
        let fresh = self.previous.is_none();
        let blank = if self.blank_id == 0 {
            DEFAULT_BLANK_ID
        } else {
            self.blank_id
        };
        let label = self.previous.unwrap_or(blank);
        let (h, c): (Vec<f32>, Vec<f32>) = if fresh {
            (vec![0.0f32; PRED_DIM], vec![0.0f32; PRED_DIM])
        } else {
            self.hidden
                .clone()
                .unwrap_or_else(|| (vec![0.0f32; PRED_DIM], vec![0.0f32; PRED_DIM]))
        };
        let x = [label];
        let outputs = self
            .decoder
            .run(ort::inputs![
                "x" => TensorRef::from_array_view((vec![1i64, 1i64], x.as_slice()))?,
                "hi" => TensorRef::from_array_view((vec![1i64, 1i64, PRED_DIM as i64], h.as_slice()))?,
                "ci" => TensorRef::from_array_view((vec![1i64, 1i64, PRED_DIM as i64], c.as_slice()))?,
            ])
            .map_err(|e| anyhow!("stream decoder run failed: {e}"))?;
        let dec = outputs["dec"]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("stream decoder dec: {e}"))?
            .1
            .to_vec();
        let ho = outputs["ho"]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("stream decoder ho: {e}"))?
            .1
            .to_vec();
        let co = outputs["co"]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("stream decoder co: {e}"))?
            .1
            .to_vec();
        drop(outputs);
        self.prediction = Some(dec);
        self.prediction_hidden = Some((ho, co));
        Ok(())
    }

    /// Decode all tokens so far and return only the newly published suffix.
    fn publish(&mut self, is_final: bool) -> Result<String> {
        let ids: Vec<usize> = self.tokens.iter().map(|&t| t as usize).collect();
        let decoded = if ids.is_empty() {
            String::new()
        } else {
            self.tokenizer
                .decode_ids(&ids)
                .map_err(|e| anyhow!("tokenizer decode failed: {e}"))?
        };
        let text = if is_final {
            decoded
        } else {
            decoded.trim_end_matches('\u{FFFD}').to_string()
        };
        let delta = if let Some(rest) = text.strip_prefix(self.published.as_str()) {
            rest.to_string()
        } else {
            let mut cut = text
                .bytes()
                .zip(self.published.bytes())
                .take_while(|(a, b)| a == b)
                .count();
            while cut > 0 && (!text.is_char_boundary(cut) || !self.published.is_char_boundary(cut))
            {
                cut -= 1;
            }
            text[cut..].to_string()
        };
        self.published = text;
        Ok(delta)
    }
}
