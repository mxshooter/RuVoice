//! Log-mel feature extraction matching GigaAM-v4's `FeatureExtractor`.
//!
//! Python reference (torchaudio): `MelSpectrogram(sample_rate=16000, n_mels=64,
//! win_length=320, hop_length=160, n_fft=320, center=False, mel_scale="htk",
//! norm=None, f_min=0, f_max=8000)` followed by `log(clamp(x, 1e-9, 1e9))`.

use anyhow::{bail, Result};
use rustfft::{num_complex::Complex, FftPlanner};

pub const SAMPLE_RATE: usize = 16_000;
pub const N_MELS: usize = 64;
pub const N_FFT: usize = 320;
pub const WIN_LENGTH: usize = 320;
pub const HOP_LENGTH: usize = 160;
pub const N_FREQS: usize = N_FFT / 2 + 1;

/// 64-bin HTK log-mel spectrogram, channels-first: `data[m * frames + t]`.
#[derive(Debug, Clone)]
pub struct MelFeatures {
    pub data: Vec<f32>,
    pub frames: usize,
}

impl MelFeatures {
    /// Compute log-mel features for 16 kHz mono PCM in `[-1, 1]`.
    pub fn compute(audio: &[f32]) -> Result<Self> {
        if audio.len() < WIN_LENGTH {
            bail!(
                "audio too short: {} samples, need at least {WIN_LENGTH}",
                audio.len()
            );
        }
        let frames = (audio.len() - WIN_LENGTH) / HOP_LENGTH + 1;
        let window = hann_window();
        let filterbank = mel_filterbank();

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);
        let mut scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
        let mut buffer = vec![Complex::default(); N_FFT];
        let mut power = [0f32; N_FREQS];

        let mut data = vec![0f32; N_MELS * frames];

        for t in 0..frames {
            let base = t * HOP_LENGTH;
            for (n, slot) in buffer.iter_mut().enumerate() {
                *slot = Complex::new(audio[base + n] * window[n], 0.0);
            }
            fft.process_with_scratch(&mut buffer, &mut scratch);
            for (f, p) in power.iter_mut().enumerate() {
                let c = buffer[f];
                *p = c.re * c.re + c.im * c.im;
            }
            for m in 0..N_MELS {
                let row = &filterbank[m * N_FREQS..(m + 1) * N_FREQS];
                let mut acc = 0f32;
                for f in 0..N_FREQS {
                    acc += row[f] * power[f];
                }
                data[m * frames + t] = acc.clamp(1e-9, 1e9).ln();
            }
        }

        Ok(Self { data, frames })
    }
}

/// Periodic Hann window, identical to `torch.hann_window(320)`.
fn hann_window() -> Vec<f32> {
    (0..WIN_LENGTH)
        .map(|n| {
            let angle = 2.0 * std::f64::consts::PI * n as f64 / WIN_LENGTH as f64;
            (0.5 - 0.5 * angle.cos()) as f32
        })
        .collect()
}

fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10f64.powf(mel / 2595.0) - 1.0)
}

/// Triangular HTK mel filterbank: `n_mels` rows of `N_FREQS` weights.
fn mel_filterbank() -> Vec<f32> {
    let nyquist = SAMPLE_RATE as f64 / 2.0;
    let freqs: Vec<f64> = (0..N_FREQS)
        .map(|i| i as f64 * nyquist / (N_FREQS as f64 - 1.0))
        .collect();
    let m_min = hz_to_mel(0.0);
    let m_max = hz_to_mel(nyquist);
    let f_pts: Vec<f64> = (0..N_MELS + 2)
        .map(|k| mel_to_hz(m_min + (m_max - m_min) * k as f64 / (N_MELS + 1) as f64))
        .collect();

    let mut fb = vec![0f32; N_MELS * N_FREQS];
    for m in 0..N_MELS {
        let (left, center, right) = (f_pts[m], f_pts[m + 1], f_pts[m + 2]);
        for (f, &freq) in freqs.iter().enumerate() {
            let rise = (freq - left) / (center - left);
            let fall = (right - freq) / (right - center);
            fb[m * N_FREQS + f] = rise.min(fall).max(0.0) as f32;
        }
    }
    fb
}
