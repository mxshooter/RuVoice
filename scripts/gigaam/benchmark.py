#!/usr/bin/env python3
"""Benchmark a GigaAM-v4 ONNX export on CPU (ONNX Runtime CPUExecutionProvider).

Measures model load time, end-to-end transcription latency, real-time factor
(audio seconds per wall-clock second) and peak RSS for one or more WAV files.

Example (run from the repository root, inside the gigaam venv):

    python scripts/gigaam/benchmark.py \\
        --model-dir models/gigaam-v4-onnx \\
        --threads 4,8 --runs 3 \\
        --json-out scripts/gigaam/results/bench.json

If no --audio files are given, the official GigaAM short sample is downloaded
to the sample directory (default: ~/.cache/gigaam-bench).
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import statistics
import sys
import time
import urllib.request
from pathlib import Path

SAMPLE_URL = "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/example.wav"
DEFAULT_SAMPLE_DIR = Path.home() / ".cache" / "gigaam-bench"


def peak_rss_mb() -> float:
    """Peak resident set size in MiB (ru_maxrss is bytes on macOS, KiB on Linux)."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return value / (1024 * 1024)
    return value / 1024


def ensure_sample(sample_dir: Path) -> Path:
    sample_dir.mkdir(parents=True, exist_ok=True)
    target = sample_dir / "example.wav"
    if not target.exists():
        print(f"Downloading official GigaAM sample -> {target}")
        urllib.request.urlretrieve(SAMPLE_URL, target)
    return target


def directory_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def audio_duration_s(path: Path) -> float:
    import soundfile as sf

    info = sf.info(str(path))
    if info.samplerate != 16000:
        raise ValueError(
            f"{path}: expected 16 kHz audio, got {info.samplerate} Hz "
            "(resample it first)"
        )
    return info.frames / info.samplerate


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark GigaAM-v4 ONNX on CPU with ONNX Runtime."
    )
    parser.add_argument(
        "--model-dir",
        default="models/gigaam-v4-onnx",
        help="Directory with the ONNX export (contains manifest.json)",
    )
    parser.add_argument(
        "--model-version",
        default=None,
        help="YAML/prefix name (default: taken from manifest.json or 'v4_rnnt')",
    )
    parser.add_argument(
        "--audio",
        nargs="*",
        default=None,
        help="16 kHz WAV files to transcribe (default: official short sample)",
    )
    parser.add_argument(
        "--threads",
        default="8",
        help="Comma-separated CPU thread counts to test, e.g. 4,8",
    )
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per case")
    parser.add_argument("--runs", type=int, default=3, help="Timed runs per case")
    parser.add_argument(
        "--sample-dir",
        default=str(DEFAULT_SAMPLE_DIR),
        help="Where to cache the official sample audio",
    )
    parser.add_argument(
        "--json-out", default=None, help="Write the full result as JSON here"
    )
    args = parser.parse_args()

    try:
        import gigaam  # noqa: F401  (ensures the env is the gigaam venv)
        import onnxruntime as ort
        import torch
        from gigaam.onnx_utils import infer_onnx, load_onnx
    except ImportError as exc:  # pragma: no cover - environment guard
        print(
            f"error: {exc}. Install the environment first: "
            "pip install -r scripts/gigaam/requirements.txt",
            file=sys.stderr,
        )
        return 1

    model_dir = Path(args.model_dir).expanduser().resolve()
    if not (model_dir.is_dir()):
        print(f"error: model directory not found: {model_dir}", file=sys.stderr)
        return 1

    manifest = {}
    manifest_path = model_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_version = args.model_version or manifest.get("prefix") or "v4_rnnt"
    if manifest.get("mode") == "streaming":
        print(
            "warning: streaming exports are not benchmarked by this script "
            "(use the full-context export)",
            file=sys.stderr,
        )
        return 1

    audio_paths = [Path(p).expanduser().resolve() for p in (args.audio or [])]
    if not audio_paths:
        audio_paths = [ensure_sample(Path(args.sample_dir).expanduser())]
    for path in audio_paths:
        if not path.is_file():
            print(f"error: audio file not found: {path}", file=sys.stderr)
            return 1

    thread_counts = [int(t) for t in str(args.threads).split(",") if t.strip()]

    results = []
    for threads in thread_counts:
        load_started = time.perf_counter()
        sessions, cfg = load_onnx(
            str(model_dir),
            model_version,
            provider="CPUExecutionProvider",
            num_threads=threads,
        )
        load_seconds = time.perf_counter() - load_started

        cases = []
        for path in audio_paths:
            duration_s = audio_duration_s(path)

            def run_once() -> tuple[dict, float]:
                started = time.perf_counter()
                texts = infer_onnx(
                    [str(path)], cfg, sessions, progress=False
                )
                return texts, time.perf_counter() - started

            for _ in range(max(0, args.warmup)):
                run_once()

            timings = []
            texts = {}
            for _ in range(max(1, args.runs)):
                texts, elapsed = run_once()
                timings.append(elapsed)

            median_s = statistics.median(timings)
            case = {
                "audio": str(path),
                "duration_s": round(duration_s, 3),
                "runs": len(timings),
                "timings_s": [round(t, 4) for t in timings],
                "median_s": round(median_s, 4),
                "min_s": round(min(timings), 4),
                "max_s": round(max(timings), 4),
                "rtf": round(duration_s / median_s, 2),
                "texts": {
                    head: (values[0] if values else "") for head, values in texts.items()
                },
            }
            cases.append(case)

        results.append(
            {
                "threads": threads,
                "load_seconds": round(load_seconds, 3),
                "cases": cases,
            }
        )

    report = {
        "model_dir": str(model_dir),
        "model_version": model_version,
        "mode": manifest.get("mode", "full"),
        "dtype": manifest.get("dtype"),
        "model_bytes": directory_size(model_dir),
        "model_files": [p.name for p in sorted(model_dir.iterdir()) if p.is_file()],
        "provider": "CPUExecutionProvider",
        "onnxruntime": ort.__version__,
        "torch": torch.__version__,
        "warmup": args.warmup,
        "runs": args.runs,
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "cpu": platform.processor() or platform.machine(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "results": results,
    }

    for entry in results:
        print(
            f"\nthreads={entry['threads']}  load={entry['load_seconds']}s  "
            f"peak_rss={report['peak_rss_mb']} MB"
        )
        for case in entry["cases"]:
            print(
                f"  {Path(case['audio']).name}: {case['duration_s']}s audio, "
                f"median={case['median_s']}s, RTF={case['rtf']}x"
            )
            for head, text in case["texts"].items():
                print(f"    {head}: {text}")

    if args.json_out:
        out_path = Path(args.json_out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nJSON: {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
