#!/usr/bin/env python3
"""Evaluate GigaAM-v4 ONNX heads and Whisper small on the Phase 4 phrase corpus.

Metrics are micro-averaged WER and CER (Levenshtein over normalized words /
characters) per category, plus CPU wall-clock speed (RTF).

    python scripts/gigaam/eval_corpus.py \
        --audio-dir /tmp/ruvoice-corpus \
        --model-dir models/gigaam-v4-onnx \
        --whisper-model small \
        --rust-json scripts/gigaam/results/corpus-rust.json \
        --json-out scripts/gigaam/results/corpus-eval.json

`--rust-json` is the output of `gigaam-cli --json-out` over the same WAVs: the
script verifies that the Rust backend produces byte-identical texts to the
Python GigaAM run and adds its timings to the report.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

TOKEN_RE = re.compile(r"[^\w\s]+", re.UNICODE)


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    return " ".join(TOKEN_RE.sub(" ", text).split())


def levenshtein(a, b) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb))
            )
        previous = current
    return previous[-1]


def error_counts(ref: str, hyp: str) -> tuple[int, int, int, int]:
    ref_words = normalize(ref).split()
    hyp_words = normalize(hyp).split()
    ref_chars = normalize(ref).replace(" ", "")
    hyp_chars = normalize(hyp).replace(" ", "")
    return (
        levenshtein(ref_words, hyp_words),
        len(ref_words),
        levenshtein(ref_chars, hyp_chars),
        len(ref_chars),
    )


def aggregate(cases: list[dict], system: str, category: str | None = None):
    selected = [
        c
        for c in cases
        if (category is None or c["category"] == category)
        and system in c
        and c[system].get("text") is not None
    ]
    if not selected:
        return None
    wer_errors = ref_words = cer_errors = ref_chars = 0
    audio_s = seconds = 0.0
    for case in selected:
        we, rw, ce, rc = error_counts(case["ref"], case[system]["text"])
        wer_errors += we
        ref_words += rw
        cer_errors += ce
        ref_chars += rc
        audio_s += case["duration_s"]
        seconds += case[system]["seconds"]
    return {
        "n": len(selected),
        "ref_words": ref_words,
        "wer": round(wer_errors / max(1, ref_words), 4),
        "cer": round(cer_errors / max(1, ref_chars), 4),
        "audio_s": round(audio_s, 2),
        "seconds": round(seconds, 2),
        "rtf": round(audio_s / max(seconds, 1e-9), 1),
    }


def add_metrics(case: dict, system: str) -> None:
    we, rw, ce, rc = error_counts(case["ref"], case[system]["text"])
    case[system]["wer"] = round(we / max(1, rw), 4)
    case[system]["cer"] = round(ce / max(1, rc), 4)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="scripts/gigaam/corpus/phrases.json")
    parser.add_argument("--audio-dir", required=True, help="Directory with <id>.wav")
    parser.add_argument("--model-dir", default="models/gigaam-v4-onnx")
    parser.add_argument("--threads", type=int, default=8, help="GigaAM ONNX threads")
    parser.add_argument("--whisper-model", default="small")
    parser.add_argument("--whisper-cpu-threads", type=int, default=8)
    parser.add_argument("--skip-whisper", action="store_true")
    parser.add_argument("--rust-json", default=None, help="gigaam-cli --json-out file")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    corpus = json.loads(Path(args.corpus).read_text(encoding="utf-8"))
    phrases = corpus["phrases"][: args.limit] if args.limit else corpus["phrases"]
    audio_dir = Path(args.audio_dir)

    import soundfile as sf
    from gigaam.onnx_utils import infer_onnx, load_onnx

    sessions, cfg = load_onnx(
        args.model_dir,
        "v4_rnnt",
        provider="CPUExecutionProvider",
        num_threads=args.threads,
    )

    # Warm up sessions/tokenizers before timing anything.
    first_wav = audio_dir / f"{phrases[0]['id']}.wav"
    if first_wav.exists():
        infer_onnx([str(first_wav)], cfg, sessions, progress=False)

    cases: list[dict] = []
    for index, phrase in enumerate(phrases, 1):
        wav = audio_dir / f"{phrase['id']}.wav"
        if not wav.exists():
            print(f"missing audio: {wav} (run make_corpus.py first)", file=sys.stderr)
            return 1
        info = sf.info(str(wav))
        duration_s = info.frames / info.samplerate
        started = time.perf_counter()
        texts = infer_onnx([str(wav)], cfg, sessions, progress=False)
        seconds = time.perf_counter() - started
        cases.append(
            {
                "id": phrase["id"],
                "category": phrase["category"],
                "ref": phrase["text"],
                "audio": wav.name,
                "duration_s": round(duration_s, 3),
                "gigaam_e2e": {"text": texts["e2e"][0], "seconds": round(seconds, 4)},
                "gigaam_raw": {"text": texts["raw"][0], "seconds": round(seconds, 4)},
            }
        )
        print(f"[{index}/{len(phrases)}] {phrase['id']} ({duration_s:.2f}s) GigaAM {seconds:.3f}s")

    if not args.skip_whisper:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            print(
                f"error: {exc}. Install faster-whisper or pass --skip-whisper",
                file=sys.stderr,
            )
            return 1
        print(f"Loading Whisper '{args.whisper_model}' (cpu, int8)...")
        whisper = WhisperModel(
            args.whisper_model,
            device="cpu",
            compute_type="int8",
            cpu_threads=args.whisper_cpu_threads,
        )
        for case in cases:
            wav = audio_dir / case["audio"]
            started = time.perf_counter()
            segments, info = whisper.transcribe(
                str(wav), beam_size=5, language=None, vad_filter=False
            )
            text = "".join(segment.text for segment in segments).strip()
            seconds = time.perf_counter() - started
            case["whisper_small"] = {
                "text": text,
                "seconds": round(seconds, 4),
                "language": info.language,
            }
            print(f"Whisper {case['id']}: {seconds:.2f}s lang={info.language}")

    systems = ["gigaam_e2e", "gigaam_raw"]
    if not args.skip_whisper:
        systems.append("whisper_small")
    for case in cases:
        for system in systems:
            add_metrics(case, system)

    categories = ["ru", "en", "mixed"]
    aggregate_report = {
        cat: {system: aggregate(cases, system, cat if cat != "all" else None) for system in systems}
        for cat in [*categories, "all"]
    }

    report: dict = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "whisper_model": None if args.skip_whisper else args.whisper_model,
        "threads": args.threads,
        "systems": systems,
        "categories": categories,
        "aggregate": aggregate_report,
        "cases": cases,
    }

    rust_systems: list[str] = []
    if args.rust_json:
        rust = json.loads(Path(args.rust_json).read_text(encoding="utf-8"))
        by_name = {Path(c["audio"]).name: c for c in rust.get("cases", [])}
        mismatches = []
        matched = 0
        for case in cases:
            rc = by_name.get(case["audio"])
            if rc is None:
                mismatches.append({"id": case["id"], "reason": "missing in rust json"})
                continue
            if (
                rc["e2e"] != case["gigaam_e2e"]["text"]
                or rc["raw"] != case["gigaam_raw"]["text"]
            ):
                mismatches.append({"id": case["id"], "reason": "text mismatch"})
            else:
                matched += 1
            case["rust_e2e"] = {"text": rc["e2e"], "seconds": rc["median_s"]}
            case["rust_raw"] = {"text": rc["raw"], "seconds": rc["median_s"]}
        rust_systems = ["rust_e2e", "rust_raw"]
        for case in cases:
            for system in rust_systems:
                if system in case:
                    add_metrics(case, system)
        rust_aggregate = {
            cat: {system: aggregate(cases, system, cat if cat != "all" else None) for system in rust_systems}
            for cat in [*categories, "all"]
        }
        report["systems"] = systems + rust_systems
        report["rust"] = {
            "cases_matched": matched,
            "cases_total": len(cases),
            "mismatches": mismatches,
            "load_seconds": rust.get("load_seconds"),
            "threads": rust.get("threads"),
            "runs": rust.get("runs"),
            "aggregate": rust_aggregate,
        }
        print(
            f"Rust vs Python GigaAM: {matched}/{len(cases)} texts match"
            + (f", {len(mismatches)} mismatches" if mismatches else "")
        )

    all_systems = report["systems"]
    print("\nSummary (micro WER / CER / RTF):")
    for cat in [*categories, "all"]:
        print(f"\n== {cat} ==")
        for system in all_systems:
            stats = aggregate_report.get(cat, {}).get(system)
            if stats is None and "rust" in report:
                stats = report["rust"]["aggregate"].get(cat, {}).get(system)
            if stats:
                print(
                    f"{system:<14} WER {stats['wer'] * 100:6.2f}%  "
                    f"CER {stats['cer'] * 100:6.2f}%  RTF {stats['rtf']:6.1f}x  n={stats['n']}"
                )

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nJSON: {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
