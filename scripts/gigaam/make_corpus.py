#!/usr/bin/env python3
"""Synthesize the Phase 4 phrase corpus on macOS (`say` + `afconvert`).

Every phrase from `scripts/gigaam/corpus/phrases.json` becomes
`<audio-dir>/<id>.wav` (16 kHz mono 16-bit PCM). The audio is not committed:
run this script locally before `eval_corpus.py`.

    python scripts/gigaam/make_corpus.py --out /tmp/ruvoice-corpus
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus", default="scripts/gigaam/corpus/phrases.json", help="Phrases JSON"
    )
    parser.add_argument(
        "--out", default="corpus-audio", help="Directory for the generated WAVs"
    )
    parser.add_argument("--force", action="store_true", help="Regenerate existing WAVs")
    args = parser.parse_args()

    if not shutil.which("say") or not shutil.which("afconvert"):
        print(
            "error: macOS is required (say + afconvert not found). "
            "On other OSes synthesize the phrases with any TTS into 16 kHz mono WAVs.",
            file=sys.stderr,
        )
        return 1

    corpus = json.loads(Path(args.corpus).read_text(encoding="utf-8"))
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    written = 0
    for phrase in corpus["phrases"]:
        wav = out / f"{phrase['id']}.wav"
        if wav.exists() and not args.force:
            continue
        voice = phrase.get("voice") or corpus["voices"].get(phrase["category"], "Milena")
        with tempfile.TemporaryDirectory() as tmp:
            aiff = Path(tmp) / "speech.aiff"
            subprocess.run(
                ["say", "-v", voice, "-o", str(aiff), phrase["text"]], check=True
            )
            subprocess.run(
                [
                    "afconvert",
                    "-f", "WAVE",
                    "-d", "LEI16@16000",
                    "-c", "1",
                    str(aiff),
                    str(wav),
                ],
                check=True,
            )
        written += 1
        print(f"wrote {wav}")

    print(f"corpus: {len(corpus['phrases'])} phrases, {written} generated -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
