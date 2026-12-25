#!/usr/bin/env python3
"""Export GigaAM-v4 to ONNX for RuVoice.

One-time step. Downloads the PyTorch checkpoint (via the `gigaam` package),
exports the ONNX graph(s) plus tokenizer(s) and YAML config, and writes a
`manifest.json` with sizes and sha256 checksums of every produced file.

Examples (run from the repository root, inside the gigaam venv):

    python scripts/gigaam/export_onnx.py --out models/gigaam-v4-onnx
    python scripts/gigaam/export_onnx.py --out models/gigaam-v4-streaming-160 \\
        --streaming --context-ms 160

Full-context export is the Phase 1 target; streaming is supported by the
upstream API and can be exported the same way for Phase 5.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

DTYPES = {"fp32": "float32", "fp16": "float16"}
CONTEXTS_MS = (160, 320, 640)
MANIFEST_NAME = "manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(
    out_dir: Path,
    *,
    model: str,
    dtype: str,
    streaming: bool,
    context_ms: int | None,
    prefix: str | None,
    export_seconds: float,
) -> dict:
    files = []
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file() or path.name == MANIFEST_NAME:
            continue
        files.append(
            {
                "name": path.relative_to(out_dir).as_posix(),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    if not files:
        raise RuntimeError(f"Export produced no files in {out_dir}")

    try:
        from importlib.metadata import version

        gigaam_version = version("gigaam")
    except Exception:  # pragma: no cover - metadata is best-effort
        gigaam_version = None

    return {
        "model": model,
        "mode": "streaming" if streaming else "full",
        "dtype": dtype,
        "future_context_ms": context_ms if streaming else None,
        "prefix": prefix,
        "gigaam_version": gigaam_version,
        "source": "https://github.com/salute-developers/GigaAM",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "export_seconds": round(export_seconds, 2),
        "total_bytes": sum(item["size"] for item in files),
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export GigaAM-v4 RNN-T (dual-head e2e+raw) to ONNX."
    )
    parser.add_argument("--model", default="v4_rnnt", help="GigaAM model name")
    parser.add_argument(
        "--out",
        default="models/gigaam-v4-onnx",
        help="Output directory (relative to the current working directory)",
    )
    parser.add_argument(
        "--dtype",
        choices=sorted(DTYPES),
        default="fp32",
        help="ONNX weights dtype (fp32 is the safest CPU baseline)",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Export the streaming encoder (Phase 5) instead of full-context",
    )
    parser.add_argument(
        "--context-ms",
        type=int,
        choices=CONTEXTS_MS,
        default=160,
        help="Future context for --streaming (ignored for full-context)",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Override the gigaam download cache (default: ~/.cache/gigaam)",
    )
    args = parser.parse_args()

    try:
        import torch
        import gigaam
    except ImportError as exc:  # pragma: no cover - environment guard
        print(
            f"error: {exc}. Install the environment first: "
            "pip install -r scripts/gigaam/requirements.txt",
            file=sys.stderr,
        )
        return 1

    if args.streaming and args.model != "v4_rnnt" and args.model != "v4_ctc":
        print(
            f"error: streaming export is implemented for v4_* models, got {args.model}",
            file=sys.stderr,
        )
        return 1

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch_dtype = getattr(torch, DTYPES[args.dtype])

    context_ms = args.context_ms if args.streaming else None
    print(
        f"Loading GigaAM model '{args.model}' "
        f"(mode={'streaming ' + str(context_ms) + 'ms' if args.streaming else 'full'}, "
        f"dtype={args.dtype}, device=cpu)..."
    )
    started = time.perf_counter()
    if args.streaming:
        model = gigaam.load_model(
            args.model,
            fp16_encoder=False,
            device="cpu",
            download_root=args.cache_dir,
            streaming=True,
            future_context_ms=context_ms,
        )
        prefix = model.to_onnx(str(out_dir), dtype=torch_dtype)
    else:
        model = gigaam.load_model(
            args.model,
            fp16_encoder=False,
            device="cpu",
            download_root=args.cache_dir,
        )
        model.to_onnx(str(out_dir), dtype=torch_dtype)
        prefix = args.model
    export_seconds = time.perf_counter() - started

    manifest = build_manifest(
        out_dir,
        model=args.model,
        dtype=DTYPES[args.dtype],
        streaming=args.streaming,
        context_ms=context_ms,
        prefix=str(prefix) if prefix is not None else None,
        export_seconds=export_seconds,
    )
    manifest_path = out_dir / MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Exported in {export_seconds:.1f}s -> {out_dir}")
    for item in manifest["files"]:
        print(f"  {item['size'] / 1e6:9.1f} MB  {item['name']}")
    print(f"  total: {manifest['total_bytes'] / 1e6:.1f} MB")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
