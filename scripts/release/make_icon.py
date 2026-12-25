#!/usr/bin/env python3
"""Generate RuVoice's own brand icons and tray images (MIT, our artwork).

Sources (SVG, our artwork):
  - scripts/release/brand/icon.svg             1024 px app-icon master (gradient square + V-hand)
  - scripts/release/brand/v-hand-silhouette.svg single-colour V-hand silhouette on a 64 px grid

The SVG files are rasterised with `@resvg/resvg-js` through `bun`
(scripts/release/render_svg.mjs). From them the script derives:
  - src-tauri/icons/*.png, Square*Logo.png, StoreLogo.png, icon.ico, icon.icns
  - src-tauri/icons/android/** and src-tauri/icons/ios/**
  - src-tauri/resources/tray_*.png (monochrome template icons: idle / recording /
    transcribing / warning, light and dark variants)
  - src-tauri/resources/{ruvoice,ruvoice_warning,recording,transcribing}.png
    (coloured tray icons)

Requires Pillow, Bun with dependencies installed (`bun install`) and macOS
`iconutil` (for the .icns). Run from the repo root:

    python3 scripts/release/make_icon.py
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
BRAND_DIR = ROOT / "scripts" / "release" / "brand"
RENDER_SCRIPT = ROOT / "scripts" / "release" / "render_svg.mjs"
ICONS_DIR = ROOT / "src-tauri" / "icons"
RESOURCES_DIR = ROOT / "src-tauri" / "resources"

WARN_COLOR = (245, 158, 11, 255)  # amber-500
RECORD_COLOR = (239, 68, 68, 255)  # red-500
INK_COLOR = (11, 31, 58, 255)  # navy outline of the mascot


def render_svg(svg_name: str, out_path: Path, width: int) -> None:
    """Rasterise scripts/release/brand/<svg_name> with resvg (via bun)."""
    bun = shutil.which("bun")
    if not bun:
        raise SystemExit("bun is required to render the brand SVGs (https://bun.sh)")
    subprocess.run(
        [bun, str(RENDER_SCRIPT), str(BRAND_DIR / svg_name), str(out_path), str(width)],
        check=True,
        cwd=ROOT,
    )


def save_png(master: Image.Image, path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    resized = master.resize((size, size), Image.Resampling.LANCZOS)
    resized.save(path, format="PNG")


def write_icns(master: Image.Image, out_path: Path) -> None:
    if not shutil.which("iconutil"):
        print("warning: iconutil not found; keeping existing icon.icns")
        return
    names = {
        "icon_16x16.png": 16,
        "icon_16x16@2x.png": 32,
        "icon_32x32.png": 32,
        "icon_32x32@2x.png": 64,
        "icon_128x128.png": 128,
        "icon_128x128@2x.png": 256,
        "icon_256x256.png": 256,
        "icon_256x256@2x.png": 512,
        "icon_512x512.png": 512,
        "icon_512x512@2x.png": 1024,
    }
    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / "RuVoice.iconset"
        iconset.mkdir()
        for name, size in names.items():
            save_png(master, iconset / name, size)
        subprocess.run(
            ["iconutil", "-c", "icns", str(iconset), "-o", str(out_path)], check=True
        )


def circle_mask(im: Image.Image) -> Image.Image:
    w, h = im.size
    mask = Image.new("L", (w * 4, h * 4), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, w * 4 - 1, h * 4 - 1], fill=255)
    mask = mask.resize((w, h), Image.Resampling.LANCZOS)
    out = im.copy()
    out.putalpha(mask)
    return out


def write_desktop_icons(master: Image.Image) -> None:
    save_png(master, ICONS_DIR / "icon.png", 512)
    save_png(master, ICONS_DIR / "logo.png", 1024)
    save_png(master, ICONS_DIR / "32x32.png", 32)
    save_png(master, ICONS_DIR / "64x64.png", 64)
    save_png(master, ICONS_DIR / "128x128.png", 128)
    save_png(master, ICONS_DIR / "128x128@2x.png", 256)

    square_sizes = {
        "StoreLogo.png": 50,
        "Square30x30Logo.png": 30,
        "Square44x44Logo.png": 44,
        "Square71x71Logo.png": 71,
        "Square89x89Logo.png": 89,
        "Square107x107Logo.png": 107,
        "Square142x142Logo.png": 142,
        "Square150x150Logo.png": 150,
        "Square284x284Logo.png": 284,
        "Square310x310Logo.png": 310,
    }
    for name, size in square_sizes.items():
        save_png(master, ICONS_DIR / name, size)

    master.resize((256, 256), Image.Resampling.LANCZOS).save(
        ICONS_DIR / "icon.ico",
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (256, 256)],
    )
    write_icns(master, ICONS_DIR / "icon.icns")


def write_android_icons(master: Image.Image) -> None:
    densities = {"mdpi": 48, "hdpi": 72, "xhdpi": 96, "xxhdpi": 144, "xxxhdpi": 192}
    for density, px in densities.items():
        folder = ICONS_DIR / "android" / f"mipmap-{density}"
        save_png(master, folder / "ic_launcher.png", px)
        round_icon = circle_mask(master.resize((px, px), Image.Resampling.LANCZOS))
        round_icon.save(folder / "ic_launcher_round.png", format="PNG")
        fg_size = px * 108 // 48
        foreground = Image.new("RGBA", (fg_size, fg_size), (0, 0, 0, 0))
        art = master.resize((fg_size * 2 // 3, fg_size * 2 // 3), Image.Resampling.LANCZOS)
        offset = (fg_size - art.width) // 2
        foreground.alpha_composite(art, (offset, offset))
        foreground.save(folder / "ic_launcher_foreground.png", format="PNG")


def write_ios_icons(master: Image.Image) -> None:
    ios_dir = ICONS_DIR / "ios"
    for path in sorted(ios_dir.glob("AppIcon-*.png")):
        m = re.match(r"AppIcon-([\d.]+)x\1@(\d)x", path.name)
        if m:
            px = round(float(m.group(1)) * int(m.group(2)))
        else:
            m = re.match(r"AppIcon-(\d+)@(\d)x", path.name)
            if not m:
                continue
            px = int(m.group(1)) * int(m.group(2))
        save_png(master, path, px)


def tray_masks() -> Image.Image:
    """High-resolution (512 px, 8 px per grid cell) silhouette mask for badges."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "silhouette.png"
        render_svg("v-hand-silhouette.svg", out, 512)
        return Image.open(out).convert("RGBA").split()[3]


def tray_alpha(base: Image.Image, kind: str) -> Image.Image:
    """Return a 64 px alpha mask: the V-hand plus a state badge cut out of it."""
    S = 8  # base is 512 px = 64 grid units * 8
    alpha = base.copy()
    draw = ImageDraw.Draw(alpha)

    def cut(cx: float, cy: float, r: float) -> None:
        draw.ellipse([(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S], fill=0)

    def add(cx: float, cy: float, r: float) -> None:
        draw.ellipse([(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S], fill=255)

    if kind == "recording":
        cut(52, 51.5, 8.4)
        add(52, 51.5, 5.2)
    elif kind == "transcribing":
        for cx in (44.5, 50.5, 56.5):
            cut(cx, 51.5, 4.9)
            add(cx, 51.5, 2.7)
    elif kind == "warning":
        cut(48, 48, 14)
        add(48, 48, 10.5)
        # Hollow exclamation mark inside the badge.
        draw.rounded_rectangle(
            [46.0 * S, 40.8 * S, 50.0 * S, 50.6 * S], radius=2.0 * S, fill=0
        )
        cut(48, 53.4, 2.1)
    return alpha.resize((64, 64), Image.Resampling.LANCZOS)


def tinted(alpha: Image.Image, rgb: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGBA", (64, 64), (*rgb, 0))
    img.putalpha(alpha)
    return img


def write_tray_icons(master: Image.Image) -> None:
    base = tray_masks()

    for kind, suffix in (
        ("idle", "tray_idle"),
        ("recording", "tray_recording"),
        ("transcribing", "tray_transcribing"),
        ("warning", "tray_idle_warning"),
    ):
        alpha = tray_alpha(base, kind)
        # White icon for dark menu bars, black icon for light ones.
        tinted(alpha, (255, 255, 255)).save(RESOURCES_DIR / f"{suffix}.png")
        tinted(alpha, (0, 0, 0)).save(RESOURCES_DIR / f"{suffix}_dark.png")

    # Coloured icons (the "colored" theme branch): mini app icon + badge.
    icon = master.resize((64, 64), Image.Resampling.LANCZOS)
    icon.save(RESOURCES_DIR / "ruvoice.png")

    warn = icon.copy()
    d = ImageDraw.Draw(warn)
    d.ellipse([40.5, 40.5, 61.5, 61.5], fill=(255, 255, 255, 255))
    d.ellipse([43, 43, 59, 59], fill=WARN_COLOR)
    d.rounded_rectangle([50.0, 45.2, 52.0, 52.4], radius=1.0, fill=(255, 255, 255, 255))
    d.ellipse([49.4, 54.4, 52.6, 57.6], fill=(255, 255, 255, 255))
    warn.save(RESOURCES_DIR / "ruvoice_warning.png")

    rec = icon.copy()
    d = ImageDraw.Draw(rec)
    d.ellipse([40.5, 41, 61.5, 62], fill=(255, 255, 255, 255))
    d.ellipse([43, 43.5, 59, 59.5], fill=RECORD_COLOR)
    rec.save(RESOURCES_DIR / "recording.png")

    transcribing = icon.copy()
    d = ImageDraw.Draw(transcribing)
    d.ellipse([36, 38, 60, 62], fill=(255, 255, 255, 255))
    for cx in (43.5, 48.0, 52.5):
        d.ellipse([cx - 2.3, 47.7, cx + 2.3, 52.3], fill=INK_COLOR)
    transcribing.save(RESOURCES_DIR / "transcribing.png")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        master_png = Path(tmp) / "icon.png"
        render_svg("icon.svg", master_png, 1024)
        master = Image.open(master_png).convert("RGBA")

    write_desktop_icons(master)
    write_android_icons(master)
    write_ios_icons(master)
    write_tray_icons(master)

    print("RuVoice icons written to", ICONS_DIR, "and tray images to", RESOURCES_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
