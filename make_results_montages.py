#!/usr/bin/env python3
"""
make_results_montages.py

Creates (1) per-run consolidated montage images and (2) an optional contact sheet
by scanning an archive folder of results_* runs.

Expected per-run structure (any of these is fine):
  results_run_xxx/
    figures/
      01_learning_curves.png
      02_prediction_accuracy.png
      03_residuals_analysis.png
      04_feature_importance.png
      05_bo_convergence.png
      06_performance_comparison.png
      07_score_distribution.png
      08_parameter_space.png
    figures_publication/
      learning_curves.png
      predicted_vs_true.png
      residuals_plot.png
      feature_importance_bar.png
      bo_convergence.png
      method_comparison.png
      score_distribution.png

Usage:
  python3 make_results_montages.py --archive_dir results_archive
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont


# ----------------------------
# What plots matter most
# ----------------------------
# These are the "most useful to determine efficiency + model quality" in practice:
# - learning_curves: generalization trend / data-limited vs capacity-limited
# - predicted_vs_true: calibration + accuracy at high scores
# - residuals_plot: bias/heteroscedasticity/outliers
# - feature_importance_bar: what the model is using
# - bo_convergence: optimizer progress over evaluations
# - method_comparison: BO vs random vs baseline (trade study)
# - score_distribution: sanity check / tail behavior
PLOT_SPECS = [
    ("Learning curves", ["figures_publication/learning_curves.png", "figures/01_learning_curves.png"]),
    ("Predicted vs true", ["figures_publication/predicted_vs_true.png", "figures/02_prediction_accuracy.png"]),
    ("Residuals", ["figures_publication/residuals_plot.png", "figures/03_residuals_analysis.png"]),
    ("Feature importance", ["figures_publication/feature_importance_bar.png", "figures/04_feature_importance.png"]),
    ("BO convergence", ["figures_publication/bo_convergence.png", "figures/05_bo_convergence.png"]),
    ("Method comparison", ["figures_publication/method_comparison.png", "figures/06_performance_comparison.png"]),
    ("Score distribution", ["figures_publication/score_distribution.png", "figures/07_score_distribution.png"]),
]


# For the cross-run contact sheet, use the two most “efficiency telling” plots:
CONTACT_SHEET_SPECS = [
    ("Method comparison", ["figures_publication/method_comparison.png", "figures/06_performance_comparison.png"]),
    ("BO convergence", ["figures_publication/bo_convergence.png", "figures/05_bo_convergence.png"]),
]


def find_first_existing(run_dir: Path, rel_candidates: List[str]) -> Optional[Path]:
    for rel in rel_candidates:
        p = run_dir / rel
        if p.exists():
            return p
    return None


def safe_font(size: int = 22) -> ImageFont.FreeTypeFont:
    # Try a few common fonts; fallback to default bitmap font if unavailable.
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size=size)
    return ImageFont.load_default()


def make_placeholder(size: Tuple[int, int], title: str, subtitle: str) -> Image.Image:
    w, h = size
    img = Image.new("RGB", (w, h), (245, 245, 245))
    draw = ImageDraw.Draw(img)

    font_title = safe_font(28)
    font_sub = safe_font(18)

    # Border
    draw.rectangle([0, 0, w - 1, h - 1], outline=(120, 120, 120), width=3)

    # Text
    draw.text((20, 20), title, fill=(20, 20, 20), font=font_title)
    draw.text((20, 65), subtitle, fill=(80, 80, 80), font=font_sub)
    draw.text((20, h - 40), "Missing plot file", fill=(120, 60, 60), font=font_sub)
    return img


def load_and_fit(path: Path, tile_size: Tuple[int, int]) -> Image.Image:
    """
    Loads image and fits into tile_size while preserving aspect ratio.
    """
    tile_w, tile_h = tile_size
    img = Image.open(path).convert("RGB")
    w, h = img.size

    scale = min(tile_w / w, tile_h / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    img = img.resize((new_w, new_h), Image.LANCZOS)

    # Paste centered on white background
    canvas = Image.new("RGB", (tile_w, tile_h), (255, 255, 255))
    x = (tile_w - new_w) // 2
    y = (tile_h - new_h) // 2
    canvas.paste(img, (x, y))
    return canvas


def draw_header(canvas: Image.Image, title: str, subtitle: str) -> None:
    draw = ImageDraw.Draw(canvas)
    font_big = safe_font(40)
    font_small = safe_font(22)

    w, _ = canvas.size
    draw.text((40, 20), title, fill=(0, 0, 0), font=font_big)
    draw.text((40, 70), subtitle, fill=(60, 60, 60), font=font_small)

    # subtle header line
    draw.line([(40, 110), (w - 40, 110)], fill=(200, 200, 200), width=3)


def make_run_montage(
    run_dir: Path,
    out_path: Path,
    tile_size: Tuple[int, int] = (850, 540),
    cols: int = 2,
) -> None:
    # We have 7 plots -> 2 cols means 4 rows (last slot empty)
    plots = []
    for label, candidates in PLOT_SPECS:
        p = find_first_existing(run_dir, candidates)
        if p is None:
            plots.append(make_placeholder(tile_size, label, f"{run_dir.name}"))
        else:
            plots.append(load_and_fit(p, tile_size))

    n = len(plots)
    rows = math.ceil(n / cols)

    header_h = 130
    pad = 25

    canvas_w = pad * 2 + cols * tile_size[0] + (cols - 1) * pad
    canvas_h = header_h + pad + rows * tile_size[1] + (rows - 1) * pad + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw_header(canvas, "Europa Ionosphere Optimizer: Run Summary", run_dir.name)

    # Place tiles
    y0 = header_h + pad
    for i, tile in enumerate(plots):
        r = i // cols
        c = i % cols
        x = pad + c * (tile_size[0] + pad)
        y = y0 + r * (tile_size[1] + pad)
        canvas.paste(tile, (x, y))

    # If last row has empty slots, leave them blank but framed
    total_slots = rows * cols
    for i in range(n, total_slots):
        r = i // cols
        c = i % cols
        x = pad + c * (tile_size[0] + pad)
        y = y0 + r * (tile_size[1] + pad)
        blank = make_placeholder(tile_size, "Empty", run_dir.name)
        canvas.paste(blank, (x, y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, dpi=(200, 200))


def make_contact_sheet(
    run_dirs: List[Path],
    out_path: Path,
    tile_size: Tuple[int, int] = (620, 420),
) -> None:
    """
    Creates a big grid where each run contributes 2 tiles:
      [method_comparison, bo_convergence]
    This makes it easy to see optimizer efficiency differences across runs.
    """
    cols = 2  # fixed: (method, convergence)
    rows = len(run_dirs)

    header_h = 140
    pad = 18

    canvas_w = pad * 2 + cols * tile_size[0] + (cols - 1) * pad
    canvas_h = header_h + pad + rows * tile_size[1] + (rows - 1) * pad + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw_header(canvas, "Cross-Run Efficiency Contact Sheet", f"{len(run_dirs)} runs")

    font_row = safe_font(18)
    draw = ImageDraw.Draw(canvas)

    y0 = header_h + pad
    for r, run_dir in enumerate(run_dirs):
        # Left: method comparison
        left = find_first_existing(run_dir, CONTACT_SHEET_SPECS[0][1])
        right = find_first_existing(run_dir, CONTACT_SHEET_SPECS[1][1])

        tile_left = load_and_fit(left, tile_size) if left else make_placeholder(tile_size, "Method comparison", run_dir.name)
        tile_right = load_and_fit(right, tile_size) if right else make_placeholder(tile_size, "BO convergence", run_dir.name)

        y = y0 + r * (tile_size[1] + pad)
        xL = pad
        xR = pad + tile_size[0] + pad

        canvas.paste(tile_left, (xL, y))
        canvas.paste(tile_right, (xR, y))

        # Label on row (run name)
        draw.text((pad, y - 22), run_dir.name, fill=(40, 40, 40), font=font_row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, dpi=(200, 200))


def list_run_dirs(archive_dir: Path) -> List[Path]:
    """
    Run dirs are immediate subfolders containing figures/ or figures_publication/
    """
    run_dirs = []
    for child in sorted(archive_dir.iterdir()):
        if not child.is_dir():
            continue
        if (child / "figures").exists() or (child / "figures_publication").exists():
            run_dirs.append(child)
            continue
        # also accept typical "results/" copy structure inside each run folder
        if (child / "results" / "figures").exists() or (child / "results" / "figures_publication").exists():
            run_dirs.append(child)
    return run_dirs


def normalize_run_dir(run_dir: Path) -> Path:
    """
    If the run contains a nested results/ folder, target that.
    """
    if (run_dir / "figures").exists() or (run_dir / "figures_publication").exists():
        return run_dir
    if (run_dir / "results").exists():
        return run_dir / "results"
    return run_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive_dir", type=str, default="results_archive", help="Folder containing archived run result folders")
    ap.add_argument("--out_dir", type=str, default="montages", help="Where to save montage outputs")
    ap.add_argument("--no_contact_sheet", action="store_true", help="Disable cross-run contact sheet")
    ap.add_argument("--tile_w", type=int, default=850)
    ap.add_argument("--tile_h", type=int, default=540)
    ap.add_argument("--cols", type=int, default=2)
    args = ap.parse_args()

    archive_dir = Path(args.archive_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not archive_dir.exists():
        raise SystemExit(f"archive_dir not found: {archive_dir}")

    run_dirs_raw = list_run_dirs(archive_dir)
    if not run_dirs_raw:
        raise SystemExit(f"No run folders found in {archive_dir}. Expected subfolders with figures/ or figures_publication/")

    run_dirs = [normalize_run_dir(d) for d in run_dirs_raw]

    # Per-run montages
    for raw, run_dir in zip(run_dirs_raw, run_dirs):
        out_path = out_dir / f"{raw.name}__montage.png"
        make_run_montage(
            run_dir=run_dir,
            out_path=out_path,
            tile_size=(args.tile_w, args.tile_h),
            cols=args.cols,
        )
        print(f"[OK] Wrote: {out_path}")

    # Cross-run contact sheet
    if not args.no_contact_sheet:
        cs_out = out_dir / "CONTACT_SHEET__method_vs_bo.png"
        make_contact_sheet(run_dirs=[normalize_run_dir(d) for d in run_dirs_raw], out_path=cs_out)
        print(f"[OK] Wrote: {cs_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
