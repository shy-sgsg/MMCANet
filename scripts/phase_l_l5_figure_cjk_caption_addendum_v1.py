"""为L5冻结预览重排可读中文图题；不重算或改变图像面板像素。"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageChops


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = (
    ROOT
    / "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_real_rtc_screen_20261218_v1z/evaluation/attempt_01/figures"
)
DEFAULT_OUTPUT_DIR = DEFAULT_SOURCE_DIR.parent / "figures_cjk_caption_supplement_v1"
FONT_FAMILY = "Noto Sans CJK SC"
IMAGE_SIZE = (2080, 1088)
PANEL_BOXES = (
    (25, 100, 495, 570),
    (545, 100, 1015, 570),
    (1065, 100, 1535, 570),
    (1585, 100, 2055, 570),
    (25, 612, 495, 1082),
    (545, 612, 1015, 1082),
    (1065, 612, 1535, 1082),
    (1585, 612, 2055, 1082),
)
PANEL_TITLES = (
    "Anchor RTC（10 m）",
    "M3 含噪 pseudo-target",
    "Bicubic",
    "Lee + Bicubic",
    "EDSR M1",
    "EDSR M3 equal",
    "EDSR RRNS",
    "DN→SR M1",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_cjk_font() -> Path:
    result = subprocess.run(
        ["fc-match", "-f", "%{file}", FONT_FAMILY],
        check=True,
        capture_output=True,
        text=True,
    )
    path = Path(result.stdout.strip())
    if not path.is_file():
        raise FileNotFoundError(f"找不到CJK字体文件：{path}")
    return path


def _centered_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    center_x: int,
    top: int,
    font: ImageFont.FreeTypeFont,
) -> None:
    left, upper, right, lower = draw.textbbox((0, 0), text, font=font)
    x = int(center_x - (right - left) / 2 - left)
    draw.text((x, top), text, fill="black", font=font)


def recompose_figures(
    source_dir: Path,
    output_dir: Path,
    *,
    font_path: Path | None = None,
    expected_count: int = 8,
) -> dict[str, Any]:
    """重排标题并逐像素保留八个既有预览面板。"""
    sources = sorted(source_dir.glob("*.png"))
    if len(sources) != expected_count:
        raise ValueError(f"预览图数量应为{expected_count}，实际为{len(sources)}")
    if output_dir.exists():
        raise FileExistsError(f"补充图目录已存在，拒绝覆盖：{output_dir}")
    font_path = font_path or find_cjk_font()
    title_font = ImageFont.truetype(str(font_path), 24, index=2)
    note_font = ImageFont.truetype(str(font_path), 16, index=2)
    panel_font = ImageFont.truetype(str(font_path), 20, index=2)
    output_dir.mkdir(parents=True)

    figure_records: list[dict[str, str]] = []
    for source in sources:
        with Image.open(source) as loaded:
            original = loaded.convert("L")
        if original.size != IMAGE_SIZE:
            raise ValueError(f"预览图尺寸不符合冻结面板布局：{source.name} {original.size}")

        parts = source.stem.rsplit("_", 2)
        if len(parts) != 3:
            raise ValueError(f"预览图文件名缺少组、极化或日期：{source.name}")
        group_id, band, date_utc = parts
        canvas = Image.new("RGB", IMAGE_SIZE, "white")
        draw = ImageDraw.Draw(canvas)
        _centered_text(draw, f"{group_id} · {band.upper()} · {date_utc}", 1040, 3, title_font)
        _centered_text(
            draw,
            "保留冻结协议的 asinh 显示映射；仅补齐中文图题，不用于指标计算",
            1040,
            35,
            note_font,
        )

        for box, panel_title in zip(PANEL_BOXES, PANEL_TITLES, strict=True):
            left, top, right, bottom = box
            crop = original.crop(box)
            canvas.paste(crop.convert("RGB"), (left, top))
            _centered_text(draw, panel_title, (left + right) // 2, top - 41, panel_font)

        destination = output_dir / source.name
        canvas.save(destination, format="PNG", optimize=True)
        with Image.open(destination) as rendered:
            rendered_l = rendered.convert("L")
            for box in PANEL_BOXES:
                if ImageChops.difference(original.crop(box), rendered_l.crop(box)).getbbox() is not None:
                    raise AssertionError(f"重排时改变了图像面板像素：{source.name} {box}")
        figure_records.append(
            {
                "source_path": source.name,
                "source_sha256": sha256(source),
                "output_path": destination.name,
                "output_sha256": sha256(destination),
            }
        )

    manifest: dict[str, Any] = {
        "status": "complete_caption_only_recomposition",
        "source_directory": source_dir.as_posix(),
        "output_directory": output_dir.as_posix(),
        "source_figure_count": len(sources),
        "font_family": FONT_FAMILY,
        "font_path": font_path.as_posix(),
        "panel_pixels_changed": False,
        "model_inference_rerun": False,
        "metrics_recomputed": False,
        "display_transform": "原样保留原PNG中由冻结协议asinh映射产生的面板像素",
        "panel_titles_zh": list(PANEL_TITLES),
        "figures": figure_records,
    }
    manifest_path = output_dir / "figure_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest["figure_manifest_sha256"] = sha256(manifest_path)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    manifest = recompose_figures(args.source_dir, args.output_dir)
    print(
        f"L5补充图完成：{manifest['source_figure_count']}张；"
        "面板像素、评价指标和推理均未更改。"
    )
    print(f"补充图清单：{args.output_dir / 'figure_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
