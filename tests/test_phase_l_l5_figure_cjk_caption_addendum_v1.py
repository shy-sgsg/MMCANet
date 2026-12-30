from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.phase_l_l5_figure_cjk_caption_addendum_v1 import (
    IMAGE_SIZE,
    PANEL_BOXES,
    recompose_figures,
)


def test_caption_addendum_preserves_all_panel_pixels_and_is_fail_closed(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    output_dir = tmp_path / "figures_cjk"
    pixels = np.zeros((IMAGE_SIZE[1], IMAGE_SIZE[0]), dtype=np.uint8)
    for index, (left, top, right, bottom) in enumerate(PANEL_BOXES, start=1):
        pixels[top:bottom, left:right] = index * 17
    source = source_dir / "AGR-01_VV_2026-10-01.png"
    Image.fromarray(pixels).save(source)

    manifest = recompose_figures(source_dir, output_dir, expected_count=1)

    assert manifest["panel_pixels_changed"] is False
    assert manifest["model_inference_rerun"] is False
    assert manifest["metrics_recomputed"] is False
    with Image.open(source) as original, Image.open(output_dir / source.name) as rendered:
        original_gray = original.convert("L")
        rendered_gray = rendered.convert("L")
        for box in PANEL_BOXES:
            assert np.array_equal(
                np.asarray(original_gray.crop(box)),
                np.asarray(rendered_gray.crop(box)),
            )
    with pytest.raises(FileExistsError):
        recompose_figures(source_dir, output_dir, expected_count=1)


def test_caption_addendum_rejects_wrong_source_count(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    with pytest.raises(ValueError, match="预览图数量"):
        recompose_figures(source_dir, tmp_path / "out", expected_count=1)
