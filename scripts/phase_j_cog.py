"""Small-window extraction from anonymous, range-readable Cloud Optimized GeoTIFFs."""

from __future__ import annotations

import hashlib
import struct
import warnings
from typing import Any

import numpy as np
import tifffile

from phase_j_public_data import PublicCOGDownloader


def _single_tile_tiff_bytes(compressed_tile: bytes, page: Any) -> bytes:
    """Wrap one encoded source tile in a minimal TIFF for GDAL/libtiff decoding."""
    byteorder = page.parent._parent.byteorder
    endian = "<" if byteorder == "<" else ">"
    image_width, image_height = int(page.tilewidth), int(page.tilelength)
    bits = int(page.bitspersample[0] if isinstance(page.bitspersample, tuple) else page.bitspersample)
    sample_format = int(page.sampleformat[0] if isinstance(page.sampleformat, tuple) else page.sampleformat)
    compression = int(page.compression)
    predictor = int(page.predictor)
    photometric = int(page.photometric)
    tags = [
        (256, 4, 1, image_width),
        (257, 4, 1, image_height),
        (258, 3, 1, bits),
        (259, 3, 1, compression),
        (262, 3, 1, photometric),
        (277, 3, 1, 1),
        (284, 3, 1, 1),
        (317, 3, 1, predictor),
        (322, 4, 1, image_width),
        (323, 4, 1, image_height),
        (324, 4, 1, 0),
        (325, 4, 1, len(compressed_tile)),
        (339, 3, 1, sample_format),
    ]
    tags.sort(key=lambda row: row[0])
    data_offset = 8 + 2 + 12 * len(tags) + 4
    entries = []
    for tag, field_type, count, value in tags:
        if tag == 324:
            value = data_offset
        if field_type == 3:
            field = struct.pack(endian + "H", value) + b"\0\0"
        else:
            field = struct.pack(endian + "I", value)
        entries.append(struct.pack(endian + "HHI", tag, field_type, count) + field)
    magic = struct.pack(endian + "H", 42)
    ifd_offset = struct.pack(endian + "I", 8)
    header = (b"II" if endian == "<" else b"MM") + magic + ifd_offset
    ifd = struct.pack(endian + "H", len(tags)) + b"".join(entries) + struct.pack(endian + "I", 0)
    return header + ifd + compressed_tile


def _decode_tile_with_gdal(compressed_tile: bytes, page: Any) -> np.ndarray:
    """Decode the original tile with GDAL when tifffile lacks a predictor codec."""
    from rasterio.errors import NotGeoreferencedWarning
    from rasterio.io import MemoryFile

    mini_tiff = _single_tile_tiff_bytes(compressed_tile, page)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with MemoryFile(mini_tiff) as memory:
            with memory.open() as dataset:
                decoded = dataset.read(1)
    return np.asarray(decoded)


def read_cog_window(
    downloader: PublicCOGDownloader,
    href: str,
    *,
    row_off: int,
    col_off: int,
    height: int,
    width: int,
) -> np.ndarray:
    """Read one single-band, tiled TIFF window without fetching unrelated image tiles."""
    if min(row_off, col_off) < 0 or min(height, width) <= 0:
        raise ValueError("window offsets must be nonnegative and window dimensions positive")
    reader = downloader.open_range_reader(href)
    dataset = None
    try:
        dataset = tifffile.TiffFile(reader)
        if not dataset.pages:
            raise ValueError("TIFF object has no image pages")
        page = dataset.pages[0]
        if not page.is_tiled:
            raise ValueError("remote COG must be internally tiled to keep window reads bounded")
        if int(page.samplesperpixel) != 1:
            raise ValueError("only single-band SAR assets are supported")
        orientation = page.tags.get("Orientation")
        if orientation is not None and int(orientation.value) != 1:
            raise ValueError("TIFF orientation must be top-left (1)")
        image_height, image_width = map(int, page.shape[-2:])
        if row_off + height > image_height or col_off + width > image_width:
            raise ValueError("requested window extends beyond the TIFF image")
        tile_height, tile_width = int(page.tilelength), int(page.tilewidth)
        tiles_across = (image_width + tile_width - 1) // tile_width
        tile_y0 = row_off // tile_height
        tile_y1 = (row_off + height - 1) // tile_height
        tile_x0 = col_off // tile_width
        tile_x1 = (col_off + width - 1) // tile_width
        offsets = page.dataoffsets
        bytecounts = page.databytecounts
        result = np.empty((height, width), dtype=page.dtype)

        for tile_y in range(tile_y0, tile_y1 + 1):
            for tile_x in range(tile_x0, tile_x1 + 1):
                tile_index = tile_y * tiles_across + tile_x
                if tile_index >= len(offsets) or tile_index >= len(bytecounts):
                    raise ValueError("TIFF tile index is outside the tile offset table")
                reader.seek(int(offsets[tile_index]))
                compressed_tile = reader.read(int(bytecounts[tile_index]))
                if len(compressed_tile) != int(bytecounts[tile_index]):
                    raise RuntimeError("short read while fetching a compressed TIFF tile")
                if int(page.predictor) == 3:
                    tile = _decode_tile_with_gdal(compressed_tile, page)
                else:
                    decoded, _, _ = page.decode(compressed_tile, tile_index)
                    tile = np.asarray(decoded)[0, :, :, 0]
                tile_row_start, tile_col_start = tile_y * tile_height, tile_x * tile_width
                overlap_row_start = max(row_off, tile_row_start)
                overlap_col_start = max(col_off, tile_col_start)
                overlap_row_end = min(row_off + height, tile_row_start + tile_height)
                overlap_col_end = min(col_off + width, tile_col_start + tile_width)
                source_row_start = overlap_row_start - tile_row_start
                source_col_start = overlap_col_start - tile_col_start
                source_row_end = overlap_row_end - tile_row_start
                source_col_end = overlap_col_end - tile_col_start
                dest_row_start = overlap_row_start - row_off
                dest_col_start = overlap_col_start - col_off
                dest_row_end = overlap_row_end - row_off
                dest_col_end = overlap_col_end - col_off
                result[dest_row_start:dest_row_end, dest_col_start:dest_col_end] = tile[
                    source_row_start:source_row_end, source_col_start:source_col_end
                ]
        reader.finish(completed=True, window_sha256=hashlib.sha256(result.tobytes()).hexdigest())
        return result
    except Exception as exc:
        reader.finish(completed=False, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if dataset is not None:
            dataset.close()
        reader.close()
