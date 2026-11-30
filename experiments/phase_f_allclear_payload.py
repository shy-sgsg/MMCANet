"""按冻结角色清单获取并核验AllClear指定SAR/Optical载荷。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4


ALLOWED_SPLITS = {"train", "development"}
REQUIRED_PATH_FIELDS = (
    "sar_path",
    "optical_path",
    "optical_cloud_shadow_mask_path",
)
EXPECTED_BAND_COUNTS = {"sar": 2, "optical": 13, "mask": 5}
PACKAGE_BASE_URL = "https://allclear.cs.cornell.edu/dataset/allclear/data"
DOWNLOAD_TIMEOUT_SECONDS = 300


def select_requested_rows(rows: list[dict[str, str]], sample_ids: list[str]) -> list[dict[str, str]]:
    """只接受冻结清单中的train/development样本。"""
    if not sample_ids:
        raise ValueError("必须明确列出冻结清单中的样本ID")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("请求中存在重复样本ID")
    by_id: dict[str, dict[str, str]] = {}
    for row in rows:
        sample_id = row.get("sample_id", "")
        if not sample_id or sample_id in by_id:
            raise ValueError("冻结清单存在空样本ID或重复样本ID")
        by_id[sample_id] = row

    selected = []
    for sample_id in sample_ids:
        row = by_id.get(sample_id)
        if row is None:
            raise ValueError(f"样本不在冻结清单中：{sample_id}")
        split = row.get("split", "").strip().lower()
        if split not in ALLOWED_SPLITS:
            raise ValueError(f"拒绝访问受保护角色样本：{sample_id}（{split or '未标角色'}）")
        roi_id = row.get("roi_id", "")
        if not roi_id or row.get("source_group_id") != roi_id:
            raise ValueError(f"样本来源组与ROI不一致：{sample_id}")
        for field in REQUIRED_PATH_FIELDS:
            relative = PurePosixPath(row.get(field, ""))
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                raise ValueError(f"冻结清单包含不安全的相对路径：{sample_id} / {field}")
            if relative.parts[0] != roi_id:
                raise ValueError(f"影像路径超出冻结ROI：{sample_id} / {field}")
        selected.append(row)
    return selected


def find_unique_archive_member(member_names: list[str], expected_relative_path: str) -> str:
    """在官方ROI包内按冻结相对路径唯一匹配成员，模糊或重复匹配即失败。"""
    expected = PurePosixPath(expected_relative_path)
    if expected.is_absolute() or ".." in expected.parts or not expected.parts:
        raise ValueError("冻结清单中的影像路径不是安全相对路径")
    expected_text = expected.as_posix()
    matches = []
    for name in member_names:
        normalized = name.replace("\\", "/").lstrip("./")
        member_path = PurePosixPath(normalized)
        if member_path.is_absolute() or ".." in member_path.parts:
            continue
        if normalized == expected_text or normalized.endswith("/" + expected_text):
            matches.append(name)
    if not matches:
        raise ValueError(f"官方ROI包缺少冻结文件：{expected_text}")
    if len(matches) != 1:
        raise ValueError(f"官方ROI包中存在多个匹配成员：{expected_text}")
    return matches[0]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download_with_curl_fallback(
    url: str,
    roi_id: str,
    temporary_path: Path,
    timeout_seconds: int,
    previous_attempts: int,
) -> dict:
    """Python TLS握手反复失败时，使用系统curl按Range续传同一官方包。"""
    head = subprocess.run(
        [
            "curl", "--head", "--location", "--fail", "--silent", "--show-error",
            "--max-time", "60", url,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=65,
    )
    if head.returncode != 0:
        raise IOError(f"curl无法读取官方包长度：{roi_id}；{head.stderr.strip()}")
    lengths = re.findall(r"(?im)^Content-Length:\s*(\d+)\s*$", head.stdout)
    if not lengths:
        raise ValueError(f"curl HEAD响应缺少Content-Length：{roi_id}")
    expected_size = int(lengths[-1])
    if expected_size <= 0:
        raise ValueError(f"官方包长度无效：{roi_id}，长度={expected_size}")

    initial_offset = temporary_path.stat().st_size if temporary_path.exists() else 0
    free_bytes = shutil.disk_usage(temporary_path.parent).free
    if free_bytes < expected_size - initial_offset + 64 * 1024 * 1024:
        raise OSError(
            f"curl续传临时空间不足：需要{expected_size - initial_offset + 64 * 1024 * 1024}字节，"
            f"当前可用{free_bytes}字节"
        )

    last_error = "未知curl错误"
    for curl_attempt in range(1, 5):
        command = [
            "curl", "--fail", "--location", "--silent", "--show-error",
            "--connect-timeout", "30", "--max-time", str(timeout_seconds),
            "--continue-at", "-", "--output", str(temporary_path), url,
        ]
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds + 35,
        )
        received = temporary_path.stat().st_size if temporary_path.exists() else 0
        if received == expected_size:
            return {
                "url": url,
                "bytes": expected_size,
                "sha256": sha256_file(temporary_path),
                "timeout_seconds": timeout_seconds,
                "resume_requests": previous_attempts + curl_attempt - 1,
                "transport": "curl_range_fallback",
                "curl_attempts": curl_attempt,
            }
        if received > expected_size:
            temporary_path.unlink(missing_ok=True)
            raise IOError(f"curl下载超过官方包声明长度：{roi_id}，应为{expected_size}，实为{received}")
        last_error = result.stderr.strip() or f"curl返回码{result.returncode}，已接收{received}/{expected_size}字节"
        if curl_attempt < 4:
            time.sleep(min(2 ** (curl_attempt - 1), 5))
    raise IOError(f"curl四次有限尝试后仍未完成官方包：{roi_id}；{last_error}")


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def download_roi_package(
    roi_id: str,
    temporary_path: Path,
    timeout_seconds: int = DOWNLOAD_TIMEOUT_SECONDS,
) -> dict:
    if not roi_id.startswith("roi") or not roi_id[3:].isdigit():
        raise ValueError(f"ROI标识格式无效：{roi_id}")
    if not 30 <= timeout_seconds <= 600:
        raise ValueError("单个ROI包读取超时必须在30至600秒之间")
    url = f"{PACKAGE_BASE_URL}/{roi_id}.tar.gz"
    expected_size = None
    last_error = None
    max_attempts = 4
    for attempt in range(1, max_attempts + 1):
        offset = temporary_path.stat().st_size if temporary_path.exists() else 0
        if expected_size is not None and offset == expected_size:
            return {
                "url": url,
                "bytes": expected_size,
                "sha256": sha256_file(temporary_path),
                "timeout_seconds": timeout_seconds,
                "resume_requests": attempt - 1,
            }
        headers = {"User-Agent": "MMCANet-PhaseF-Research/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = Request(url, headers=headers)
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                status = getattr(response, "status", None)
                if status is None and hasattr(response, "getcode"):
                    status = response.getcode()
                status = 200 if status is None else int(status)
                content_length = response.headers.get("Content-Length")
                content_range = response.headers.get("Content-Range")
                if status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range or "")
                    if match is None:
                        raise ValueError(f"官方包续传缺少有效Content-Range：{roi_id}")
                    range_start, range_end, range_total = map(int, match.groups())
                    if range_start != offset or range_end < range_start or range_total <= range_end:
                        raise ValueError(f"官方包续传范围不连续：{roi_id}，起点={range_start}，已收={offset}")
                    if content_length is not None and int(content_length) != range_end - range_start + 1:
                        raise ValueError(f"官方包续传长度与Content-Range不符：{roi_id}")
                    response_total = range_total
                    write_mode = "ab"
                elif status == 200:
                    if content_length is None:
                        raise ValueError(f"官方包未提供Content-Length：{roi_id}")
                    response_total = int(content_length)
                    if offset:
                        temporary_path.unlink()
                        offset = 0
                    write_mode = "xb"
                else:
                    raise IOError(f"官方包HTTP状态异常：{roi_id}，HTTP {status}")

                if expected_size is not None and response_total != expected_size:
                    raise ValueError(f"官方包总长度在续传前后改变：{roi_id}")
                expected_size = response_total
                free_bytes = shutil.disk_usage(temporary_path.parent).free
                if free_bytes < expected_size - offset + 64 * 1024 * 1024:
                    raise OSError(
                        f"临时空间不足：需要{expected_size - offset + 64 * 1024 * 1024}字节，"
                        f"当前可用{free_bytes}字节"
                    )
                with temporary_path.open(write_mode) as output:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        output.write(block)
        except HTTPError as error:
            if 400 <= error.code < 500 and error.code not in {408, 429}:
                raise
            last_error = error
        except (OSError, TimeoutError) as error:
            last_error = error

        received = temporary_path.stat().st_size if temporary_path.exists() else 0
        if expected_size is not None and received == expected_size:
            return {
                "url": url,
                "bytes": expected_size,
                "sha256": sha256_file(temporary_path),
                "timeout_seconds": timeout_seconds,
                "resume_requests": attempt - 1,
            }
        if expected_size is not None and received > expected_size:
            temporary_path.unlink(missing_ok=True)
            raise IOError(f"官方包下载超过声明长度：{roi_id}，应为{expected_size}，实为{received}")
        if expected_size is None:
            if attempt < max_attempts:
                time.sleep(min(2 ** (attempt - 1), 5))
                continue
            if isinstance(last_error, (OSError, TimeoutError)):
                return _download_with_curl_fallback(
                    url, roi_id, temporary_path, timeout_seconds, previous_attempts=max_attempts
                )
            raise IOError(f"官方包四次有限尝试后仍未取得总长度：{roi_id}；最后错误={last_error}") from last_error
        last_error = last_error or IOError(
            f"官方包下载未完成：{roi_id}，应为{expected_size}，实为{received}"
        )
        if attempt < max_attempts:
            time.sleep(min(2 ** (attempt - 1), 5))

    received = temporary_path.stat().st_size if temporary_path.exists() else 0
    raise IOError(
        f"官方包四次有限尝试后仍不完整：{roi_id}，应为{expected_size}，实为{received}；"
        f"最后错误={type(last_error).__name__}: {last_error}"
    ) from last_error


def extract_requested_files(package_path: Path, expected_paths: list[str], output_root: Path) -> dict[str, dict]:
    extracted = {}
    with tarfile.open(package_path, mode="r:gz") as archive:
        members = archive.getmembers()
        member_names = [member.name for member in members]
        by_name = {member.name: member for member in members}
        for expected_path in expected_paths:
            member_name = find_unique_archive_member(member_names, expected_path)
            member = by_name[member_name]
            if not member.isfile():
                raise ValueError(f"冻结影像不是普通文件：{expected_path}")
            destination = output_root / "source_files" / expected_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                raise FileExistsError(f"拒绝覆盖已存在的影像：{destination}")
            source = archive.extractfile(member)
            if source is None:
                raise IOError(f"无法读取官方包成员：{member_name}")
            digest = hashlib.sha256()
            copied = 0
            with source, destination.open("xb") as output:
                while True:
                    block = source.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
                    digest.update(block)
                    copied += len(block)
            if copied != member.size:
                raise IOError(f"官方包成员解压长度不一致：{expected_path}")
            extracted[expected_path] = {
                "archive_member": member_name,
                "path": str(destination),
                "bytes": copied,
                "sha256": digest.hexdigest(),
            }
    return extracted


def inspect_raster(path: Path) -> dict:
    import numpy as np
    from osgeo import gdal, osr

    gdal.UseExceptions()
    osr.UseExceptions()
    dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
    if dataset is None:
        raise ValueError(f"GDAL无法解码栅格：{path}")
    geotransform = dataset.GetGeoTransform(can_return_null=True)
    projection = dataset.GetProjectionRef()
    if geotransform is None or not projection:
        raise ValueError(f"栅格缺少地理变换或投影：{path}")
    spatial_reference = osr.SpatialReference()
    spatial_reference.ImportFromWkt(projection)
    authority = (
        spatial_reference.GetAuthorityCode(None)
        or spatial_reference.GetAuthorityCode("PROJCS")
        or spatial_reference.GetAuthorityCode("GEOGCS")
    )
    bands = []
    for index in range(1, dataset.RasterCount + 1):
        band = dataset.GetRasterBand(index)
        array = band.ReadAsArray()
        if array is None:
            raise ValueError(f"无法读取栅格波段：{path} / {index}")
        valid = np.isfinite(array)
        nodata = band.GetNoDataValue()
        if nodata is not None and math.isfinite(float(nodata)):
            valid &= array != nodata
        values = array[valid]
        if values.size == 0:
            raise ValueError(f"栅格波段没有有效像元：{path} / {index}")
        quantiles = np.quantile(values.astype(np.float64, copy=False), [0.01, 0.05, 0.5, 0.95, 0.99])
        bands.append(
            {
                "index": index,
                "description": band.GetDescription(),
                "data_type": gdal.GetDataTypeName(band.DataType),
                "nodata": nodata,
                "finite_percentage": float(np.isfinite(array).mean() * 100.0),
                "valid_percentage": float(valid.mean() * 100.0),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "mean": float(values.mean(dtype=np.float64)),
                "std": float(values.std(dtype=np.float64)),
                "quantiles_01_05_50_95_99": [float(value) for value in quantiles],
                "metadata": band.GetMetadata(),
            }
        )
    result = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "width": dataset.RasterXSize,
        "height": dataset.RasterYSize,
        "band_count": dataset.RasterCount,
        "crs_authority_code": authority,
        "projection_wkt": projection,
        "geotransform": [float(value) for value in geotransform],
        "pixel_spacing_magnitude": [abs(float(geotransform[1])), abs(float(geotransform[5]))],
        "extent": {
            "left": float(geotransform[0]),
            "top": float(geotransform[3]),
            "right": float(geotransform[0] + dataset.RasterXSize * geotransform[1]),
            "bottom": float(geotransform[3] + dataset.RasterYSize * geotransform[5]),
        },
        "bands": bands,
    }
    dataset = None
    return result


def check_sample_grid(sample: dict, rasters: dict[str, dict]) -> list[str]:
    errors = []
    reference = rasters["sar"]
    for name, expected_count in EXPECTED_BAND_COUNTS.items():
        raster = rasters[name]
        if raster["band_count"] != expected_count or len(raster["bands"]) != expected_count:
            errors.append(f"{sample['sample_id']}：{name}通道数不是{expected_count}")
    for name in ("optical", "mask"):
        candidate = rasters[name]
        if (candidate["width"], candidate["height"]) != (reference["width"], reference["height"]):
            errors.append(f"{sample['sample_id']}：{name}与SAR尺寸不同")
        same_crs = _same_crs(candidate, reference)
        if not same_crs:
            errors.append(f"{sample['sample_id']}：{name}与SAR CRS不同")
        if any(abs(a - b) > 1e-8 for a, b in zip(candidate["geotransform"], reference["geotransform"])):
            errors.append(f"{sample['sample_id']}：{name}与SAR仿射变换不同")
    pixel_spacing = reference["pixel_spacing_magnitude"]
    if any(abs(value - 10.0) > 1e-5 for value in pixel_spacing):
        errors.append(f"{sample['sample_id']}：SAR像元间距不是10米")
    for name, raster in rasters.items():
        if any(band["valid_percentage"] < 100.0 for band in raster["bands"]):
            errors.append(f"{sample['sample_id']}：{name}存在NaN或NoData像元")
    return errors


def _same_crs(left: dict, right: dict) -> bool:
    left_code = left.get("crs_authority_code")
    right_code = right.get("crs_authority_code")
    if left_code is not None and right_code is not None:
        return left_code == right_code
    left_wkt = left.get("projection_wkt")
    right_wkt = right.get("projection_wkt")
    if not left_wkt or not right_wkt:
        return False
    try:
        from osgeo import osr
    except ImportError:
        return left_wkt == right_wkt
    osr.UseExceptions()
    left_srs = osr.SpatialReference()
    right_srs = osr.SpatialReference()
    try:
        left_srs.ImportFromWkt(left_wkt)
        right_srs.ImportFromWkt(right_wkt)
    except Exception:
        return left_wkt == right_wkt
    left_is_crs = bool(left_srs.IsProjected() or left_srs.IsGeographic())
    right_is_crs = bool(right_srs.IsProjected() or right_srs.IsGeographic())
    if not left_is_crs or not right_is_crs:
        return left_wkt == right_wkt
    return bool(left_srs.IsSame(right_srs))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(path)


def validate_download_workers(workers: int) -> int:
    if not 1 <= workers <= 8:
        raise ValueError("并发下载数必须在1至8之间")
    return workers


def process_roi(
    roi_id: str,
    roi_rows: list[dict[str, str]],
    output_root: Path,
    timeout_seconds: int = DOWNLOAD_TIMEOUT_SECONDS,
    resume_archive_path: Path | None = None,
    temporary_dir: Path | None = None,
) -> tuple[dict, list[dict]]:
    expected_paths = sorted({row[field] for row in roi_rows for field in REQUIRED_PATH_FIELDS})
    package_dir = temporary_dir or Path(tempfile.gettempdir())
    package_dir.mkdir(parents=True, exist_ok=True)
    package_path = resume_archive_path or (package_dir / f"phase_f_{roi_id}_{os.getpid()}_{uuid4().hex}.tar.gz")
    if resume_archive_path is not None and not package_path.is_file():
        raise FileNotFoundError(f"要求续传的官方ROI包分片不存在：{package_path}")
    started = time.perf_counter()
    completed = False
    try:
        package_record = download_roi_package(roi_id, package_path, timeout_seconds)
        package_record["download_seconds"] = time.perf_counter() - started
        extracted = extract_requested_files(package_path, expected_paths, output_root)
        completed = True
    except Exception as error:
        if package_path.exists():
            raise IOError(
                f"{type(error).__name__}: {error}；官方包分片保留于{package_path}"
            ) from error
        raise
    finally:
        if completed:
            package_path.unlink(missing_ok=True)

    package_record["保留官方归档"] = False
    samples = []
    for row in roi_rows:
        raster_records = {}
        for name, field in (
            ("sar", "sar_path"),
            ("optical", "optical_path"),
            ("mask", "optical_cloud_shadow_mask_path"),
        ):
            record = extracted[row[field]]
            raster_records[name] = inspect_raster(Path(record["path"]))
            raster_records[name]["archive_member"] = record["archive_member"]
        sample_record = {
            "sample_id": row["sample_id"],
            "split": row["split"],
            "official_role": row.get("official_role", ""),
            "development_role": row.get("development_role", ""),
            "source_group_id": row["source_group_id"],
            "roi_id": roi_id,
            "sar_path": row["sar_path"],
            "optical_path": row["optical_path"],
            "optical_cloud_shadow_mask_path": row["optical_cloud_shadow_mask_path"],
            "sar_representation": row.get("sar_representation", ""),
            "time_gap_hours": float(row["time_gap_hours"]),
            "raster": raster_records,
        }
        errors = check_sample_grid(sample_record, raster_records)
        sample_record["合同状态"] = "PASS" if not errors else "FAIL"
        sample_record["合同错误"] = errors
        samples.append(sample_record)
    return package_record, samples


def run(
    manifest_path: Path,
    sample_ids: list[str],
    output_root: Path,
    evidence_json: Path | None = None,
    workers: int = 1,
    timeout_seconds: int = DOWNLOAD_TIMEOUT_SECONDS,
    resume_archives: dict[str, Path] | None = None,
    temporary_dir: Path | None = None,
) -> dict:
    validate_download_workers(workers)
    if not 30 <= timeout_seconds <= 600:
        raise ValueError("单个ROI包读取超时必须在30至600秒之间")
    rows = select_requested_rows(read_manifest(manifest_path), sample_ids)
    output_root.mkdir(parents=True, exist_ok=False)
    package_dir = temporary_dir or (output_root / "package_tmp")
    package_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "标题": "AllClear冻结角色载荷与栅格合同核验",
        "来源清单": str(manifest_path),
        "来源清单SHA256": sha256_file(manifest_path),
        "官方角色限制": ["train", "development"],
        "受保护载荷访问": False,
        "结果目录": str(output_root),
        "请求样本数": len(rows),
        "请求样本ID": list(sample_ids),
        "并发下载数": workers,
        "单个ROI包读取超时秒": timeout_seconds,
        "临时包目录": str(package_dir),
        "样本": [],
        "ROI包": {},
        "ROI失败": [],
        "合同错误": [],
    }
    by_roi: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_roi.setdefault(row["roi_id"], []).append(row)
    roi_order = list(by_roi)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                process_roi,
                roi_id,
                by_roi[roi_id],
                output_root,
                timeout_seconds,
                (resume_archives or {}).get(roi_id),
                package_dir,
            ): roi_id
            for roi_id in roi_order
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            roi_id = futures[future]
            try:
                package_record, roi_samples = future.result()
                result["ROI包"][roi_id] = package_record
                result["样本"].extend(roi_samples)
                for sample_record in roi_samples:
                    result["合同错误"].extend(sample_record["合同错误"])
            except Exception as error:
                result["ROI失败"].append(
                    {"roi_id": roi_id, "错误": f"{type(error).__name__}: {error}"}
                )
            print(f"载荷进度：{completed}/{len(roi_order)}个ROI；成功{len(result['ROI包'])}个", flush=True)
            result["样本"].sort(key=lambda item: sample_ids.index(item["sample_id"]))
            result["qualification"] = "IN_PROGRESS"
            write_json(output_root / "载荷核验清单.json", result)
    complete = len(result["样本"]) == len(rows) and len(result["ROI包"]) == len(by_roi)
    result["完成样本数"] = len(result["样本"])
    result["完成ROI数"] = len(result["ROI包"])
    result["qualification"] = "PASS" if complete and not result["合同错误"] and not result["ROI失败"] else "FAIL"
    write_json(output_root / "载荷核验清单.json", result)
    if evidence_json is not None:
        if evidence_json.exists():
            raise FileExistsError(f"拒绝覆盖核验证据：{evidence_json}")
        write_json(evidence_json, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="只获取冻结清单指定的AllClear train/development影像")
    parser.add_argument("--manifest", type=Path, required=True, help="F2冻结样本CSV")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--sample-id", action="append", help="要获取的冻结样本ID，可重复指定")
    selection.add_argument(
        "--all-train-development",
        action="store_true",
        help="处理冻结清单全部train/development样本；其他角色不会进入选择",
    )
    selection.add_argument(
        "--sample-id-file",
        type=Path,
        help="按文件逐行读取待核验样本ID，用于只续取未完成的冻结样本",
    )
    parser.add_argument("--output-root", type=Path, required=True, help="新的外部数据输出目录")
    parser.add_argument("--evidence-json", type=Path, help="可选的Git工作区核验证据副本路径")
    parser.add_argument("--workers", type=int, default=4, help="ROI包并发数，范围1至8")
    parser.add_argument("--download-timeout-seconds", type=int, default=DOWNLOAD_TIMEOUT_SECONDS, help="单个ROI读取超时，范围30至600秒")
    parser.add_argument("--temporary-dir", type=Path, help="官方包分片临时目录；默认使用本run目录内的package_tmp")
    parser.add_argument(
        "--resume-archive",
        action="append",
        default=[],
        metavar="ROI_ID=PATH",
        help="将已有官方ROI包分片续传；可重复指定",
    )
    args = parser.parse_args()
    try:
        if args.all_train_development:
            sample_ids = [
                row["sample_id"]
                for row in read_manifest(args.manifest)
                if row.get("split", "").strip().lower() in ALLOWED_SPLITS
            ]
        elif args.sample_id_file is not None:
            sample_ids = [
                line.strip()
                for line in args.sample_id_file.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
        else:
            sample_ids = args.sample_id or []
        resume_archives = {}
        for entry in args.resume_archive:
            roi_id, separator, archive_path = entry.partition("=")
            if not separator or not archive_path or roi_id in resume_archives:
                raise ValueError("续传参数格式必须为唯一的ROI_ID=PATH")
            resume_archives[roi_id] = Path(archive_path)
        result = run(
            args.manifest,
            sample_ids,
            args.output_root,
            args.evidence_json,
            args.workers,
            args.download_timeout_seconds,
            resume_archives,
            args.temporary_dir,
        )
    except Exception as error:  # 命令行边界保留错误并以中文汇报
        print(f"载荷核验失败：{type(error).__name__}: {error}")
        return 2
    print(f"载荷核验完成：{len(result['样本'])}个样本，资格={result['qualification']}")
    print(f"核验证据：{args.output_root / '载荷核验清单.json'}")
    return 0 if result["qualification"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
