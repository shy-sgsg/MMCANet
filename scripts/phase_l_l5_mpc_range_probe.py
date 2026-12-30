"""对固定 Sentinel-1 RTC COG 执行有严格字节上限的 HTTP Range 预检。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

AMENDMENT_PATH = Path("protocols/phase_l/phase_l_l5_mpc_asset_pilot_v1a_amendment.json")
COLLECTION_ID = "sentinel-1-rtc"
ITEM_ID = "S1C_IW_GRDH_1SDV_20261217T165948_20261217T170013_010817_015A74_rtc"
BAND = "vv"
RANGE_START = 0
RANGE_END = 65535
TOKEN_URL = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{COLLECTION_ID}"
ITEM_URL = f"https://planetarycomputer.microsoft.com/api/stac/v1/collections/{COLLECTION_ID}/items/{ITEM_ID}"
USER_AGENT = "JDSR-Phase-L5-range-preflight/1.0"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _get_json(url: str) -> tuple[dict[str, Any], int]:
    request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        value = json.load(response)
        if not isinstance(value, dict):
            raise ValueError("官方接口未返回 JSON 对象")
        return value, int(response.status)


def _run(output_path: Path) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(output_path)
    amendment = json.loads(AMENDMENT_PATH.read_text(encoding="utf-8"))
    if amendment.get("status") != "FROZEN_BEFORE_RETRY":
        raise ValueError("L5 COG Range 补充必须已冻结")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record: dict[str, Any] = {
        "status": "running",
        "protocol_id": amendment["protocol_id"],
        "amendment_sha256": _sha256(AMENDMENT_PATH),
        "item_id": ITEM_ID,
        "band": BAND,
        "requested_range": f"bytes={RANGE_START}-{RANGE_END}",
        "maximum_body_bytes": RANGE_END - RANGE_START + 1,
        "token_written_to_disk": False,
        "signed_url_written_to_disk": False,
        "asset_body_saved_to_disk": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
        "started_utc": started,
    }
    try:
        token_record, token_status = _get_json(TOKEN_URL)
        token = token_record.get("token")
        if not isinstance(token, str) or not token:
            raise PermissionError("官方匿名 SAS 接口未返回读取令牌")
        item, item_status = _get_json(ITEM_URL)
        properties = item.get("properties", {})
        asset = item.get("assets", {}).get(BAND)
        if item.get("id") != ITEM_ID or not asset or not asset.get("href"):
            raise ValueError("固定 STAC item 或 VV 资产不可用")
        if properties.get("platform") != "sentinel-1c" or properties.get("sat:relative_orbit") != 44:
            raise ValueError("固定 STAC item 的平台或相对轨道与协议不符")
        href = str(asset["href"])
        separator = "&" if "?" in href else "?"
        signed_href = href + separator + token.lstrip("?")
        request = urllib.request.Request(
            signed_href,
            headers={
                "Accept": "image/tiff,application/octet-stream;q=0.9,*/*;q=0.1",
                "Accept-Encoding": "identity",
                "Range": f"bytes={RANGE_START}-{RANGE_END}",
                "User-Agent": USER_AGENT,
            },
        )
        try:
            response = urllib.request.urlopen(request, timeout=30)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            status = int(response.status)
            content_range = response.headers.get("Content-Range")
            content_length = response.headers.get("Content-Length")
            response_bytes = b""
            if status == 206:
                response_bytes = response.read((RANGE_END - RANGE_START + 1) + 1)
                if len(response_bytes) > RANGE_END - RANGE_START + 1:
                    raise ValueError("Range 响應體超過凍結的 64 KiB 上限")
            expected_prefix = f"bytes {RANGE_START}-{RANGE_END}/"
            range_ok = status == 206 and isinstance(content_range, str) and content_range.startswith(expected_prefix)
            record.update({
                "status": "RANGE_CONFIRMED" if range_ok and len(response_bytes) == RANGE_END - RANGE_START + 1 else "RANGE_NOT_CONFIRMED",
                "anonymous_sas_http_status": token_status,
                "item_metadata_http_status": item_status,
                "sas_expiry_utc": token_record.get("msft:expiry"),
                "asset_http_status": status,
                "content_range": content_range,
                "content_length_header": content_length,
                "accept_ranges_header": response.headers.get("Accept-Ranges"),
                "response_body_bytes_read": len(response_bytes),
                "response_body_sha256": hashlib.sha256(response_bytes).hexdigest() if response_bytes else None,
                "tiff_magic_hex": response_bytes[:4].hex() if response_bytes else None,
                "range_preflight_passed": bool(range_ok and len(response_bytes) == RANGE_END - RANGE_START + 1),
                "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })
    except Exception as exc:
        record.update({
            "status": "FAILED",
            "failure_type": type(exc).__name__,
            "failure_message": str(exc) if "token" not in str(exc).lower() and "sig=" not in str(exc).lower() else "敏感授权内容已省略",
            "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
    record["source_code_sha256"] = _sha256(Path(__file__))
    output_path.write_text(json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="验证公开 COG 是否支持严格受限的 HTTP Range")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = _run(Path(args.output))
    print(json.dumps({key: result.get(key) for key in ("status", "asset_http_status", "content_range", "response_body_bytes_read", "range_preflight_passed")}, ensure_ascii=False, sort_keys=True))
    return 0 if result.get("range_preflight_passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
