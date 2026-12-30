"""对 Copernicus Data Space Sentinel-1 API 执行无凭据小型访问试点。"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests


CATALOGUE_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
NODES_ROOT = "https://download.dataspace.copernicus.eu/odata/v1/Products"
PRODUCT_TYPE = "IW_SLC__1S"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _host(url: str) -> str:
    return urlparse(url).hostname or ""


def probe_cdse(timeout_s: float = 20.0) -> dict[str, Any]:
    started = _utc_now()
    product_filter = (
        "Collection/Name eq 'SENTINEL-1' and "
        "Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' "
        f"and att/OData.CSC.StringAttribute/Value eq '{PRODUCT_TYPE}')"
    )
    evidence: dict[str, Any] = {
        "status": "started",
        "started_utc": started,
        "client": {"python": sys.version, "platform": platform.platform(), "requests": requests.__version__},
        "authentication_provided": False,
        "full_product_downloaded": False,
        "catalogue": {"host": _host(CATALOGUE_URL), "product_type": PRODUCT_TYPE},
    }
    session = requests.Session()
    try:
        response = session.get(
            CATALOGUE_URL,
            params={
                "$filter": product_filter,
                "$orderby": "ContentDate/Start desc",
                "$top": "1",
                "$expand": "Locations",
            },
            timeout=timeout_s,
        )
        evidence["catalogue"].update(
            {
                "http_status": response.status_code,
                "content_type": response.headers.get("Content-Type"),
                "elapsed_s": round(response.elapsed.total_seconds(), 3),
            }
        )
        response.raise_for_status()
        payload = response.json()
        products = payload.get("value", [])
        evidence["catalogue"]["product_count"] = len(products)
        if not products:
            evidence["status"] = "no_matching_product"
            return evidence
        product = products[0]
        product_id = str(product["Id"])
        evidence["catalogue"]["candidate"] = {
            "id": product_id,
            "name": product.get("Name"),
            "content_date": product.get("ContentDate"),
            "s3_path": product.get("S3Path"),
            "locations_count": len(product.get("Locations", [])),
        }

        nodes_url = f"{NODES_ROOT}({product_id})/Nodes"
        nodes_response = session.get(nodes_url, timeout=timeout_s)
        nodes_response.raise_for_status()
        nodes_payload = nodes_response.json()
        nodes = nodes_payload.get("result", [])
        evidence["product_nodes"] = {
            "host": _host(nodes_url),
            "http_status": nodes_response.status_code,
            "top_level_node_count": len(nodes),
            "node_names": [str(item.get("Name", ""))[:160] for item in nodes[:8]],
        }

        # 仅发送 1 字节 Range；不跟随重定向，不读取响应体，不保存产品字节。
        download_url = f"{NODES_ROOT}({product_id})/$value"
        download_response = session.get(
            download_url,
            headers={"Range": "bytes=0-0"},
            timeout=timeout_s,
            allow_redirects=False,
            stream=True,
        )
        evidence["unauthenticated_download_probe"] = {
            "host": _host(download_url),
            "http_status": download_response.status_code,
            "content_type": download_response.headers.get("Content-Type"),
            "content_length": download_response.headers.get("Content-Length"),
            "content_range": download_response.headers.get("Content-Range"),
            "redirect_followed": False,
            "response_body_read": False,
            "authorization_provided": False,
        }
        download_response.close()
        evidence["status"] = "catalogue_and_nodes_reachable_download_auth_checked"
        return evidence
    except requests.RequestException as exc:
        response = getattr(exc, "response", None)
        evidence["status"] = "network_or_http_failure"
        evidence["failure"] = {
            "exception_type": type(exc).__name__,
            "message": str(exc)[:500],
            "http_status": response.status_code if response is not None else None,
            "host": _host(response.url) if response is not None and response.url else None,
        }
        return evidence
    except (ValueError, KeyError, TypeError) as exc:
        evidence["status"] = "unexpected_response"
        evidence["failure"] = {"exception_type": type(exc).__name__, "message": str(exc)[:500]}
        return evidence
    finally:
        session.close()
        evidence["ended_utc"] = _utc_now()


def main() -> int:
    parser = argparse.ArgumentParser(description="无凭据查询 Copernicus Data Space Sentinel-1 API")
    parser.add_argument("--output", type=Path, required=True, help="试点证据 JSON 输出路径")
    parser.add_argument("--timeout", type=float, default=20.0, help="每个请求的超时秒数")
    args = parser.parse_args()
    result = probe_cdse(timeout_s=args.timeout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0 if result["status"] in {
        "no_matching_product",
        "catalogue_and_nodes_reachable_download_auth_checked",
    } else 2


if __name__ == "__main__":
    raise SystemExit(main())
