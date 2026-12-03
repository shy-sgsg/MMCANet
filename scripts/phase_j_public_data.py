"""Bounded anonymous STAC and COG transfer helpers for Phase J."""

from __future__ import annotations

import hashlib
import http.client
from collections import OrderedDict
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit

BUCKET = "deafrica-sentinel-1"
REGION = "af-south-1"
BUCKET_HOST = f"{BUCKET}.s3.{REGION}.amazonaws.com"
ALLOWED_HOSTS = {"explorer.digitalearth.africa", BUCKET_HOST}
USER_AGENT = "MMCANet-Phase-J/1.0 (anonymous public research; no credentials)"
READ_BLOCK_BYTES = 256 * 1024


def sanitize_url_for_log(url: str) -> str:
    parts = urlsplit(url)
    if not parts.scheme or not parts.hostname:
        raise ValueError("URL must include a scheme and host")
    return urlunsplit((parts.scheme.lower(), parts.hostname.lower(), parts.path, "", ""))


def validate_public_https_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme != "https" or (parts.hostname or "").lower() not in ALLOWED_HOSTS:
        raise ValueError("URL host is outside the frozen anonymous allowlist")
    if parts.username or parts.password or parts.fragment or ".." in parts.path.split("/"):
        raise ValueError("userinfo, fragments, and parent path segments are forbidden")
    return url


def public_object_url(href: str) -> tuple[str, str]:
    """Return an allowlisted HTTPS URL and object key for a DE Africa asset."""
    parts = urlsplit(href)
    if parts.scheme == "s3":
        if parts.netloc != BUCKET or parts.query or parts.fragment:
            raise ValueError("only the public DE Africa S3 bucket is allowed")
        key = parts.path.lstrip("/")
        if not key or ".." in key.split("/"):
            raise ValueError("invalid DE Africa S3 object key")
        return f"https://{BUCKET_HOST}/{key}", key
    url = validate_public_https_url(href)
    if urlsplit(url).query:
        raise ValueError("COG object hrefs with query parameters are not accepted")
    key = urlsplit(url).path.lstrip("/")
    if not key or (urlsplit(url).hostname or "").lower() != BUCKET_HOST:
        raise ValueError("only direct HTTPS objects in the DE Africa bucket are allowed")
    return sanitize_url_for_log(url), key


def _header(headers: Mapping[str, Any], name: str) -> str | None:
    target = name.lower()
    for key, value in headers.items():
        if str(key).lower() == target:
            return str(value)
    return None


def _request(
    url: str,
    method: str,
    headers: Mapping[str, str],
    connect_timeout_seconds: float,
    read_timeout_seconds: float,
):
    """Issue one HTTPS request without following redirects."""
    validate_public_https_url(url)
    parts = urlsplit(url)
    target = parts.path or "/"
    if parts.query:
        target += "?" + parts.query
    connection = http.client.HTTPSConnection(
        parts.hostname,
        port=parts.port or 443,
        timeout=connect_timeout_seconds,
    )
    connection.request(method, target, headers=dict(headers))
    if connection.sock is not None:
        connection.sock.settimeout(read_timeout_seconds)
    try:
        response = connection.getresponse()
    except Exception:
        connection.close()
        raise
    return response, connection


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


class TransferBudget:
    """Persist and enforce a hard cumulative response-body byte cap."""

    def __init__(self, maximum_bytes: int, initial_bytes: int = 0, state_path: str | Path | None = None):
        if maximum_bytes <= 0 or initial_bytes < 0 or initial_bytes > maximum_bytes:
            raise ValueError("invalid transfer budget")
        self.maximum_bytes = int(maximum_bytes)
        self.state_path = Path(state_path) if state_path else None
        saved_bytes = 0
        if self.state_path and self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if int(state.get("limit_bytes", -1)) != self.maximum_bytes:
                raise ValueError("persisted transfer budget differs from frozen limit")
            saved_bytes = int(state.get("received_response_body_bytes", 0))
        self.received_bytes = max(int(initial_bytes), saved_bytes)
        if self.received_bytes > self.maximum_bytes:
            raise ValueError("persisted transfer budget already exceeds limit")

    @property
    def remaining_bytes(self) -> int:
        return self.maximum_bytes - self.received_bytes

    def reserve_request(self, maximum_response_bytes: int) -> None:
        if maximum_response_bytes < 0 or maximum_response_bytes > self.remaining_bytes:
            raise RuntimeError("frozen cumulative network byte limit would be exceeded")

    def consume(self, count: int) -> None:
        if count < 0 or count > self.remaining_bytes:
            raise RuntimeError("frozen cumulative network byte limit would be exceeded")
        self.received_bytes += count
        if self.state_path:
            _atomic_json(self.state_path, {
                "limit_bytes": self.maximum_bytes,
                "received_response_body_bytes": self.received_bytes,
                "last_updated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            })


class PublicCOGDownloader:
    """Fetch anonymous public COG objects through verified bounded Range requests."""

    def __init__(
        self,
        *,
        budget: TransferBudget,
        access_log_path: str | Path,
        chunk_size: int = 1024 * 1024,
        connect_timeout_seconds: float = 15,
        read_timeout_seconds: float = 20,
        deadline_monotonic: float | None = None,
        cancel_event: threading.Event | None = None,
    ):
        if chunk_size <= 0 or chunk_size > 1024 * 1024:
            raise ValueError("range chunk size must be within the frozen 1 MiB limit")
        self.budget = budget
        self.access_log_path = Path(access_log_path)
        self.chunk_size = int(chunk_size)
        self.connect_timeout_seconds = float(connect_timeout_seconds)
        self.read_timeout_seconds = float(read_timeout_seconds)
        self.deadline_monotonic = deadline_monotonic
        self.cancel_event = cancel_event

    def _check_running(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise InterruptedError("transfer cancelled")
        if self.deadline_monotonic is not None and time.monotonic() >= self.deadline_monotonic:
            raise TimeoutError("overall Phase J wall-clock deadline reached")

    def _set_body_read_timeout(self, connection: Any) -> None:
        self._check_running()
        timeout = self.read_timeout_seconds
        if self.deadline_monotonic is not None:
            timeout = min(timeout, self.deadline_monotonic - time.monotonic())
        if timeout <= 0:
            raise TimeoutError("overall Phase J wall-clock deadline reached")
        sock = getattr(connection, "sock", None)
        if sock is not None:
            sock.settimeout(timeout)

    def _perform(self, url: str, method: str, headers: Mapping[str, str]):
        self._check_running()
        connect_timeout = self.connect_timeout_seconds
        read_timeout = self.read_timeout_seconds
        if self.deadline_monotonic is not None:
            remaining = self.deadline_monotonic - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("overall Phase J wall-clock deadline reached")
            connect_timeout = min(connect_timeout, remaining)
            read_timeout = min(read_timeout, remaining)
        response, connection = _request(
            url,
            method,
            {"User-Agent": USER_AGENT, "Accept-Encoding": "identity", **dict(headers)},
            connect_timeout,
            read_timeout,
        )
        if 300 <= int(response.status) < 400:
            response.close()
            connection.close()
            raise RuntimeError("public acquisition redirects are rejected")
        return response, connection

    def fetch_metadata(self, url: str, *, maximum_response_bytes: int = 2 * 1024 * 1024) -> bytes:
        """Read one bounded JSON/STAC response body and count every received byte."""
        validate_public_https_url(url)
        start = time.time()
        received = 0
        self.budget.reserve_request(maximum_response_bytes + 1)
        response = connection = None
        try:
            response, connection = self._perform(url, "GET", {"Accept": "application/json"})
            if int(response.status) != 200:
                raise RuntimeError(f"metadata request returned HTTP {response.status}")
            content_length = _header(response.headers, "Content-Length")
            if content_length is not None and int(content_length) > maximum_response_bytes:
                raise RuntimeError("metadata response exceeds its per-request byte cap")
            body = bytearray()
            while len(body) <= maximum_response_bytes:
                self._check_running()
                request_size = min(READ_BLOCK_BYTES, maximum_response_bytes - len(body) + 1)
                self._set_body_read_timeout(connection)
                chunk = response.read(request_size)
                if not chunk:
                    break
                self.budget.consume(len(chunk))
                received += len(chunk)
                body.extend(chunk)
                if len(body) > maximum_response_bytes:
                    raise RuntimeError("metadata response exceeds its per-request byte cap")
            if content_length is not None and len(body) != int(content_length):
                raise RuntimeError("metadata response was shorter than Content-Length")
            _append_jsonl(self.access_log_path, {
                "method": "GET_METADATA", "url": sanitize_url_for_log(url), "status": int(response.status),
                "response_body_bytes": received, "recorded_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            })
            return bytes(body)
        except Exception as exc:
            _append_jsonl(self.access_log_path, {
                "method": "GET_METADATA", "url": sanitize_url_for_log(url), "response_body_bytes": received,
                "error": str(exc), "recorded_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            })
            raise
        finally:
            if response is not None:
                response.close()
            if connection is not None:
                connection.close()

    def _head(self, url: str) -> tuple[int, str]:
        response = connection = None
        try:
            response, connection = self._perform(url, "HEAD", {})
            if int(response.status) != 200:
                raise RuntimeError(f"object HEAD returned HTTP {response.status}")
            content_length = _header(response.headers, "Content-Length")
            etag = _header(response.headers, "ETag")
            if content_length is None or etag is None or etag.startswith("W/"):
                raise RuntimeError("object HEAD must provide a strong ETag and Content-Length")
            length = int(content_length)
            if length < 1 or length > self.budget.maximum_bytes:
                raise RuntimeError("object length is outside the frozen transfer limit")
            return length, etag
        finally:
            if response is not None:
                response.close()
            if connection is not None:
                connection.close()

    def open_range_reader(self, href: str) -> "PublicRangeFile":
        """Open a COG-like object as a bounded, ETag-pinned seekable range stream."""
        url, key = public_object_url(href)
        self._check_running()
        length, etag = self._head(url)
        return PublicRangeFile(self, url, key, length, etag)

    def _read_range(self, url: str, start: int, end: int, total_length: int, etag: str) -> bytes:
        expected = end - start + 1
        self.budget.reserve_request(expected)
        response = connection = None
        received = 0
        try:
            response, connection = self._perform(url, "GET", {
                "Range": f"bytes={start}-{end}",
                "If-Match": etag,
            })
            if int(response.status) != 206:
                raise RuntimeError(f"range request returned HTTP {response.status}, expected 206")
            actual_etag = _header(response.headers, "ETag")
            if actual_etag != etag:
                raise RuntimeError("range response ETag differs from the frozen object ETag")
            expected_range = f"bytes {start}-{end}/{total_length}"
            if _header(response.headers, "Content-Range") != expected_range:
                raise RuntimeError(f"Content-Range does not match request: expected {expected_range}")
            content_length = _header(response.headers, "Content-Length")
            if content_length is None or int(content_length) != expected:
                raise RuntimeError("range response Content-Length does not match requested byte range")
            body = bytearray()
            while len(body) < expected:
                self._check_running()
                self._set_body_read_timeout(connection)
                chunk = response.read(min(READ_BLOCK_BYTES, expected - len(body)))
                if not chunk:
                    break
                self.budget.consume(len(chunk))
                received += len(chunk)
                body.extend(chunk)
            if len(body) != expected:
                raise RuntimeError("range response ended before the requested byte count")
            return bytes(body)
        except Exception as exc:
            setattr(exc, "response_body_bytes", received)
            raise
        finally:
            if response is not None:
                response.close()
            if connection is not None:
                connection.close()


    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _verify_partial(path: Path, record: Mapping[str, Any]) -> None:
        offset = int(record["completed_bytes"])
        chunk_lengths = record.get("chunk_lengths", [])
        chunk_hashes = record.get("chunk_sha256s", [])
        if sum(chunk_lengths) != offset or len(chunk_lengths) != len(chunk_hashes):
            raise RuntimeError("resume record chunk lengths do not match verified offset")
        with path.open("rb") as handle:
            for expected_length, expected_hash in zip(chunk_lengths, chunk_hashes):
                chunk = handle.read(int(expected_length))
                if len(chunk) != int(expected_length) or hashlib.sha256(chunk).hexdigest() != expected_hash:
                    raise RuntimeError("partial file chunk hash differs from resume record")

    def download_object(self, href: str, destination: str | Path) -> dict[str, Any]:
        """Download a full object by bounded byte ranges with resumable integrity checks."""
        url, key = public_object_url(href)
        self._check_running()
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial_path = Path(str(destination) + ".part")
        resume_path = Path(str(destination) + ".resume.json")
        manifest_path = Path(str(destination) + ".manifest.json")
        started = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        length, etag = self._head(url)
        if destination.exists():
            if not manifest_path.exists():
                raise FileExistsError("existing object has no verified acquisition manifest; refusing reuse")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            actual_sha = self._file_sha256(destination)
            if (
                manifest.get("object_key") != key
                or manifest.get("etag") != etag
                or int(manifest.get("total_length", -1)) != length
                or manifest.get("sha256") != actual_sha
                or destination.stat().st_size != length
            ):
                raise RuntimeError("existing object does not match frozen key/ETag/length/SHA; refusing reuse")
            return {**manifest, "reused": True, "resumed_from_bytes": length}

        record_base = {"object_key": key, "url": sanitize_url_for_log(url), "etag": etag, "total_length": length}
        if partial_path.exists():
            if not resume_path.exists():
                raise RuntimeError("partial file exists without a verified resume record")
            resume = json.loads(resume_path.read_text(encoding="utf-8"))
            if any(resume.get(name) != value for name, value in record_base.items()):
                raise RuntimeError("resume record object key, ETag, or length changed")
            offset = int(resume.get("completed_bytes", -1))
            if offset < 0 or offset > length or partial_path.stat().st_size < offset:
                raise RuntimeError("partial file size does not match its resume offset")
            if partial_path.stat().st_size > offset:
                with partial_path.open("r+b") as handle:
                    handle.truncate(offset)
                    handle.flush()
                    os.fsync(handle.fileno())
            self._verify_partial(partial_path, resume)
            if resume.get("complete"):
                if offset != length or resume.get("sha256") != self._file_sha256(partial_path):
                    raise RuntimeError("completed partial file does not match recorded SHA")
                os.replace(partial_path, destination)
                os.replace(resume_path, manifest_path)
                return {**resume, "reused": True, "resumed_from_bytes": offset}
        else:
            if resume_path.exists():
                raise RuntimeError("resume record exists without its partial file")
            with partial_path.open("xb"):
                pass
            resume = {**record_base, "completed_bytes": 0, "chunk_lengths": [], "chunk_sha256s": [], "complete": False}
            _atomic_json(resume_path, resume)
            offset = 0

        initial_offset = offset
        transfer_body_bytes = 0
        try:
            while offset < length:
                self._check_running()
                end = min(offset + self.chunk_size, length) - 1
                block = self._read_range(url, offset, end, length, etag)
                transfer_body_bytes += len(block)
                with partial_path.open("ab") as handle:
                    handle.write(block)
                    handle.flush()
                    os.fsync(handle.fileno())
                resume["completed_bytes"] = offset + len(block)
                resume["chunk_lengths"].append(len(block))
                resume["chunk_sha256s"].append(hashlib.sha256(block).hexdigest())
                offset += len(block)
                _atomic_json(resume_path, resume)
            if partial_path.stat().st_size != length:
                raise RuntimeError("completed object length differs from HEAD")
            sha256 = self._file_sha256(partial_path)
            manifest = {
                **record_base,
                "sha256": sha256,
                "completed_bytes": length,
                "chunk_lengths": resume["chunk_lengths"],
                "chunk_sha256s": resume["chunk_sha256s"],
                "complete": True,
                "response_body_bytes": transfer_body_bytes,
                "completed_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            }
            _atomic_json(resume_path, manifest)
            os.replace(partial_path, destination)
            os.replace(resume_path, manifest_path)
            result = {**manifest, "reused": False, "resumed_from_bytes": initial_offset}
            _append_jsonl(self.access_log_path, {
                "method": "RANGE_GET_OBJECT", "object_key": key, "url": sanitize_url_for_log(url),
                "etag": etag, "total_length": length, "sha256": sha256,
                "response_body_bytes": transfer_body_bytes, "completed": True,
                "started_at_utc": started, "completed_at_utc": result["completed_at_utc"],
            })
            return result
        except Exception as exc:
            _append_jsonl(self.access_log_path, {
                "method": "RANGE_GET_OBJECT", "object_key": key, "url": sanitize_url_for_log(url),
                "etag": etag, "total_length": length, "verified_offset_bytes": offset,
                "response_body_bytes": int(getattr(exc, "response_body_bytes", 0)),
                "run_total_response_body_bytes": self.budget.received_bytes,
                "error": str(exc), "started_at_utc": started,
                "recorded_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            })
            raise


class PublicRangeFile:
    """Seekable read-only object view that fetches only cached 1 MiB-aligned ranges."""

    def __init__(self, downloader: PublicCOGDownloader, url: str, key: str, length: int, etag: str):
        self.downloader = downloader
        self.url = url
        self.key = key
        self.length = int(length)
        self.etag = etag
        self.position = 0
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        self.cache_limit = 8
        self.range_requests = 0
        self.start_budget_bytes = downloader.budget.received_bytes
        self.started_at_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        self.closed = False
        self.finished = False

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed range file")
        if whence == 0:
            position = offset
        elif whence == 1:
            position = self.position + offset
        elif whence == 2:
            position = self.length + offset
        else:
            raise ValueError("invalid whence")
        if position < 0 or position > self.length:
            raise ValueError("seek position is outside the remote object")
        self.position = int(position)
        return self.position

    def _load_block(self, block_start: int) -> bytes:
        if block_start in self.cache:
            self.cache.move_to_end(block_start)
            return self.cache[block_start]
        block_length = min(self.downloader.chunk_size, self.length - block_start)
        if block_length <= 0:
            return b""
        self.range_requests += 1
        block = self.downloader._read_range(
            self.url, block_start, block_start + block_length - 1, self.length, self.etag
        )
        self.cache[block_start] = block
        self.cache.move_to_end(block_start)
        while len(self.cache) > self.cache_limit:
            self.cache.popitem(last=False)
        return block

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed range file")
        if size is None or size < 0:
            raise ValueError("unbounded reads are forbidden for remote COG objects")
        if size > max(1024 * 1024, self.downloader.chunk_size * 16):
            raise ValueError("single logical remote read exceeds the 16 MiB safety bound")
        remaining = min(int(size), self.length - self.position)
        if remaining <= 0:
            return b""
        output = bytearray()
        while remaining:
            self.downloader._check_running()
            block_start = (self.position // self.downloader.chunk_size) * self.downloader.chunk_size
            block = self._load_block(block_start)
            block_offset = self.position - block_start
            count = min(remaining, len(block) - block_offset)
            if count <= 0:
                break
            output.extend(block[block_offset : block_offset + count])
            self.position += count
            remaining -= count
        return bytes(output)

    def close(self) -> None:
        self.closed = True

    def finish(self, *, completed: bool, window_sha256: str | None = None, error: str | None = None) -> None:
        if self.finished:
            return
        self.finished = True
        _append_jsonl(self.downloader.access_log_path, {
            "operation": "RANGE_READ_COG",
            "object_key": self.key,
            "url": sanitize_url_for_log(self.url),
            "etag": self.etag,
            "total_length": self.length,
            "range_requests": self.range_requests,
            "response_body_bytes": self.downloader.budget.received_bytes - self.start_budget_bytes,
            "completed": bool(completed),
            "window_sha256": window_sha256,
            "error": error,
            "started_at_utc": self.started_at_utc,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        })
