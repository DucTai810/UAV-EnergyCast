"""Bounded public-data access in memory, with no raw-data persistence."""
from __future__ import annotations

import hashlib
import gzip
import json
import urllib.error
import urllib.parse
import urllib.request


class RemoteDataUnavailable(RuntimeError):
    pass


def read_memory(url: str, *, byte_limit: int, expected_md5: str | None = None,
                expected_size: int | None = None, timeout_s: int = 30) -> bytes:
    """Read a public file into bounded RAM; never create a local raw-data file.

    Reject challenge pages, incomplete transfers and mismatched content hashes.
    This function does not attempt to solve browser challenges or bypass access
    controls. No credentials, cookies or signed URLs are persisted.
    """
    if urllib.parse.urlsplit(url).scheme != "https":
        raise ValueError("Public data access requires HTTPS")
    if byte_limit <= 0 or (expected_size is not None and expected_size > byte_limit):
        raise ValueError("File exceeds the configured in-memory byte limit")
    try:
        request = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            if response.status != 200:
                raise RemoteDataUnavailable(f"Public file returned HTTP {response.status}; expected data response 200")
            content_type = response.headers.get("Content-Type", "").lower()
            if "text/html" in content_type or response.headers.get("x-amzn-waf-action"):
                raise RemoteDataUnavailable("Endpoint returned a browser challenge instead of data")
            encoding = response.headers.get("Content-Encoding", "identity").lower()
            if encoding == "gzip":
                content = gzip.GzipFile(fileobj=response).read(byte_limit + 1)
            elif encoding in ("identity", ""):
                content = response.read(byte_limit + 1)
            else:
                raise RemoteDataUnavailable(f"Unsupported transport content encoding: {encoding}")
    except urllib.error.HTTPError as error:
        raise RemoteDataUnavailable(f"Public file returned HTTP {error.code}") from error
    if len(content) > byte_limit:
        raise ValueError("Response exceeds the in-memory byte limit")
    if expected_size is not None and len(content) != expected_size:
        raise ValueError("Response is truncated or does not match the release file size")
    if expected_md5 and hashlib.md5(content).hexdigest() != expected_md5:
        raise ValueError("Response MD5 does not match the public release metadata")
    return content


def figshare_catalog(article_id: int, version: int) -> dict:
    url = f"https://api.figshare.com/v2/articles/{int(article_id)}/versions/{int(version)}"
    payload = read_memory(url, byte_limit=2 * 1024 * 1024)
    data = json.loads(payload)
    if data.get("id") != article_id or data.get("version") != version:
        raise ValueError("Figshare did not return the pinned article/version")
    return data


def probe_public_file(url: str, timeout_s: int = 20) -> dict:
    """Probe only a small byte range; do not consume a whole archive."""
    request = urllib.request.Request(url, headers={"Range": "bytes=0-1023"})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            content = response.read(1024)
            code = response.status
            challenge = bool(response.headers.get("x-amzn-waf-action"))
            content_type = response.headers.get("Content-Type", "")
            is_data = code in (200, 206) and not challenge and "text/html" not in content_type.lower() and bool(content)
            return dict(url=url, status=code, challenge=challenge, content_type=content_type,
                        probe_bytes_read=len(content), data_accessible=is_data)
    except urllib.error.HTTPError as error:
        return dict(url=url, status=error.code, probe_bytes_read=0, data_accessible=False,
                    content_type=error.headers.get("Content-Type", ""))
    except (urllib.error.URLError, TimeoutError) as error:
        return dict(url=url, status=None, error=type(error).__name__, probe_bytes_read=0, data_accessible=False)
