"""The MovieLens download: which certificates it trusts, and what a failure leaves behind."""

from __future__ import annotations

import io
import ssl
import sys
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from kindling.loaders import movielens

URL = "https://example.invalid/data.zip"


def _serve(monkeypatch: pytest.MonkeyPatch, answer: Any) -> None:
    def urlopen(url: str, **kwargs: Any) -> Any:
        assert kwargs["context"].verify_mode == ssl.CERT_REQUIRED
        assert kwargs["context"].check_hostname
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(movielens.urllib.request, "urlopen", urlopen)


def test_download_is_saved(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _serve(monkeypatch, io.BytesIO(b"ratings"))
    movielens._fetch(URL, tmp_path / "data.zip")
    assert [p.name for p in tmp_path.iterdir()] == ["data.zip"]
    assert (tmp_path / "data.zip").read_bytes() == b"ratings"


def test_download_that_stops_halfway_is_not_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Stops(io.BytesIO):
        def read(self, *args: Any) -> bytes:
            raise TimeoutError

    _serve(monkeypatch, Stops())
    with pytest.raises(TimeoutError):
        movielens._fetch(URL, tmp_path / "data.zip")
    assert not (tmp_path / "data.zip").exists()


def test_untrusted_certificate_says_what_to_do(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _serve(monkeypatch, urllib.error.URLError(ssl.SSLCertVerificationError("unknown issuer")))
    with pytest.raises(RuntimeError, match="certifi"):
        movielens._fetch(URL, tmp_path / "data.zip")


def test_works_without_certifi(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "certifi", None)  # makes the import fail
    assert movielens._ssl_context().verify_mode == ssl.CERT_REQUIRED
