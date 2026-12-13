"""Загрузка образцов: точный размер выборки, происхождение и ошибки источника."""

import hashlib
from io import BytesIO
import json

from PIL import Image, UnidentifiedImageError
import pytest

from scripts import fetch_samples


def test_exact_sample_count_and_manifest(tmp_path, monkeypatch):
    image = BytesIO()
    Image.new("RGB", (4, 4), "green").save(image, format="JPEG")
    data = image.getvalue()
    requested = []

    def download(url):
        requested.append(url)
        return data

    monkeypatch.setattr(fetch_samples, "get", download)
    manifest = fetch_samples.fetch_samples(tmp_path, 3)
    assert len(requested) == 3
    assert [item["file"] for item in manifest] == [
        "01_african_elephants.jpg",
        "02_human.jpg",
        "03_blank.jpg",
    ]
    assert all(fetch_samples.SOURCE_COMMIT in url for url in requested)
    assert all(item["sha256"] == hashlib.sha256(data).hexdigest() for item in manifest)
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest


def test_invalid_download_does_not_create_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_samples, "get", lambda url: b"<html>Unavailable</html>")
    with pytest.raises(UnidentifiedImageError):
        fetch_samples.fetch_samples(tmp_path, 1)
    assert not (tmp_path / "manifest.json").exists()


def test_existing_samples_are_not_mixed(tmp_path):
    (tmp_path / "existing.jpg").write_bytes(b"existing image")
    with pytest.raises(ValueError, match="пустой каталог"):
        fetch_samples.fetch_samples(tmp_path, 3)
    assert (tmp_path / "existing.jpg").read_bytes() == b"existing image"
