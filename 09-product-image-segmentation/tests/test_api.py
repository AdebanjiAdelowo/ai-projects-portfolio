"""Integration tests for the FastAPI segmentation endpoint.

These tests mock the model to avoid requiring actual weights.
"""

from __future__ import annotations

import io
import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image


def make_jpeg_bytes(w: int = 64, h: int = 64) -> bytes:
    img = Image.fromarray(np.random.randint(0, 255, (h, w, 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def client():
    import importlib
    # Stub model modules before importing the API so this CPU smoke test
    # never imports torch/transformers or downloads weights.
    with patch.dict(sys.modules, {
        "src.models.birefnet": types.ModuleType("src.models.birefnet"),
        "src.models.u2net": types.ModuleType("src.models.u2net"),
    }):
        sys.modules["src.models.birefnet"].BiRefNetModel = MagicMock()
        sys.modules["src.models.u2net"].U2NetModel = MagicMock(side_effect=NotImplementedError("U2Net unavailable"))
        module = importlib.import_module("api.main")
    with patch.object(module, "BiRefNetModel") as MockModel:
        instance = MagicMock()
        instance.name = "BiRefNetModel"
        # predict returns a float32 64x64 mask
        instance.predict.return_value = np.ones((64, 64), dtype=np.float32) * 0.9
        instance.load.return_value = None
        MockModel.return_value = instance

        app, _pipelines = module.app, module._pipelines
        _pipelines.clear()  # reset between test runs

        with TestClient(app) as c:
            yield c


class TestAPI:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_segment_returns_image(self, client):
        jpeg = make_jpeg_bytes()
        resp = client.post(
            "/segment",
            files={"file": ("test.jpg", jpeg, "image/jpeg")},
            data={"model": "birefnet", "refine": "false"},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/png"

    def test_segment_unsupported_type(self, client):
        resp = client.post(
            "/segment",
            files={"file": ("test.txt", b"not an image", "text/plain")},
        )
        assert resp.status_code == 415

    def test_json_bad_image(self, client):
        response = client.post('/segment/json', files={'file': ('bad.png', b'bad', 'image/png')})
        assert response.status_code == 400

    def test_json_upload_limit(self, client):
        response = client.post('/segment/json', files={'file': ('large.png', b'x' * (10 * 1024 * 1024 + 1), 'image/png')})
        assert response.status_code == 413

    def test_json_output_files(self, client):
        response = client.post('/segment/json', files={'file': ('test.jpg', make_jpeg_bytes(), 'image/jpeg')}, data={'model': 'birefnet', 'refine': 'false'})
        assert response.status_code == 200
        payload = response.json()
        assert payload['width'] == 64 and payload['height'] == 64
        assert client.get(payload['rgba_url']).status_code == 200
        assert client.get(payload['mask_url']).status_code == 200

    def test_u2net_unimplemented(self, client):
        response = client.post('/segment', files={'file': ('test.jpg', make_jpeg_bytes(), 'image/jpeg')}, data={'model': 'u2net'})
        assert response.status_code == 501
