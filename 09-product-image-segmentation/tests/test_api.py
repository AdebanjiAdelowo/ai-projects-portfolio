"""Integration tests for the FastAPI segmentation endpoint.

These tests mock the model to avoid requiring actual weights.
"""

from __future__ import annotations

import io
import sys
import threading
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image


def make_jpeg_bytes(w: int = 64, h: int = 64) -> bytes:
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class _UnavailableU2Net:
    """Mirrors the real wrapper: construction succeeds, load() is not implemented."""

    name = "U2NetModel"

    def __init__(self, *args, **kwargs):
        pass

    def load(self):
        raise NotImplementedError("U2Net unavailable")


@pytest.fixture(scope="module")
def api_module(tmp_path_factory):
    """Import once with lightweight stand-ins; no torch or model weights."""
    import importlib
    modules = {
        "src.models.birefnet": types.ModuleType("src.models.birefnet"),
        "src.models.u2net": types.ModuleType("src.models.u2net"),
    }
    modules["src.models.birefnet"].BiRefNetModel = MagicMock()
    modules["src.models.u2net"].U2NetModel = _UnavailableU2Net
    output_dir = tmp_path_factory.mktemp("api_outputs")
    with patch.dict(sys.modules, modules), pytest.MonkeyPatch.context() as mp:
        mp.setenv("SEGMENTATION_OUTPUT_DIR", str(output_dir))
        # Drop any cached real import so the stubs above are what api.main sees.
        sys.modules.pop("api.main", None)
        yield importlib.import_module("api.main")


@pytest.fixture
def model_instance():
    instance = MagicMock()
    instance.name = "BiRefNetModel"
    instance.predict.side_effect = lambda image: np.full(image.shape[:2], 0.9, dtype=np.float32)
    return instance


@pytest.fixture
def client(api_module, model_instance):
    with patch.object(api_module, "BiRefNetModel") as MockModel:
        MockModel.return_value = model_instance
        api_module._pipelines.clear()
        with TestClient(api_module.app) as c:
            c.model_factory = MockModel
            yield c
        api_module._pipelines.clear()


def alpha_of(png_bytes: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png_bytes)))[:, :, 3]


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

    def test_segment_bad_image_does_not_leak_exception_text(self, client):
        response = client.post('/segment', files={'file': ('bad.png', b'bad', 'image/png')})
        assert response.status_code == 400
        assert response.json()["detail"] == "Could not decode image."

    def test_json_upload_limit(self, client):
        response = client.post('/segment/json', files={'file': ('large.png', b'x' * (10 * 1024 * 1024 + 1), 'image/png')})
        assert response.status_code == 413

    def test_pixel_limit_checked_before_decode(self, client, api_module, monkeypatch):
        monkeypatch.setattr(api_module, "MAX_IMAGE_PIXELS", 64 * 64 - 1)
        response = client.post('/segment/json', files={'file': ('test.jpg', make_jpeg_bytes(), 'image/jpeg')})
        assert response.status_code == 413

    def test_decompression_bomb_is_client_error(self, client, monkeypatch):
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)  # Pillow errors above 2x this
        response = client.post('/segment/json', files={'file': ('test.jpg', make_jpeg_bytes(), 'image/jpeg')})
        assert response.status_code == 400

    def test_json_output_files(self, client):
        response = client.post('/segment/json', files={'file': ('test.jpg', make_jpeg_bytes(), 'image/jpeg')}, data={'model': 'birefnet', 'refine': 'false'})
        assert response.status_code == 200
        payload = response.json()
        assert payload['width'] == 64 and payload['height'] == 64
        assert client.get(payload['rgba_url']).status_code == 200
        assert client.get(payload['mask_url']).status_code == 200

    def test_return_mask_header(self, client):
        response = client.post('/segment', files={'file': ('test.jpg', make_jpeg_bytes(), 'image/jpeg')},
                               data={'refine': 'false', 'return_mask': 'true'})
        assert response.status_code == 200
        assert client.get(response.headers["x-mask-url"]).status_code == 200

    def test_unknown_model(self, client):
        response = client.post('/segment', files={'file': ('test.jpg', make_jpeg_bytes(), 'image/jpeg')}, data={'model': 'nope'})
        assert response.status_code == 400

    def test_u2net_unimplemented(self, client, api_module):
        response = client.post('/segment', files={'file': ('test.jpg', make_jpeg_bytes(), 'image/jpeg')}, data={'model': 'u2net'})
        assert response.status_code == 501
        assert "u2net" not in api_module._pipelines  # failed loads are not cached

    def test_model_loaded_once_and_cached(self, client):
        for _ in range(2):
            client.post('/segment/json', files={'file': ('t.jpg', make_jpeg_bytes(), 'image/jpeg')})
        assert client.model_factory.call_count == 1
        assert client.get("/health").json()["loaded_models"] == ["birefnet"]

    def test_threshold_is_per_request(self, client, api_module):
        """Model outputs 0.9 everywhere: threshold 0.95 must give an empty mask."""
        def post(threshold):
            return client.post('/segment', files={'file': ('t.jpg', make_jpeg_bytes(), 'image/jpeg')},
                               data={'refine': 'false', 'threshold': str(threshold)})
        assert alpha_of(post(0.95).content).max() == 0
        assert alpha_of(post(0.5).content).min() == 255
        assert alpha_of(post(0.95).content).max() == 0
        pipeline = api_module._pipelines["birefnet"]
        assert pipeline.mask_threshold == 0.5  # shared pipeline is never mutated

    def test_inference_does_not_block_event_loop(self, client, model_instance):
        """/health must answer while a segmentation request is mid-inference."""
        entered, release = threading.Event(), threading.Event()

        def slow_predict(image):
            entered.set()
            release.wait(timeout=10)
            return np.full(image.shape[:2], 0.9, dtype=np.float32)

        model_instance.predict.side_effect = slow_predict
        responses = []
        worker = threading.Thread(target=lambda: responses.append(client.post(
            '/segment/json', files={'file': ('t.jpg', make_jpeg_bytes(), 'image/jpeg')})))
        worker.start()
        try:
            assert entered.wait(timeout=10), "inference never started"
            health = []
            probe = threading.Thread(target=lambda: health.append(client.get("/health")))
            probe.start()
            probe.join(timeout=5)
            assert health and health[0].status_code == 200, "/health blocked by inference"
        finally:
            release.set()
            worker.join(timeout=10)
        assert responses[0].status_code == 200
