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

    def test_threshold_applies_with_refinement(self, client):
        """refine=true (the default) used to binarize at 0.5 whatever was requested."""
        response = client.post('/segment', files={'file': ('t.jpg', make_jpeg_bytes(), 'image/jpeg')},
                               data={'refine': 'true', 'threshold': '0.95'})
        assert response.status_code == 200
        assert alpha_of(response.content).max() == 0

    def test_declared_type_does_not_select_decoder(self, client):
        """A GIF sent as image/png is refused, not decoded by whatever Pillow supports."""
        buf = io.BytesIO()
        Image.new("RGB", (16, 16)).save(buf, format="GIF")
        response = client.post('/segment/json', files={'file': ('x.png', buf.getvalue(), 'image/png')})
        assert response.status_code == 400

    def test_exif_orientation_is_applied(self, client):
        """A 64x32 JPEG tagged 'rotate 90' is segmented as the 32x64 image viewers show."""
        exif = Image.Exif()
        exif[0x0112] = 6  # Orientation: rotate 90 CW to display
        buf = io.BytesIO()
        Image.new("RGB", (64, 32), (200, 10, 10)).save(buf, format="JPEG", exif=exif)
        response = client.post('/segment/json', files={'file': ('r.jpg', buf.getvalue(), 'image/jpeg')})
        assert response.status_code == 200
        assert (response.json()['width'], response.json()['height']) == (32, 64)

    def test_excess_requests_get_503(self, client, api_module, model_instance, monkeypatch):
        monkeypatch.setattr(api_module, "MAX_PENDING", 1)
        entered, release = threading.Event(), threading.Event()

        def slow_predict(image):
            entered.set()
            release.wait(timeout=10)
            return np.full(image.shape[:2], 0.9, dtype=np.float32)

        model_instance.predict.side_effect = slow_predict
        first = []
        worker = threading.Thread(target=lambda: first.append(client.post(
            '/segment/json', files={'file': ('t.jpg', make_jpeg_bytes(), 'image/jpeg')})))
        worker.start()
        try:
            assert entered.wait(timeout=10)
            busy = client.post('/segment/json', files={'file': ('t.jpg', make_jpeg_bytes(), 'image/jpeg')})
            assert busy.status_code == 503
            assert busy.headers["retry-after"] == "5"
        finally:
            release.set()
            worker.join(timeout=10)
        assert first[0].status_code == 200
        assert api_module._pending == 0

    def test_slow_model_load_does_not_block_loaded_model(self, client, api_module, monkeypatch):
        """While u2net is mid-load, the already-loaded birefnet keeps serving."""
        assert client.post('/segment/json', files={'file': ('t.jpg', make_jpeg_bytes(), 'image/jpeg')}).status_code == 200
        loading, release = threading.Event(), threading.Event()

        class SlowLoad(_UnavailableU2Net):
            def load(self):
                loading.set()
                release.wait(timeout=10)
                raise NotImplementedError("U2Net unavailable")

        monkeypatch.setitem(api_module.MODEL_FACTORIES, "u2net", SlowLoad)
        slow = []
        worker = threading.Thread(target=lambda: slow.append(client.post(
            '/segment/json', files={'file': ('t.jpg', make_jpeg_bytes(), 'image/jpeg')},
            data={'model': 'u2net'})))
        worker.start()
        try:
            assert loading.wait(timeout=10)
            fast = []
            probe = threading.Thread(target=lambda: fast.append(client.post(
                '/segment/json', files={'file': ('t.jpg', make_jpeg_bytes(), 'image/jpeg')})))
            probe.start()
            probe.join(timeout=5)
            assert fast and fast[0].status_code == 200, "loaded model blocked by another model's load"
        finally:
            release.set()
            worker.join(timeout=10)
        assert slow[0].status_code == 501


class TestOutputLifecycle:
    def test_prune_removes_only_expired_api_outputs(self, api_module, monkeypatch):
        import os
        monkeypatch.setattr(api_module, "OUTPUT_TTL_SECONDS", 60)
        masks = api_module.OUTPUTS / "masks"
        old, fresh, foreign = (masks / f"upload_{'aa' * 16}_birefnetmodel_mask.png",
                               masks / f"upload_{'bb' * 16}_birefnetmodel_mask.png",
                               masks / "product_birefnetmodel_mask.png")
        for path in (old, fresh, foreign):
            path.write_bytes(b"png")
        now = 1_000_000.0
        os.utime(old, (now - 61, now - 61))
        os.utime(fresh, (now - 59, now - 59))
        os.utime(foreign, (now - 10_000, now - 10_000))
        assert api_module.prune_outputs(now=now) == 1
        assert not old.exists() and fresh.exists() and foreign.exists()
        for path in (fresh, foreign):
            path.unlink()

    def test_ttl_zero_keeps_outputs(self, api_module, monkeypatch):
        monkeypatch.setattr(api_module, "OUTPUT_TTL_SECONDS", 0)
        path = api_module.OUTPUTS / "masks" / f"upload_{'cc' * 16}_birefnetmodel_mask.png"
        path.write_bytes(b"png")
        import os
        os.utime(path, (0, 0))
        assert api_module.prune_outputs() == 0 and path.exists()
        path.unlink()


class TestOutputExpiry:
    """Expiry is enforced on retrieval and by lifecycle cleanup; the clock is mocked."""

    NAME = "upload_" + "ab" * 16 + "_birefnetmodel.png"

    @staticmethod
    def put(api_module, name, mtime, kind="composites"):
        import os
        path = api_module.OUTPUTS / kind / name
        path.write_bytes(b"\x89PNG fake")
        os.utime(path, (mtime, mtime))
        return path

    @pytest.fixture
    def clock(self, api_module, monkeypatch):
        now = {"t": 1_000_000.0}
        monkeypatch.setattr(api_module, "_clock", lambda: now["t"])
        monkeypatch.setattr(api_module, "OUTPUT_TTL_SECONDS", 3600)
        return now

    def test_served_until_ttl_then_404_and_deleted(self, client, api_module, clock):
        path = self.put(api_module, self.NAME, clock["t"])
        url = f"/outputs/composites/{self.NAME}"
        clock["t"] += 3600  # exactly the TTL: still valid
        response = client.get(url)
        assert response.status_code == 200 and response.content == b"\x89PNG fake"
        assert response.headers["cache-control"] == "no-store"
        clock["t"] += 0.001  # an idle server: no request has pruned anything
        assert path.exists()
        assert client.get(url).status_code == 404
        assert not path.exists()

    def test_ttl_zero_serves_forever(self, client, api_module, clock, monkeypatch):
        monkeypatch.setattr(api_module, "OUTPUT_TTL_SECONDS", 0)
        path = self.put(api_module, self.NAME, 0.0)
        assert client.get(f"/outputs/composites/{self.NAME}").status_code == 200
        path.unlink()

    @pytest.mark.parametrize("kind, name", [
        ("eval", "results.json"),
        ("masks", "product_birefnetmodel_mask.png"),  # CLI-style name
        ("composites", "upload_xyz_birefnetmodel.png"),
        ("composites", "..%2Fmasks%2Fx.png"),
    ])
    def test_only_api_named_files_are_served(self, client, api_module, kind, name):
        (api_module.OUTPUTS / "masks" / "product_birefnetmodel_mask.png").write_bytes(b"x")
        assert client.get(f"/outputs/{kind}/{name}").status_code == 404
        (api_module.OUTPUTS / "masks" / "product_birefnetmodel_mask.png").unlink()

    def test_fresh_result_url_expires(self, client, api_module, clock):
        response = client.post('/segment/json', files={'file': ('t.jpg', make_jpeg_bytes(), 'image/jpeg')},
                               data={'refine': 'false'})
        url = response.json()["mask_url"]
        import os
        os.utime(api_module.OUTPUTS / url.removeprefix("/outputs/"), (clock["t"], clock["t"]))
        assert client.get(url).status_code == 200
        clock["t"] += 3601
        assert client.get(url).status_code == 404

    def test_startup_prunes_leftovers(self, api_module, model_instance, clock):
        old = self.put(api_module, self.NAME, clock["t"] - 3601)
        fresh = self.put(api_module, "upload_" + "cd" * 16 + "_birefnetmodel.png", clock["t"] - 10)
        with TestClient(api_module.app):
            assert not old.exists() and fresh.exists()
        fresh.unlink()

    def test_background_task_prunes_idle_server(self, api_module, clock, monkeypatch):
        import time
        monkeypatch.setattr(api_module, "PRUNE_INTERVAL_SECONDS", 0.01)
        with TestClient(api_module.app):
            path = self.put(api_module, self.NAME, clock["t"] - 3601, kind="masks")
            deadline = time.monotonic() + 5
            while path.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not path.exists(), "expired file survived on an idle server"

    def test_background_task_can_be_disabled(self, api_module, clock, monkeypatch):
        import time
        monkeypatch.setattr(api_module, "PRUNE_INTERVAL_SECONDS", 0)
        with TestClient(api_module.app) as c:
            path = self.put(api_module, self.NAME, clock["t"] - 3601)
            time.sleep(0.1)
            assert path.exists()  # not deleted by a timer...
            assert c.get(f"/outputs/composites/{self.NAME}").status_code == 404  # ...yet never served
        assert not path.exists()


class TestPruneSelectivity:
    """Every cleanup path deletes only expired regular files with API names."""

    HEX = "0123456789abcdef" * 2

    @pytest.fixture
    def clock(self, api_module, monkeypatch):
        now = {"t": 2_000_000.0}
        monkeypatch.setattr(api_module, "_clock", lambda: now["t"])
        monkeypatch.setattr(api_module, "OUTPUT_TTL_SECONDS", 3600)
        return now

    def populate(self, api_module, tmp_path, now):
        """All entries are far past the TTL except `fresh`; returns (doomed, survivors)."""
        import os
        old = now - 10 * 3600
        comp, masks = api_module.OUTPUTS / "composites", api_module.OUTPUTS / "masks"

        def file(path, mtime=old):
            path.write_bytes(b"\x89PNG")
            os.utime(path, (mtime, mtime))
            return path

        doomed = [file(comp / f"upload_{self.HEX}_birefnetmodel.png"),
                  file(masks / f"upload_{self.HEX}_birefnetmodel_mask.png")]
        survivors = [
            file(comp / f"upload_{'fe' * 16}_birefnetmodel.png", now - 10),  # fresh
            file(comp / "upload_abc_birefnetmodel.png"),                    # short hex
            # Distinct digits: macOS filesystems are case-insensitive by default.
            file(comp / f"upload_{'AB' * 16}_birefnetmodel.png"),           # uppercase hex
            file(comp / f"upload_{self.HEX}_BiRefNet.png"),                 # bad model tag
            file(comp / f"upload_{self.HEX}_birefnetmodel.png.bak"),        # suffix
            file(masks / f"upload_{self.HEX}_birefnetmodel_mask.jpg"),      # extension
            file(masks / "product_birefnetmodel_mask.png"),                 # CLI output
            file(comp / "product_birefnetmodel.png"),                       # CLI output
        ]
        # Symlinks with valid API names, to an expired file outside and a dangling target.
        target = file(tmp_path / "outside.png")
        link = comp / f"upload_{'aa' * 16}_birefnetmodel.png"
        link.symlink_to(target)
        dangling = masks / f"upload_{'bb' * 16}_birefnetmodel_mask.png"
        dangling.symlink_to(tmp_path / "missing.png")
        for path in (link, dangling):
            os.utime(path, (old, old), follow_symlinks=False)
        # A directory with a valid API name.
        directory = comp / f"upload_{'cc' * 16}_birefnetmodel.png"
        directory.mkdir()
        os.utime(directory, (old, old))
        return doomed, survivors + [target, link, dangling, directory]

    @staticmethod
    def cleanup(entries):
        import shutil
        for path in entries:
            if path.is_symlink() or path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)

    @pytest.mark.parametrize("trigger", ["startup", "periodic", "request"])
    def test_only_expired_api_outputs_are_deleted(self, api_module, model_instance, clock,
                                                  monkeypatch, tmp_path, trigger):
        import time
        monkeypatch.setattr(api_module, "PRUNE_INTERVAL_SECONDS",
                            0.01 if trigger == "periodic" else 0)
        survivors = []
        try:
            if trigger == "startup":
                doomed, survivors = self.populate(api_module, tmp_path, clock["t"])
                with TestClient(api_module.app):
                    pass
            else:
                with patch.object(api_module, "BiRefNetModel", return_value=model_instance), \
                        TestClient(api_module.app) as c:
                    api_module._pipelines.clear()
                    doomed, survivors = self.populate(api_module, tmp_path, clock["t"])
                    if trigger == "periodic":
                        deadline = time.monotonic() + 5
                        while any(p.exists() for p in doomed) and time.monotonic() < deadline:
                            time.sleep(0.01)
                        time.sleep(0.05)  # a few more passes over the survivors
                    else:
                        response = c.post('/segment/json', data={'refine': 'false'},
                                          files={'file': ('t.jpg', make_jpeg_bytes(), 'image/jpeg')})
                        assert response.status_code == 200
                        for url in (response.json()["rgba_url"], response.json()["mask_url"]):
                            survivors.append(api_module.OUTPUTS / url.removeprefix("/outputs/"))
                    api_module._pipelines.clear()
            assert [p for p in doomed if p.exists()] == []
            assert [p for p in survivors if not (p.exists() or p.is_symlink())] == []
            assert (tmp_path / "outside.png").read_bytes() == b"\x89PNG"  # symlink target untouched
        finally:
            self.cleanup(survivors)

    def test_prune_counts_only_api_outputs(self, api_module, clock, tmp_path):
        doomed, survivors = self.populate(api_module, tmp_path, clock["t"])
        try:
            assert api_module.prune_outputs() == len(doomed)
            assert api_module.prune_outputs() == 0
        finally:
            self.cleanup(survivors)

    def test_symlinks_and_directories_are_not_served(self, client, api_module, clock, tmp_path):
        import os
        target = tmp_path / "secret.png"
        target.write_bytes(b"not an API output")
        link = api_module.OUTPUTS / "composites" / f"upload_{'dd' * 16}_birefnetmodel.png"
        link.symlink_to(target)
        os.utime(target, (clock["t"], clock["t"]))  # fresh, so only the type can refuse it
        directory = api_module.OUTPUTS / "masks" / f"upload_{'ee' * 16}_birefnetmodel_mask.png"
        directory.mkdir()
        try:
            assert client.get(f"/outputs/composites/{link.name}").status_code == 404
            assert client.get(f"/outputs/masks/{directory.name}").status_code == 404
            assert link.is_symlink() and target.exists() and directory.is_dir()
        finally:
            link.unlink()
            directory.rmdir()
