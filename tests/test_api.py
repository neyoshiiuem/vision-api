from __future__ import annotations

from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from tests.conftest import FAKE_METRICS
from vision_api.model import FASHION_MNIST_CLASSES


def test_healthz(client: TestClient) -> None:
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}
    assert "x-request-id" in r.headers


def test_request_id_is_echoed(client: TestClient) -> None:
    r = client.get("/healthz", headers={"x-request-id": "abc123"})
    assert r.headers["x-request-id"] == "abc123"


def test_model_info(client: TestClient) -> None:
    body = client.get("/v1/model").json()
    assert body["name"] == "SmallCNN"
    assert body["version"] == "test"
    assert body["classes"] == list(FASHION_MNIST_CLASSES)
    assert body["input_size"] == [1, 28, 28]
    assert body["parameters"] > 0
    assert body["val_accuracy"] == FAKE_METRICS["val_accuracy"]
    assert body["test_accuracy"] == FAKE_METRICS["test_accuracy"]


@pytest.mark.parametrize(
    ("ext", "mime"), [(".png", "image/png"), (".jpg", "image/jpeg"), (".webp", "image/webp")]
)
def test_predict(client: TestClient, make_image: Callable[..., bytes], ext: str, mime: str) -> None:
    r = client.post("/v1/predict", files={"file": (f"x{ext}", make_image(ext=ext), mime)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["filename"] == f"x{ext}"
    preds = body["predictions"]
    assert len(preds) == 3
    assert all(p["label"] in FASHION_MNIST_CLASSES for p in preds)
    probs = [p["probability"] for p in preds]
    assert probs == sorted(probs, reverse=True)
    assert 0.0 < sum(probs) <= 1.0 + 1e-6
    assert body["inference_ms"] >= 0


def test_predict_top_k_all_classes_sums_to_one(
    client: TestClient, make_image: Callable[..., bytes]
) -> None:
    r = client.post(
        "/v1/predict", params={"top_k": 10}, files={"file": ("a.png", make_image(), "image/png")}
    )
    probs = [p["probability"] for p in r.json()["predictions"]]
    assert len(probs) == 10
    assert sum(probs) == pytest.approx(1.0, abs=1e-4)


def test_predict_top_k_out_of_range(client: TestClient, make_image: Callable[..., bytes]) -> None:
    r = client.post(
        "/v1/predict", params={"top_k": 0}, files={"file": ("a.png", make_image(), "image/png")}
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


def test_predict_grayscale_input(client: TestClient, make_image: Callable[..., bytes]) -> None:
    r = client.post("/v1/predict", files={"file": ("g.png", make_image(channels=1), "image/png")})
    assert r.status_code == 200


def test_predict_wrong_content_type(client: TestClient) -> None:
    r = client.post("/v1/predict", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "unsupported_media_type"


def test_predict_too_large(client: TestClient, make_image: Callable[..., bytes]) -> None:
    big = make_image(width=400, height=400)  # random noise PNG, well over 50 kB
    assert len(big) > 50_000
    r = client.post("/v1/predict", files={"file": ("big.png", big, "image/png")})
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "payload_too_large"


def test_predict_dimensions_too_large(client: TestClient) -> None:
    import cv2
    import numpy as np

    ok, buf = cv2.imencode(".png", np.zeros((10, 2000), dtype=np.uint8))  # tiny file, huge width
    assert ok
    r = client.post("/v1/predict", files={"file": ("wide.png", buf.tobytes(), "image/png")})
    assert r.status_code == 400
    assert "maximum side" in r.json()["error"]["message"]


def test_predict_corrupted_image(client: TestClient, make_image: Callable[..., bytes]) -> None:
    truncated = make_image()[:40]
    r = client.post("/v1/predict", files={"file": ("bad.png", truncated, "image/png")})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_image"


def test_predict_empty_file(client: TestClient) -> None:
    r = client.post("/v1/predict", files={"file": ("empty.png", b"", "image/png")})
    assert r.status_code == 400


def test_predict_missing_file(client: TestClient) -> None:
    r = client.post("/v1/predict")
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


def test_batch_predict(client: TestClient, make_image: Callable[..., bytes]) -> None:
    files = [("files", (f"{i}.png", make_image(seed=i), "image/png")) for i in range(3)]
    r = client.post("/v1/predict/batch", params={"top_k": 2}, files=files)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["count"] == 3
    assert [item["filename"] for item in body["results"]] == ["0.png", "1.png", "2.png"]
    assert all(len(item["predictions"]) == 2 for item in body["results"])


def test_batch_matches_single_predictions(
    client: TestClient, make_image: Callable[..., bytes]
) -> None:
    imgs = [make_image(seed=i) for i in range(2)]
    batch = client.post(
        "/v1/predict/batch",
        files=[("files", (f"{i}.png", b, "image/png")) for i, b in enumerate(imgs)],
    ).json()
    for i, b in enumerate(imgs):
        single = client.post("/v1/predict", files={"file": (f"{i}.png", b, "image/png")}).json()
        s_top, b_top = single["predictions"][0], batch["results"][i]["predictions"][0]
        assert s_top["label"] == b_top["label"]
        assert s_top["probability"] == pytest.approx(b_top["probability"], abs=1e-5)


def test_batch_too_many_files(client: TestClient, make_image: Callable[..., bytes]) -> None:
    files = [("files", (f"{i}.png", make_image(), "image/png")) for i in range(5)]
    r = client.post("/v1/predict/batch", files=files)
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "batch_too_large"


def test_batch_one_bad_file_fails_request(
    client: TestClient, make_image: Callable[..., bytes]
) -> None:
    files = [
        ("files", ("ok.png", make_image(), "image/png")),
        ("files", ("bad.gif", b"GIF89a", "image/gif")),
    ]
    r = client.post("/v1/predict/batch", files=files)
    assert r.status_code == 415
    assert "bad.gif" in r.json()["error"]["message"]
