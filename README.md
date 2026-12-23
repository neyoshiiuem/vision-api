# vision-api

An image classification API built on a small CNN I trained myself. The model is
trained on [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) with
PyTorch and served with FastAPI. Images are preprocessed with OpenCV.

The trained weights (`artifacts/model.pt`, 1.9 MB) are committed, so the API runs
right after cloning. The tests do not use them: they run against a small randomly
initialised model.

## Results

Training command: `python training/train.py --epochs 15 --seed 42` (15 epochs,
102 s on an Apple-silicon Mac using MPS). The numbers below are copied from
[`artifacts/metrics.json`](artifacts/metrics.json):

| Split | Images | Accuracy |
|---|---:|---:|
| Validation (seeded 10% hold-out of the official train set) | 6,000 | **94.17%** |
| Official test set (not used for training or model selection) | 10,000 | **93.50%** |

The best checkpoint was selected by validation accuracy, then evaluated once on
the test set.

![Confusion matrix on the Fashion-MNIST test set](artifacts/confusion_matrix.png)

Most errors are between the upper-body garments. *Shirt* is the weakest class
(76.9%): 101 shirts were predicted as T-shirt/top and 61 as Coat. The other
classes score 90.6% to 99.3% (see `per_class_test_accuracy` in the metrics file).

## Model

`SmallCNN` in [`src/vision_api/model.py`](src/vision_api/model.py) has 468,010
parameters:

```
input 1x28x28
-> [Conv3x3(32) -> BN -> ReLU] x2 -> MaxPool  -> 32x14x14
-> [Conv3x3(64) -> BN -> ReLU] x2 -> MaxPool  -> 64x7x7
-> Flatten -> Dropout(0.3) -> Linear(3136, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 10)
```

Training setup: AdamW (lr 2e-3, weight decay 1e-4), OneCycleLR schedule,
label smoothing 0.05, batch size 128, random horizontal flips and random shifts
of up to 2 px. The seed is fixed for the train/val split and for weight
initialisation. Runs on MPS are not bit-for-bit reproducible, so re-running may
give slightly different numbers.

## How a request is processed

1. Check the declared content type (`image/png`, `image/jpeg`, `image/webp`,
   `image/bmp`) and the upload size (2 MiB by default).
2. Decode the image with OpenCV. Corrupt or empty files get a 400 response, as
   do images with a side longer than 4096 px.
3. Convert to grayscale. Transparent areas are composited on white.
4. Center-crop to a square (optional), then resize to 28x28 (`INTER_AREA` when
   shrinking).
5. Invert the image when its border is mostly bright. Fashion-MNIST shows light
   items on a black background, while most product photos use a white
   background.
6. Normalise with the training-set mean and std (0.2860 / 0.3530).
7. Run one forward pass under `torch.inference_mode()` and apply softmax to get
   the top-k labels.

The model is loaded once at startup in the FastAPI lifespan handler. A batch
request runs all of its images in a single forward pass.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[train,dev]"   # on Linux, install CPU torch first (see CI workflow)
make serve                                 # http://127.0.0.1:8000/docs
```

Retrain the model (downloads Fashion-MNIST, about 30 MB, into `data/`):

```bash
make train
python scripts/export_samples.py   # writes a few real test-set PNGs to examples/
```

Checks:

```bash
make check   # ruff check, ruff format --check, mypy (strict), pytest
```

## API

Interactive OpenAPI docs are served at `/docs`. The examples use
[`examples/`](examples), which contains 10 images from the Fashion-MNIST test
split.

### `POST /v1/predict`

```bash
curl -F "file=@examples/ankle-boot_test0.png;type=image/png" \
     "http://127.0.0.1:8000/v1/predict?top_k=3"
```

```json
{
  "filename": "ankle-boot_test0.png",
  "predictions": [
    {"label": "Ankle boot", "class_id": 9, "probability": 0.965484},
    {"label": "T-shirt/top", "class_id": 0, "probability": 0.006914},
    {"label": "Trouser", "class_id": 1, "probability": 0.005475}
  ],
  "inference_ms": 6.194
}
```

`inference_ms` measures the model forward pass only. It does not include upload
or preprocessing time.

### `POST /v1/predict/batch`

```bash
curl -F "files=@examples/trouser_test2.png;type=image/png" \
     -F "files=@examples/shirt_test4.png;type=image/png" \
     "http://127.0.0.1:8000/v1/predict/batch?top_k=1"
```

```json
{
  "count": 2,
  "results": [
    {"filename": "trouser_test2.png", "predictions": [{"label": "Trouser", "class_id": 1, "probability": 0.973095}]},
    {"filename": "shirt_test4.png", "predictions": [{"label": "Shirt", "class_id": 6, "probability": 0.738634}]}
  ],
  "inference_ms": 1.456
}
```

A batch can contain up to 16 files. If any file is invalid, the whole request
fails, and the error message names that file.

### `GET /v1/model`

```bash
curl http://127.0.0.1:8000/v1/model
```

```json
{"name": "SmallCNN", "version": "1.0.0", "classes": ["T-shirt/top", "Trouser", "..."],
 "input_size": [1, 28, 28], "parameters": 468010,
 "val_accuracy": 0.9417, "test_accuracy": 0.935, "dataset": "Fashion-MNIST"}
```

### `GET /healthz`

```json
{"status": "ok", "model_loaded": true}
```

### Errors

All errors use the same response shape:

```json
{"error": {"code": "unsupported_media_type", "message": "notes.txt: content type 'text/plain' not allowed (use image/bmp, image/jpeg, image/png, image/webp)"}}
```

| Status | `code` | Cause |
|---|---|---|
| 400 | `invalid_image` | Corrupt, empty, or oversized (in pixels) image |
| 413 | `payload_too_large` / `batch_too_large` | File over the byte limit, or too many files |
| 415 | `unsupported_media_type` | Content type not in the allow-list |
| 422 | `validation_error` | Missing file, `top_k` out of range |
| 503 | `model_unavailable` | Model not loaded |

Each response carries an `x-request-id` header. If the client sends this header,
the server echoes it back. Logs are written as JSON lines, one per request, with
the method, path, status and duration.

## Configuration

Settings are read from environment variables with the `VISION_` prefix (via
pydantic-settings), or from a `.env` file:

| Variable | Default |
|---|---|
| `VISION_MODEL_PATH` | `artifacts/model.pt` |
| `VISION_METRICS_PATH` | `artifacts/metrics.json` |
| `VISION_DEVICE` | `cpu` |
| `VISION_NUM_THREADS` | unset (torch default) |
| `VISION_MAX_UPLOAD_BYTES` | `2097152` |
| `VISION_MAX_BATCH_SIZE` | `16` |
| `VISION_MAX_IMAGE_SIDE` | `4096` |
| `VISION_DEFAULT_TOP_K` | `3` |
| `VISION_CENTER_CROP` | `true` |
| `VISION_INVERT` | `auto` (`always`, `never`) |
| `VISION_LOG_LEVEL` | `INFO` |
| `VISION_LOG_JSON` | `true` |

## Docker

The image installs the CPU-only torch wheel from the PyTorch CPU index and runs
as a non-root user.

```bash
docker compose up --build
```

## Project layout

```
src/vision_api/     API package: config, preprocessing, model, inference, schemas, app
training/train.py   training script that writes artifacts/
scripts/            helper to export sample test images
artifacts/          committed weights, metrics.json, confusion_matrix.png
examples/           10 Fashion-MNIST test images for trying the API
tests/              pytest suite (uses a random tiny model, no trained weights needed)
```

## Limitations

- **This is not a general-purpose clothing classifier.** The model only knows
  Fashion-MNIST: 28x28 grayscale, centered, single items on a black background.
  Real photos with backgrounds, several items, unusual angles or colour as a
  feature will often be misclassified. The preprocessing (crop, invert, resize)
  makes such photos look a bit more like the training data, but it cannot close
  that gap. The accuracy above applies only to the Fashion-MNIST test set.
- The model always returns one of its 10 classes. It has no "unknown" output,
  and a high probability does not mean the prediction is correct for
  out-of-distribution images. The probabilities are not calibrated.
- Content type is checked from the client's declared type, and the bytes must
  also decode as an image. File signatures are not checked separately.
- There is no authentication, rate limiting or request queue. Inference runs in
  the event loop. This is fine for a 2 ms model, but a larger model should move
  it to a thread pool or a separate worker.
- I did not build or run the Docker image locally (Docker was not available on
  the development machine). CI runs lint, type checks and tests, but does not
  build the image.

## License

MIT
