# edge-ocr-runtime

[中文](README.zh-CN.md)

Reads text from an RTSP camera on an edge AI box and publishes the result over MQTT. Text detection and recognition (PP-OCR) run on the box's own accelerator.

This is the source of the images used by the [reCamera OCR Reader](https://github.com/suharvest/sensecraft-solutions/tree/main/solutions/recamera_ocr_reader) solution.

| Device | Image | Models |
|---|---|---|
| Rockchip RK3576 / RK3588 | `sensecraft-missionpack.seeed.cn/solution/edge-ocr-rknn:0.2.0` | PP-OCRv4-mobile, FP16 RKNN |
| NVIDIA Jetson Orin (JetPack 6) | `sensecraft-missionpack.seeed.cn/solution/edge-ocr-trt:0.2.0` | PP-OCRv5-server, FP16 TensorRT |

Tag `0.2.0` contains the same application files as both images. Both images are ARM64 only.

## Run

On the board, with Docker Compose installed:

```bash
./run.sh            # detect the board
./run.sh rk3588     # or name it: rk3576, rk3588, j30, j40
```

The first run creates `boards/<board>/config/config.json` from the example and stops. Set `source.uri` to your camera and run it again: it downloads the models, checks their SHA-256, prepares the vendor runtime and starts the containers. On Jetson it also builds the TensorRT engines, which can take several minutes. Then open `http://<board-ip>:8080`.

`project.yaml` lists every device, its image and what has been verified on it, and the URL, SHA-256 and license of every model file. Full device names look like `recomputer_rk3588`; `rk3588` is short for it. `j30` and `j40` are the Orin Nano and Orin NX modules and share `boards/jetson_orin/`. reCamera Pro and reCamera 2002 run their own packages; the file gives the repository, directory and commit of their source.

## How it works

1. The RTSP stream is decoded by [retail-vision](https://github.com/Seeed-Solution/retail-vision), which hands over the newest frame at its original resolution.
2. The detection model finds text regions; each region is cropped from the original frame, straightened, and passed to the recognition model.
3. The result is checked against `contracts/ocr_result.schema.json` rules and published as one MQTT message per frame.

`core/` holds everything that does not depend on the chip. `backends/` holds one file per accelerator.

## Configuration

The container reads one JSON file, passed with `--config`:

```json
{
  "device_name": "rk-ocr",
  "source": { "stream_id": "cam1", "uri": "rtsp://<user>:<password>@<camera-ip>:554/<path>", "fps": 2 },
  "model": {
    "accelerator": "rknn",
    "language": "chinese",
    "enhance": "none",
    "det_path": "/models/ppocrv4_det_640.rk3588.fp16.rknn",
    "rec_path": "/models/ppocrv4_rec_ch_320.rk3588.fp16.rknn",
    "dict_path": "/app/dicts/ppocr_keys_v1.txt",
    "det_input_size": [640, 640],
    "rec_input_size": [320, 48]
  },
  "mqtt": { "host": "mosquitto", "port": 1883, "topic": "rk-ocr/ocr/cam1/results" },
  "http": { "port": 8080 }
}
```

- `accelerator`: `rknn` or `tensorrt`.
- `enhance`: `none`, `gray`, `clahe` or `adaptive`. Try `clahe` on faded labels or low-contrast LCD panels.
- `source.decoder`: `auto` (default), `gstreamer_mpp` or `cv2_ffmpeg`. `auto` decodes RTSP H.264/H.265 on the Rockchip video hardware and uses the CPU when that is not possible. On Jetson, decoding runs on the CPU.
- `source.transport`: `tcp` (default) or `udp`.
- `mqtt.username` and `mqtt.password` are optional.

HTTP endpoints on port 8080: `/healthz`, `/events`, `/snapshot.jpg`, `/preview.mjpg`. They have no authentication, so keep the port on a trusted network.

`/healthz` reports the video input under `video`: the decoder in use, `fallback_reason` when it is not the hardware decoder, `connected`, `resolution` and `reconnects`. While the camera is unreachable, no results are published.

## What the host provides

Vendor runtimes are mounted from the board and are not part of the images.

- **RK3576 / RK3588**: `/usr/lib/librknnrt.so` (2.3.x) and the `rknnlite` Python package for Python 3.11, mounted at `/rknnsite`. Hardware video decode uses `/dev/mpp_service` and `/dev/dma_heap`; `run.sh` passes them when the board has them, and the decoder library is part of the image.
- **Jetson Orin**: CUDA, TensorRT 10.3 and its Python bindings from JetPack 6.

## Models

| File | Used on |
|---|---|
| `ppocrv4_det_640.<soc>.fp16.rknn` | RK3576, RK3588 |
| `ppocrv4_rec_ch_320.<soc>.fp16.rknn` | RK3576, RK3588 (Chinese and mixed text) |
| `ppocrv4_rec_en_320.<soc>.fp16.rknn` | RK3576, RK3588 (English) |
| `ppocrv5_server_det_960.onnx`, `ppocrv5_server_rec_640.onnx` | Jetson Orin; build TensorRT engines on the device with `trtexec --fp16` |

Download from `https://sensecraft-statics.seeed.cc/solution-app/recamera_ocr_reader/models/v2/<file>`. `<soc>` is `rk3576` or `rk3588`. The weights are converted from the official [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) models (Apache-2.0).

## Build

```bash
docker build --platform linux/arm64 -f docker/Dockerfile.rknn -t edge-ocr-rknn:0.2.0 \
  --build-arg SOURCE_REPO=https://github.com/Seeed-Solution/edge-ocr-runtime \
  --build-arg SOURCE_COMMIT="$(git rev-parse HEAD)" .
docker build --platform linux/arm64 -f docker/Dockerfile.trt -t edge-ocr-trt:0.2.0 \
  --build-arg SOURCE_REPO=https://github.com/Seeed-Solution/edge-ocr-runtime \
  --build-arg SOURCE_COMMIT="$(git rev-parse HEAD)" .
```

The repository and commit are written to the image labels. The published images predate this and do not have them.

## Test

Runs on any CPU, without a model or an accelerator:

```bash
uv run --no-project --python 3.11 --with pytest --with numpy==1.26.4 \
  --with opencv-python-headless==4.10.0.84 --with paho-mqtt==2.1.0 \
  --with "retail-vision @ https://github.com/Seeed-Solution/retail-vision/archive/7b672874e9df779b71cddb0f73ff6f9339ee2bd4.tar.gz" \
  python -m pytest tests
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
