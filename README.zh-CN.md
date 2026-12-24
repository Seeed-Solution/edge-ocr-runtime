# edge-ocr-runtime

[English](README.md)

在边缘 AI 盒子上识别 RTSP 摄像头画面里的文字，结果通过 MQTT 发布。文字检测和识别（PP-OCR）都在盒子自带的加速器上运行。

这是 [reCamera 文字识别](https://github.com/suharvest/sensecraft-solutions/tree/main/solutions/recamera_ocr_reader) 方案所用镜像的源码。

| 设备 | 镜像 | 模型 |
|---|---|---|
| Rockchip RK3576 / RK3588 | `sensecraft-missionpack.seeed.cn/solution/edge-ocr-rknn:0.3.0` | PP-OCRv4-mobile，FP16 RKNN |
| NVIDIA Jetson Orin（JetPack 6） | `sensecraft-missionpack.seeed.cn/solution/edge-ocr-trt:0.3.0` | PP-OCRv5-server，FP16 TensorRT |

tag `0.3.0` 的应用文件与这两个镜像一致。两个镜像都只有 ARM64 版本。

## 运行

在板子上安装 Docker Compose 后执行：

```bash
./run.sh            # 自动识别设备
./run.sh rk3588     # 或指定设备：rk3576、rk3588、j30、j40
```

第一次运行会从样例生成 `boards/<目录>/config/config.json` 然后停下。把 `source.uri` 改成你的摄像头地址，再运行一次：脚本会下载模型、校验 SHA-256、准备厂商运行库并启动容器。Jetson 上还会生成 TensorRT engine，可能需要几分钟。之后打开 `http://<板子IP>:8080`。

`project.yaml` 列出每种设备、所用镜像、验证情况，以及每个模型文件的下载地址、SHA-256 和许可证。设备的完整名称是 `recomputer_rk3588` 这种形式，`rk3588` 是简写；`j30` 和 `j40` 分别是 Orin Nano 和 Orin NX 模组，共用 `boards/jetson_orin/`。reCamera Pro 和 reCamera 2002 运行各自的安装包，文件里写明了源码仓库、目录和提交号。

## 工作过程

1. RTSP 流由 [retail-vision](https://github.com/Seeed-Solution/retail-vision) 解码，取原分辨率的最新一帧。
2. 检测模型找出文字区域；每个区域从原图裁剪、拉正后送进识别模型。
3. 结果按 `contracts/ocr_result.schema.json` 的规则检查，每帧发布一条 MQTT 消息。

`core/` 是与芯片无关的部分，`backends/` 里每种加速器一个文件。

## 配置

容器用 `--config` 读取一个 JSON 文件：

```json
{
  "device_name": "rk-ocr",
  "source": { "stream_id": "cam1", "uri": "rtsp://<用户名>:<密码>@<摄像头IP>:554/<路径>", "fps": 2 },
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

- `accelerator`：`rknn` 或 `tensorrt`。
- `enhance`：`none`、`gray`、`clahe` 或 `adaptive`。褪色标签或低对比度液晶屏可以试 `clahe`。
- `source.decoder`：`auto`（默认）、`gstreamer_mpp` 或 `cv2_ffmpeg`。`auto` 用 Rockchip 视频硬件解码 RTSP 的 H.264/H.265，不可用时改用 CPU。Jetson 上用 CPU 解码。
- `source.transport`：`tcp`（默认）或 `udp`。
- `mqtt.username` 和 `mqtt.password` 可选。

8080 端口的 HTTP 接口：`/healthz`、`/events`、`/snapshot.jpg`、`/preview.mjpg`。这些接口没有鉴权，请只在可信网络内开放。

`/healthz` 的 `video` 字段给出视频输入状态：当前解码器、没有用硬件解码时的原因 `fallback_reason`、`connected`、`resolution` 和 `reconnects`。摄像头断线期间不发布结果。

## 主机需要提供什么

厂商运行库从板子上挂载，不在镜像里。

- **RK3576 / RK3588**：`/usr/lib/librknnrt.so`（2.3.x），以及 Python 3.11 版的 `rknnlite` 包，挂载到 `/rknnsite`。硬件视频解码使用 `/dev/mpp_service` 和 `/dev/dma_heap`，板子上有这两个节点时由 `run.sh` 传入；解码库已在镜像内。
- **Jetson Orin**：JetPack 6 自带的 CUDA、TensorRT 10.3 及其 Python 绑定。

## 模型

| 文件 | 用于 |
|---|---|
| `ppocrv4_det_640.<soc>.fp16.rknn` | RK3576、RK3588 |
| `ppocrv4_rec_ch_320.<soc>.fp16.rknn` | RK3576、RK3588（中文和中英混排） |
| `ppocrv4_rec_en_320.<soc>.fp16.rknn` | RK3576、RK3588（英文） |
| `ppocrv5_server_det_960.onnx`、`ppocrv5_server_rec_640.onnx` | Jetson Orin；在设备上用 `trtexec --fp16` 生成 TensorRT engine |

下载地址：`https://sensecraft-statics.seeed.cc/solution-app/recamera_ocr_reader/models/v2/<文件名>`，`<soc>` 填 `rk3576` 或 `rk3588`。权重由 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 官方模型（Apache-2.0）转换而来。

## 构建

```bash
docker build --platform linux/arm64 -f docker/Dockerfile.rknn -t edge-ocr-rknn:0.3.0 \
  --build-arg SOURCE_REPO=https://github.com/Seeed-Solution/edge-ocr-runtime \
  --build-arg SOURCE_COMMIT="$(git rev-parse HEAD)" .
docker build --platform linux/arm64 -f docker/Dockerfile.trt -t edge-ocr-trt:0.3.0 \
  --build-arg SOURCE_REPO=https://github.com/Seeed-Solution/edge-ocr-runtime \
  --build-arg SOURCE_COMMIT="$(git rev-parse HEAD)" .
```

仓库地址和提交号会写进镜像 label。已发布的镜像早于这项改动，没有这两个 label。

## 测试

任意 CPU 都能跑，不需要模型和加速器：

```bash
uv run --no-project --python 3.11 --with pytest --with numpy==1.26.4 \
  --with opencv-python-headless==4.10.0.84 --with paho-mqtt==2.1.0 \
  --with "retail-vision @ https://github.com/Seeed-Solution/retail-vision/archive/7b672874e9df779b71cddb0f73ff6f9339ee2bd4.tar.gz" \
  python -m pytest tests
```

## 许可证

Apache-2.0，见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。
