"""NVIDIA Jetson TensorRT backend plugin for PP-OCRv3 (Orin Nano / Orin NX).

Direct TensorRT Python binding + ctypes `libcudart.so` (zero torch/pycuda/ultralytics),
using non-blocking CUDA streams and page-locked host memory per extend-vision-solution §2.5.
"""
from __future__ import annotations

import atexit
import ctypes
import os
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

from backends.base import LetterboxMeta, OcrBackend, OcrBackendError
from core.ppocr_postprocess import DET_INPUT_H, DET_INPUT_W, REC_INPUT_H, REC_INPUT_W, letterbox_rgb, prepare_rec_rgb

_DET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(3, 1, 1)
_DET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(3, 1, 1)

_CUDA_MEMCPY_H2D = 1
_CUDA_MEMCPY_D2H = 2
_CUDA_STREAM_NON_BLOCKING = 1


class _CudaRt:
    def __init__(self) -> None:
        lib = None
        for cand in ("libcudart.so", "libcudart.so.12", "/usr/local/cuda/lib64/libcudart.so"):
            try:
                lib = ctypes.CDLL(cand)
                break
            except OSError:
                continue
        if lib is None:
            raise OcrBackendError("Unable to load libcudart.so on Jetson host")
        self.lib = lib
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.lib.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
        self.lib.cudaFreeHost.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        self.lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]

    @staticmethod
    def _check(rc: int, fn: str) -> None:
        if rc != 0:
            raise OcrBackendError(f"{fn} failed with CUDA error {rc}")

    def malloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        self._check(self.lib.cudaMalloc(ctypes.byref(ptr), nbytes), "cudaMalloc")
        return ptr

    def host_alloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        self._check(self.lib.cudaHostAlloc(ctypes.byref(ptr), nbytes, 0), "cudaHostAlloc")
        return ptr

    def create_stream(self) -> ctypes.c_void_p:
        stream = ctypes.c_void_p()
        self._check(
            self.lib.cudaStreamCreateWithFlags(ctypes.byref(stream), _CUDA_STREAM_NON_BLOCKING),
            "cudaStreamCreateWithFlags",
        )
        return stream


class _TrtEngineRunner:
    def __init__(self, path: str, cudart: _CudaRt, logger) -> None:
        import tensorrt as trt

        if not os.path.isfile(path):
            raise FileNotFoundError(f"TensorRT engine not found: {path}")
        self._cudart = cudart
        runtime = trt.Runtime(logger)
        with open(path, "rb") as fh:
            self.engine = runtime.deserialize_cuda_engine(fh.read())
        if self.engine is None:
            raise OcrBackendError(f"Failed to deserialize TensorRT engine: {path}")
        self.context = self.engine.create_execution_context()
        self.stream = cudart.create_stream()
        self.tensors: Dict[str, dict] = {}
        self.input_name: Optional[str] = None
        self.output_names: List[str] = []

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            h_ptr = cudart.host_alloc(nbytes)
            d_ptr = cudart.malloc(nbytes)
            raw = (ctypes.c_uint8 * nbytes).from_address(int(h_ptr.value))
            h_arr = np.frombuffer(raw, dtype=np.uint8).view(dtype).reshape(shape)
            self.context.set_tensor_address(name, int(d_ptr.value))
            self.tensors[name] = {"shape": shape, "dtype": dtype, "nbytes": nbytes, "h_ptr": h_ptr, "d_ptr": d_ptr, "host": h_arr}
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_names.append(name)

    def infer(self, inp: np.ndarray) -> np.ndarray:
        assert self.input_name is not None
        tin = self.tensors[self.input_name]
        arr = np.ascontiguousarray(inp.astype(tin["dtype"], copy=False))
        np.copyto(tin["host"], arr, casting="no")
        self._cudart._check(
            self._cudart.lib.cudaMemcpyAsync(tin["d_ptr"], tin["h_ptr"], tin["nbytes"], _CUDA_MEMCPY_H2D, self.stream),
            "cudaMemcpyAsync(H2D)",
        )
        if not self.context.execute_async_v3(int(self.stream.value)):
            raise OcrBackendError("TensorRT execute_async_v3 returned false")
        tout = self.tensors[self.output_names[0]]
        self._cudart._check(
            self._cudart.lib.cudaMemcpyAsync(tout["h_ptr"], tout["d_ptr"], tout["nbytes"], _CUDA_MEMCPY_D2H, self.stream),
            "cudaMemcpyAsync(D2H)",
        )
        self._cudart._check(self._cudart.lib.cudaStreamSynchronize(self.stream), "cudaStreamSynchronize")
        return tout["host"].copy()

    def close(self) -> None:
        for t in self.tensors.values():
            try:
                self._cudart.lib.cudaFree(t["d_ptr"])
            except Exception:
                pass
            try:
                self._cudart.lib.cudaFreeHost(t["h_ptr"])
            except Exception:
                pass
        self.tensors.clear()
        if self.stream is not None:
            try:
                self._cudart.lib.cudaStreamDestroy(self.stream)
            except Exception:
                pass
            self.stream = None
        self.context = None
        self.engine = None


class TensorRtOcrBackend(OcrBackend):
    def __init__(
        self,
        *,
        det_input_size: Tuple[int, int] = (DET_INPUT_W, DET_INPUT_H),
        rec_input_size: Tuple[int, int] = (REC_INPUT_W, REC_INPUT_H),
    ) -> None:
        self._cudart: Optional[_CudaRt] = None
        self._det: Optional[_TrtEngineRunner] = None
        self._rec: Optional[_TrtEngineRunner] = None
        self._det_w, self._det_h = int(det_input_size[0]), int(det_input_size[1])
        self._rec_w, self._rec_h = int(rec_input_size[0]), int(rec_input_size[1])
        self._lock = threading.Lock()
        self._closed = False

    @property
    def name(self) -> str:
        return "tensorrt"

    def load(self, det_model_path: str, rec_model_path: str) -> None:
        import tensorrt as trt

        logger = trt.Logger(trt.Logger.WARNING)
        self._cudart = _CudaRt()
        self._det = _TrtEngineRunner(det_model_path, self._cudart, logger)
        try:
            self._rec = _TrtEngineRunner(rec_model_path, self._cudart, logger)
        except Exception:
            self.close()
            raise
        if self._det.input_name is not None:
            dshape = self._det.tensors[self._det.input_name]["shape"]
            if len(dshape) == 4 and dshape[2] > 0 and dshape[3] > 0:
                self._det_h, self._det_w = int(dshape[2]), int(dshape[3])
        if self._rec.input_name is not None:
            rshape = self._rec.tensors[self._rec.input_name]["shape"]
            if len(rshape) == 4 and rshape[2] > 0 and rshape[3] > 0:
                self._rec_h, self._rec_w = int(rshape[2]), int(rshape[3])
        atexit.register(self.close)

    def detect_prob_map(self, bgr: np.ndarray) -> Tuple[np.ndarray, LetterboxMeta]:
        if self._det is None:
            raise OcrBackendError("TRT det engine not loaded")
        rgb, meta = letterbox_rgb(bgr, self._det_w, self._det_h)
        chw = (rgb.transpose(2, 0, 1).astype(np.float32) - _DET_MEAN) / _DET_STD
        inp = np.expand_dims(chw, 0)
        with self._lock:
            out = self._det.infer(inp)
        return np.asarray(out, dtype=np.float32).reshape(self._det_h, self._det_w), meta

    def recognize_logits(self, rgb_crop: np.ndarray) -> np.ndarray:
        if self._rec is None:
            raise OcrBackendError("TRT rec engine not loaded")
        strip = prepare_rec_rgb(rgb_crop, self._rec_w, self._rec_h)
        chw = (strip.transpose(2, 0, 1).astype(np.float32) - 127.5) / 127.5
        inp = np.expand_dims(chw, 0)
        with self._lock:
            out = self._rec.infer(inp)
        arr = np.asarray(out, dtype=np.float32)
        return arr[0] if arr.ndim == 3 else arr

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for attr in ("_det", "_rec"):
            runner = getattr(self, attr, None)
            if runner is not None:
                runner.close()
                setattr(self, attr, None)
