"""rknnlite reads the SoC name from the mounted file when there is one."""
import sys
from types import ModuleType, SimpleNamespace

import pytest

import backends.rknn_backend as rknn_backend

DEFAULT = "/proc/device-tree/compatible"


@pytest.mark.parametrize("mounted", [True, False])
def test_soc_file(mounted, tmp_path, monkeypatch):
    runtime = SimpleNamespace(DEVICE_COMPATIBLE_NODE=DEFAULT)
    api = ModuleType("rknnlite.api")
    api.RKNNLite = SimpleNamespace(NPU_CORE_AUTO=0)
    api.rknn_runtime = runtime
    monkeypatch.setitem(sys.modules, "rknnlite", ModuleType("rknnlite"))
    monkeypatch.setitem(sys.modules, "rknnlite.api", api)
    soc_file = tmp_path / "soc-compatible"
    if mounted:
        soc_file.write_bytes(b"rockchip,rk3576\0")
    monkeypatch.setattr(rknn_backend, "SOC_FILE", str(soc_file))
    backend = rknn_backend.RknnOcrBackend()
    monkeypatch.setattr(backend, "_load_one", lambda *_a: object())
    monkeypatch.setattr(backend, "close", lambda: None)
    backend.load("det.rknn", "rec.rknn")
    assert runtime.DEVICE_COMPATIBLE_NODE == (str(soc_file) if mounted else DEFAULT)
