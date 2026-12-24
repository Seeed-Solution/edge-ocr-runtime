"""Check device selection in run.sh without Docker or a real board."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def run(tmp_path):
    shutil.copy(ROOT / "run.sh", tmp_path)
    shutil.copy(ROOT / "project.yaml", tmp_path)
    shutil.copytree(ROOT / "boards", tmp_path / "boards")
    for config in tmp_path.glob("boards/*/config/config*.json"):
        if not config.name.endswith(".example.json"):
            config.unlink()

    def call(*args, compatible=b""):
        device_tree = tmp_path / "compatible"
        device_tree.write_bytes(compatible)
        env = {**os.environ, "DEVICE_TREE_COMPATIBLE": str(device_tree)}
        return subprocess.run(["bash", "run.sh", *args], cwd=tmp_path, env=env, capture_output=True, text=True)

    call.dir = tmp_path
    return call


@pytest.mark.parametrize(
    "compatible, device, board",
    [
        (b"radxa,rock-5b\0rockchip,rk3588\0", "recomputer_rk3588", "recomputer_rk3588"),
        (b"vendor,board\0rockchip,rk3576\0", "recomputer_rk3576", "recomputer_rk3576"),
        (b"nvidia,p3768-0000+p3767-0003-super\0nvidia,p3767-0003\0nvidia,tegra234\0", "recomputer_j30", "jetson_orin"),
        (b"nvidia,p3768-0000+p3767-0000-super\0nvidia,p3767-0000\0nvidia,tegra234\0", "recomputer_j40", "jetson_orin"),
    ],
)
def test_detects_device_and_creates_config(run, compatible, device, board):
    result = run(compatible=compatible)
    assert f"Detected {device}" in result.stdout
    assert "Set source.uri" in result.stderr
    assert list(run.dir.glob(f"boards/{board}/config/config*.json"))


def test_lists_devices_when_unknown(run):
    for result in (run(), run(compatible=b"nvidia,p3701-0005\0nvidia,tegra234\0"), run("raspberry-pi")):
        assert result.returncode == 1
        assert "recomputer_rk3576 recomputer_rk3588 recomputer_j30 recomputer_j40 recamera_pro recamera_2002" in result.stderr


def test_refuses_to_start_with_the_example_camera_address(run):
    run("rk3588")
    result = run("rk3588")
    assert result.returncode == 1
    assert "to your camera first" in result.stderr


def test_recamera_points_to_its_own_source(run):
    result = run("recamera-2002")
    assert result.returncode == 1
    assert "github.com/suharvest/sscma-example-sg200x" in result.stderr
