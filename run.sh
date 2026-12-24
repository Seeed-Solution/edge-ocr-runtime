#!/usr/bin/env bash
# Start the stack for one device: ./run.sh [device]
# Without a device, the board is detected from its device tree.
set -euo pipefail
cd "$(dirname "$0")"

devices() { awk '/^devices:/ {on=1; next} on && /^  [^ ].*:$/ {sub(/:$/, "", $1); print $1}' project.yaml; }
field() { awk -v dev="$1:" -v key="$2:" '/^  [^ ]/ {cur=$1} cur == dev && $1 == key {sub(/^ *[^ ]+ /, ""); print; exit}' project.yaml; }
die() { echo "$*" >&2; exit 1; }
list_and_exit() { die "$1 Choose one of: $(devices | paste -sd' ' -)"; }

device=${1:-}
if [ -z "$device" ]; then
  soc=$(tr '\0' '\n' 2>/dev/null < "${DEVICE_TREE_COMPATIBLE:-/proc/device-tree/compatible}" || true)
  case "$soc" in
    *rk3576*) device=rk3576 ;;
    *rk3588*) device=rk3588 ;;
    *tegra234*) device=jetson-orin ;;
    *) list_and_exit "Could not detect the device." ;;
  esac
  echo "Detected $device"
fi

runtime=$(field "$device" runtime)
[ -n "$runtime" ] || list_and_exit "Unknown device: $device."
if [ "$runtime" != box ]; then
  die "$device runs its own package, not this container: $(field "$device" package)
Source: $(field "$device" repository) ($(field "$device" directory))"
fi

backend=$(field "$device" backend)
base_url=$(awk '$1 == "model_base_url:" {print $2}' project.yaml)
cd "boards/$device"

config=config/config.json
sums=models.sha256
if [ ! -f "$config" ]; then
  cp "${config%.json}.example.json" "$config"
  die "Created boards/$device/$config. Set source.uri to your camera and run again."
fi
if grep -q '<camera-ip>' "$config"; then
  die "Set source.uri in boards/$device/$config to your camera first."
fi

mkdir -p models
while read -r _ file; do
  [ -f "models/$file" ] && continue
  echo "Downloading $file"
  curl -fL --retry 2 -o "models/$file.part" "$base_url/$file"
  mv "models/$file.part" "models/$file"
done < "$sums"
(cd models && sha256sum -c --quiet "../$sums")

case "$backend" in
  rknn)
    if [ ! -d rknnsite ]; then
      site=$(python3 -c 'import os, rknnlite; print(os.path.dirname(os.path.dirname(rknnlite.__file__)))') ||
        die "Install rknn_toolkit_lite2 for the system python3 first."
      mkdir rknnsite.part
      for pkg in rknnlite ruamel psutil; do
        [ ! -e "$site/$pkg" ] || cp -rL "$site/$pkg" rknnsite.part/
      done
      mv rknnsite.part rknnsite
    fi
    ;;
  tensorrt)
    while read -r _ file; do
      engine=models/${file%.onnx}.engine
      [ -f "$engine" ] && continue
      echo "Building $engine (this can take several minutes)"
      /usr/src/tensorrt/bin/trtexec --onnx="models/$file" --saveEngine="$engine.part" \
        --fp16 --builderOptimizationLevel=2 --memPoolSize=workspace:1024MiB
      mv "$engine.part" "$engine"
    done < "$sums"
    ;;
esac

# A changed config gets a new revision, so compose recreates the container.
CONFIG_REV=$(sha256sum "$config" | cut -c1-12)
export CONFIG_REV
docker compose -p edge-ocr up -d
