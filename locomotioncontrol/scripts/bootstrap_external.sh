#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT="$ROOT/runs/external"
export http_proxy="${http_proxy:-http://192.168.16.76:18000}"
export https_proxy="${https_proxy:-http://192.168.16.76:18000}"
mkdir -p "$EXT"
if [ ! -d "$EXT/MotionChallenge-holomotion-v2-0-0/.git" ]; then
  git clone --recurse-submodules https://github.com/MotionChallenge-Project/MotionChallenge-holomotion-v2-0-0.git \
    "$EXT/MotionChallenge-holomotion-v2-0-0"
fi
cd "$EXT/MotionChallenge-holomotion-v2-0-0"
git checkout b195269d48533fecd43d9345a9ff8e545f13677c
git submodule update --init --recursive
if [ ! -f "$EXT/holomotion_weights/model_10500.onnx" ]; then
  mkdir -p "$EXT/holomotion_weights"
  curl -fL --retry 3 -o "$EXT/holomotion_weights/model_10500.onnx" \
    'https://huggingface.co/HorizonRobotics/HoloMotion_models/resolve/e3c90dd1f7483d02d3b4d2e5fb3a359c6ff9c67a/HoloMotion_motion_tracking_model_v2.0.0/exported/model_10500.onnx'
fi
echo "b0681976135eed572d1d20aefc52ec65c149bdc636f2594a6436fa7136a3fc86  $EXT/holomotion_weights/model_10500.onnx" | sha256sum -c -
