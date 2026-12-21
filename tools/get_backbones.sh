#!/usr/bin/env bash
# Fetch only the upstream CNNs needed for the demo.
set -eu
cd "$(dirname "$0")/.."
mkdir -p models _downloads
cd _downloads
[ -d MobileNet-Caffe ] || git clone --depth 1 https://github.com/shicai/MobileNet-Caffe
[ -d SqueezeNet ] || git clone --depth 1 https://github.com/forresti/SqueezeNet
cd ..
python tools/caffe2onnx_min.py _downloads/MobileNet-Caffe/mobilenet_v2_deploy.prototxt \
    _downloads/MobileNet-Caffe/mobilenet_v2.caffemodel models/mobilenet_v2.onnx --extra-outputs pool6
python tools/caffe2onnx_min.py _downloads/MobileNet-Caffe/mobilenet_deploy.prototxt \
    _downloads/MobileNet-Caffe/mobilenet.caffemodel models/mobilenet_v1.onnx --extra-outputs pool6
python tools/caffe2onnx_min.py _downloads/SqueezeNet/SqueezeNet_v1.1/deploy.prototxt \
    _downloads/SqueezeNet/SqueezeNet_v1.1/squeezenet_v1.1.caffemodel models/squeezenet_v1_1.onnx --extra-outputs fire9/concat
