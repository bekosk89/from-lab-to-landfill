#!/usr/bin/env bash
# Download the public datasets and pretrained CNN weights, convert CNNs to ONNX.
# Run from the project root:  bash tools/get_data.sh
set -e
mkdir -p data_raw models _downloads
cd _downloads

# 1) TrashNet (Yang & Thung, 2016) - 2,527 studio photos, white background
[ -d trashnet ] || git clone --depth 1 https://github.com/garythung/trashnet
[ -d ../data_raw/trashnet_imgs ] || unzip -q trashnet/data/dataset-resized.zip -d ../data_raw/trashnet_imgs

# 2) RealWaste (Single et al., 2023) - 4,752 photos taken at a landfill (also on UCI, id 908)
[ -d ../data_raw/realwaste ] || git clone --depth 1 https://github.com/sam-single/realwaste ../data_raw/realwaste

# 3) Garbage Classification (12 classes) (Mohamed, Kaggle 2021) - mostly web-scraped photos.
#    Mirrored inside this public GitHub repo (~0.7 GB). tools/find_duplicates.py later removes
#    the ~2.4k images that are copies of TrashNet.
[ -d garbage12_repo ] || git clone --depth 1 https://github.com/arshpreet-nar/7TH-SEMESTER-PROJECT- garbage12_repo
[ -e ../data_raw/garbage12 ] || ln -s "$(pwd)/garbage12_repo/garbage_classification Dataset" ../data_raw/garbage12
#    (Or download it from Kaggle and put the class folders in data_raw/garbage12/.)

# 4) OPTIONAL fourth dataset - TrashBox (web images, ~17.8k, large download).
#    Uncomment, then move/rename its class folders into data_raw/trashbox/<class>/
# git clone --depth 1 https://github.com/nikhilvenkatkumsetty/TrashBox ../data_raw/trashbox_repo

# 5) ImageNet-pretrained CNNs (Caffe weights) -> ONNX
[ -d MobileNet-Caffe ] || git clone --depth 1 https://github.com/shicai/MobileNet-Caffe
[ -d SqueezeNet ] || git clone --depth 1 https://github.com/forresti/SqueezeNet
cd ..
python tools/caffe2onnx_min.py _downloads/MobileNet-Caffe/mobilenet_v2_deploy.prototxt \
    _downloads/MobileNet-Caffe/mobilenet_v2.caffemodel models/mobilenet_v2.onnx --extra-outputs pool6
python tools/caffe2onnx_min.py _downloads/MobileNet-Caffe/mobilenet_deploy.prototxt \
    _downloads/MobileNet-Caffe/mobilenet.caffemodel models/mobilenet_v1.onnx --extra-outputs pool6
python tools/caffe2onnx_min.py _downloads/SqueezeNet/SqueezeNet_v1.1/deploy.prototxt \
    _downloads/SqueezeNet/SqueezeNet_v1.1/squeezenet_v1.1.caffemodel models/squeezenet_v1_1.onnx --extra-outputs fire9/concat
echo "done - now run: bash run_all.sh"
