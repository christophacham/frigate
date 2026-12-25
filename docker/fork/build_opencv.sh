#!/bin/bash
# Build a minimal headless OpenCV 4.14.0 Python extension containing only the
# modules Frigate uses (core, imgproc, imgcodecs, videoio, dnn, calib3d,
# objdetect, and contrib face for FaceDetector landmarks).
#
# Links directly against our shared FFmpeg 8.1.4 and system JPEG/PNG/WebP libs
# instead of bundling Qt5, a duplicate 36 MB OpenBLAS, a duplicate 20 MB FFmpeg,
# and 50+ unused contrib modules (~27 MB vs 246 MB in upstream).

set -euxo pipefail

OPENCV_VERSION="4.14.0"
SITE_PACKAGES="/usr/local/lib/python3.11/dist-packages"
OUT_SITE="/opencv-out${SITE_PACKAGES}"

export DEBIAN_FRONTEND=noninteractive
apt-get -qq update
apt-get -qq install -y --no-install-recommends \
    ca-certificates \
    curl \
    cmake \
    ninja-build \
    g++ \
    pkg-config \
    python3.11 \
    python3.11-dev \
    libjpeg62-turbo-dev \
    libpng-dev \
    libwebp-dev \
    zlib1g-dev \
    libx264-dev \
    libopus-dev \
    libmp3lame-dev \
    libdav1d-dev \
    libssl-dev \
    libbz2-dev

update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

# Install matching numpy headers for cv2 Python bindings
curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
python3 /tmp/get-pip.py --break-system-packages -q pip
pip3 install --no-cache-dir --break-system-packages -q "numpy==1.26.*"

export PKG_CONFIG_PATH="/usr/lib/ffmpeg/8.0/lib/pkgconfig:/usr/local/lib/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"
export LD_LIBRARY_PATH="/usr/lib/ffmpeg/8.0/lib:/usr/local/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

build_dir="$(mktemp -d)"
trap 'rm -rf "${build_dir}"' EXIT
cd "${build_dir}"

curl -fsSL "https://github.com/opencv/opencv/archive/refs/tags/${OPENCV_VERSION}.tar.gz" | tar -xz
curl -fsSL "https://github.com/opencv/opencv_contrib/archive/refs/tags/${OPENCV_VERSION}.tar.gz" | tar -xz

mkdir -p build && cd build
cmake -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/usr/local \
    -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-rpath,/usr/lib/ffmpeg/8.0/lib" \
    -DCMAKE_MODULE_LINKER_FLAGS="-Wl,-rpath,/usr/lib/ffmpeg/8.0/lib" \
    -DOPENCV_EXTRA_MODULES_PATH="${build_dir}/opencv_contrib-${OPENCV_VERSION}/modules" \
    -DBUILD_LIST=core,imgproc,imgcodecs,videoio,dnn,calib3d,objdetect,face,python3 \
    -DBUILD_SHARED_LIBS=OFF \
    -DBUILD_TESTS=OFF \
    -DBUILD_PERF_TESTS=OFF \
    -DBUILD_EXAMPLES=OFF \
    -DBUILD_DOCS=OFF \
    -DBUILD_JAVA=OFF \
    -DBUILD_opencv_apps=OFF \
    -DBUILD_opencv_python2=OFF \
    -DBUILD_opencv_python3=ON \
    -DBUILD_ZLIB=OFF \
    -DBUILD_JPEG=OFF \
    -DBUILD_PNG=OFF \
    -DBUILD_WEBP=OFF \
    -DWITH_QT=OFF \
    -DWITH_GTK=OFF \
    -DWITH_OPENGL=OFF \
    -DWITH_CUDA=OFF \
    -DWITH_OPENCL=OFF \
    -DWITH_IPP=OFF \
    -DWITH_ITT=OFF \
    -DWITH_EIGEN=OFF \
    -DWITH_LAPACK=OFF \
    -DWITH_OPENEXR=OFF \
    -DWITH_TIFF=OFF \
    -DWITH_JASPER=OFF \
    -DWITH_OPENJPEG=OFF \
    -DWITH_GSTREAMER=OFF \
    -DWITH_V4L=OFF \
    -DWITH_1394=OFF \
    -DWITH_FFMPEG=ON \
    -DWITH_JPEG=ON \
    -DWITH_PNG=ON \
    -DWITH_WEBP=ON \
    -DWITH_PROTOBUF=ON \
    -DBUILD_PROTOBUF=ON \
    -DOPENCV_DNN_OPENCL=OFF \
    -DOPENCV_ENABLE_NONFREE=OFF \
    -DCV_ENABLE_INTRINSICS=ON \
    -DPYTHON3_EXECUTABLE=/usr/bin/python3.11 \
    -DPYTHON3_PACKAGES_PATH="${SITE_PACKAGES}" \
    "${build_dir}/opencv-${OPENCV_VERSION}"

ninja -j"$(nproc)" opencv_python3
DESTDIR=/opencv-out cmake --install . --component python

# Strip symbols and remove unused cascade data from cv2 package (keep .pyi stubs for mypy)
find "${OUT_SITE}/cv2" -name '*.so*' -exec strip --strip-unneeded {} +
rm -rf "${OUT_SITE}/cv2/data"
test -f "${OUT_SITE}/cv2/__init__.pyi"

# Verify config paths do not reference build staging dir and every cv2 API is present
! grep -rn "/opencv-out" "${OUT_SITE}/cv2"
cp -a "${OUT_SITE}/cv2" "${SITE_PACKAGES}/cv2"
python3 -c '
import cv2
for attr in [
    "GaussianBlur", "VideoCapture", "FaceDetectorYN", "estimateAffinePartial2D",
    "phaseCorrelate", "matchTemplate", "calcHist", "compareHist", "createCLAHE",
    "imencode", "imdecode", "cvtColor", "resize", "warpAffine", "warpPerspective",
]:
    assert hasattr(cv2, attr), f"missing cv2.{attr}"
assert hasattr(cv2.dnn, "NMSBoxes"), "missing cv2.dnn.NMSBoxes"
assert hasattr(cv2.face, "createFacemarkLBF"), "missing cv2.face.createFacemarkLBF"
print("Minimal OpenCV verified:", cv2.__version__)
'
du -sh "${OUT_SITE}/cv2"
