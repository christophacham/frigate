#!/bin/bash
# Build a lean shared-library FFmpeg 8.1.4 with full NVIDIA CUDA/NVDEC/NVENC
# and scale_cuda support for Frigate's TensorRT/CUDA fork image.
#
# Installs the full prefix (including headers/pkgconfig for OpenCV build) to
# /usr/lib/ffmpeg/8.0 and a stripped runtime-only copy to /ffmpeg-runtime.

set -euxo pipefail

FFMPEG_VERSION="8.1.4"
NV_CODEC_HEADERS_TAG="n12.2.72.0"
PREFIX="/usr/lib/ffmpeg/8.0"

export DEBIAN_FRONTEND=noninteractive
apt-get -qq update
apt-get -qq install -y --no-install-recommends \
    ca-certificates \
    curl \
    xz-utils \
    make \
    gcc \
    g++ \
    clang \
    llvm \
    pkg-config \
    nasm \
    yasm \
    libx264-dev \
    libopus-dev \
    libmp3lame-dev \
    libdav1d-dev \
    libwebp-dev \
    libssl-dev \
    zlib1g-dev \
    libbz2-dev

export PKG_CONFIG_PATH="/usr/local/lib/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"
export LD_LIBRARY_PATH="/usr/local/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

build_dir="$(mktemp -d)"
trap 'rm -rf "${build_dir}"' EXIT
cd "${build_dir}"

curl -fsSL "https://github.com/FFmpeg/nv-codec-headers/archive/refs/tags/${NV_CODEC_HEADERS_TAG}.tar.gz" | tar -xz
make -C "nv-codec-headers-${NV_CODEC_HEADERS_TAG}" PREFIX=/usr/local install

curl -fsSL "https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz" -o ffmpeg.tar.xz
tar -xf ffmpeg.tar.xz
cd "ffmpeg-${FFMPEG_VERSION}"

./configure \
    --prefix="${PREFIX}" \
    --enable-shared \
    --disable-static \
    --disable-doc \
    --disable-debug \
    --disable-ffplay \
    --disable-autodetect \
    --enable-gpl \
    --enable-version3 \
    --enable-pthreads \
    --enable-zlib \
    --enable-bzlib \
    --enable-iconv \
    --enable-openssl \
    --enable-libxml2 \
    --enable-libx264 \
    --enable-libopus \
    --enable-libmp3lame \
    --enable-libdav1d \
    --enable-libwebp \
    --enable-ffnvcodec \
    --enable-cuda-llvm \
    --enable-cuvid \
    --enable-nvdec \
    --enable-nvenc \
    --extra-ldflags="-L/usr/local/lib -Wl,-rpath,/usr/local/lib:${PREFIX}/lib"

make -j"$(nproc)"
make install

mkdir -p /ffmpeg-runtime/usr/lib/ffmpeg/8.0
cp -a "${PREFIX}/bin" "${PREFIX}/lib" /ffmpeg-runtime/usr/lib/ffmpeg/8.0/
rm -rf /ffmpeg-runtime/usr/lib/ffmpeg/8.0/lib/pkgconfig
strip --strip-unneeded /ffmpeg-runtime/usr/lib/ffmpeg/8.0/bin/* /ffmpeg-runtime/usr/lib/ffmpeg/8.0/lib/*.so* || true

# Symlink legacy version paths so configs or scripts referencing 5.0/7.0 keep working
ln -sfn 8.0 /ffmpeg-runtime/usr/lib/ffmpeg/7.0
ln -sfn 8.0 /ffmpeg-runtime/usr/lib/ffmpeg/5.0
