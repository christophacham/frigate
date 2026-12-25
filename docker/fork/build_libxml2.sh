#!/bin/bash
# Build libxml2 2.9.14 without ICU (eliminates 35 MB of libicudata/libicui18n/libicuuc)
# while preserving full XML parsing support for nginx-vod-module and FFmpeg.

set -euxo pipefail

LIBXML2_VERSION="2.9.14"

export DEBIAN_FRONTEND=noninteractive
apt-get -qq update
apt-get -qq install -y --no-install-recommends \
    ca-certificates \
    curl \
    xz-utils \
    gcc \
    make \
    zlib1g-dev

build_dir="$(mktemp -d)"
trap 'rm -rf "${build_dir}"' EXIT
cd "${build_dir}"

curl -fsSL "https://download.gnome.org/sources/libxml2/2.9/libxml2-${LIBXML2_VERSION}.tar.xz" | tar -xJ
cd "libxml2-${LIBXML2_VERSION}"

./configure \
    --prefix=/usr/local \
    --enable-shared \
    --disable-static \
    --without-icu \
    --without-python \
    --without-lzma \
    --without-debug \
    --without-docbook \
    --without-ftp \
    --without-http

make -j"$(nproc)"
make install

mkdir -p /libxml2-runtime/usr/local/lib
cp -a /usr/local/lib/libxml2.so* /libxml2-runtime/usr/local/lib/
strip --strip-unneeded /libxml2-runtime/usr/local/lib/libxml2.so* || true
