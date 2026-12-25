#!/bin/bash
# Build minimal ABI-compatible shims for libcufft.so.11 and libcurand.so.10.
#
# Prebuilt onnxruntime-gpu wheels list both libraries as DT_NEEDED even though
# libonnxruntime_providers_cuda.so imports 0 symbols from libcurand and only
# 5 STFT symbols from libcufft (unused by vision/object-detection models).
# Replacing those 396 MB of unused libraries with 28 KB shims keeps the dynamic
# loader satisfied; placing real libraries in /config/.local/lib overrides these
# shims via LD_LIBRARY_PATH if STFT on GPU is ever needed.

set -euxo pipefail

out_dir="${1:-/usr/local/lib}"
mkdir -p "${out_dir}"

tmp_dir="$(mktemp -d)"
trap 'rm -rf "${tmp_dir}"' EXIT

cat > "${tmp_dir}/cufft_stub.c" << 'EOF'
/* CUFFT_NOT_IMPLEMENTED = 14 */
int cufftCreate(int *plan) {
    (void)plan;
    return 14;
}
int cufftDestroy(int plan) {
    (void)plan;
    return 0;
}
int cufftSetStream(int plan, void *stream) {
    (void)plan;
    (void)stream;
    return 14;
}
int cufftXtMakePlanMany(
    int plan,
    int rank,
    long long *n,
    long long *inembed,
    long long istride,
    long long idist,
    int inputtype,
    long long *onembed,
    long long ostride,
    long long odist,
    int outputtype,
    long long batch,
    unsigned long *workSize,
    int executiontype
) {
    (void)plan;
    (void)rank;
    (void)n;
    (void)inembed;
    (void)istride;
    (void)idist;
    (void)inputtype;
    (void)onembed;
    (void)ostride;
    (void)odist;
    (void)outputtype;
    (void)batch;
    (void)workSize;
    (void)executiontype;
    return 14;
}
int cufftXtExec(int plan, void *input, void *output, int direction) {
    (void)plan;
    (void)input;
    (void)output;
    (void)direction;
    return 14;
}
EOF

cat > "${tmp_dir}/curand_stub.c" << 'EOF'
void _frigate_curand_stub_noop(void) {}
EOF

cat > "${tmp_dir}/cufft.map" << 'EOF'
libcufft.so.11 {
    global:
        cufftCreate;
        cufftDestroy;
        cufftSetStream;
        cufftXtMakePlanMany;
        cufftXtExec;
    local:
        *;
};
EOF

cat > "${tmp_dir}/curand.map" << 'EOF'
libcurand.so.10 {
    global:
        _frigate_curand_stub_noop;
    local:
        *;
};
EOF

gcc -shared -fPIC -O2 -Wl,-soname,libcufft.so.11 \
    -Wl,--version-script="${tmp_dir}/cufft.map" \
    -o "${out_dir}/libcufft.so.11" "${tmp_dir}/cufft_stub.c"
gcc -shared -fPIC -O2 -Wl,-soname,libcurand.so.10 \
    -Wl,--version-script="${tmp_dir}/curand.map" \
    -o "${out_dir}/libcurand.so.10" "${tmp_dir}/curand_stub.c"
strip --strip-unneeded "${out_dir}/libcufft.so.11" "${out_dir}/libcurand.so.10"
