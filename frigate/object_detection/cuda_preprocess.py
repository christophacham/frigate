"""CUDA PTX detector input preprocessor for bit-identical GPU preprocessing.

Compiles a lightweight PTX module directly through the NVIDIA driver API
(libcuda.so.1) with zero build-time or runtime CUDA toolkit dependencies.
Reads I420 YUV frames directly from registered POSIX shared memory (or a
device staging fallback) and writes bit-identical tensors into the detector's
GPU input buffer on ONNX Runtime's compute stream.
"""

from __future__ import annotations

import ctypes
import logging
import os
import struct
from typing import Any

import numpy as np

from frigate.detectors.detector_config import (
    InputDTypeEnum,
    InputTensorEnum,
    ModelConfig,
    PixelFormatEnum,
)
from frigate.util.image import UntrackedSharedMemory

logger = logging.getLogger(__name__)

# CUDA Driver API constants
_CUDA_SUCCESS = 0
_CU_MEMHOSTREGISTER_PORTABLE = 0x01
_CU_MEMHOSTREGISTER_DEVICEMAP = 0x02
_CU_JIT_ERROR_LOG_BUFFER = 5
_CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6
_CU_LAUNCH_PARAM_END = 0
_CU_LAUNCH_PARAM_BUFFER_POINTER = 1
_CU_LAUNCH_PARAM_BUFFER_SIZE = 2

# Maximum pinned SHM slots retained per detector process to bound locked RAM
_DEFAULT_MAX_REGISTERED_SHMS = 256

# Packed parameter layouts for cuLaunchKernel extra buffer
_YUV_PARAM_STRUCT = struct.Struct("<QQddiiiiiiiiI")
_HWC_PARAM_STRUCT = struct.Struct("<QQiiI")

# Capability SHM prefix advertising per-scene YUV GPU offload readiness
_YUV_CAP_SHM_PREFIX = "det-yuv-cap-"


def is_cuda_preprocess_enabled() -> bool:
    """Return whether CUDA detector preprocessing is enabled via environment.

    Defaults to True. Can be disabled by setting CUDA_PREPROCESS=false.
    """
    raw = os.environ.get("CUDA_PREPROCESS")
    if raw is None:
        return True
    return raw.strip().lower() in ("true", "1", "yes", "on")


def _emit_fetch_y(idx: int, ry: str, rx: str, dst_u32: str) -> str:
    """Emit inline PTX to load one cropped I420 luma byte with pad=16."""
    return f"""
    sub.s32 %ts0, {ry}, %y_dst_y0;
    sub.s32 %ts1, {rx}, %y_dst_x0;
    setp.ge.s32 %tp0, %ts0, 0;
    setp.lt.s32 %tp1, %ts0, %y_h;
    and.pred %tp0, %tp0, %tp1;
    setp.ge.s32 %tp1, %ts1, 0;
    and.pred %tp0, %tp0, %tp1;
    setp.lt.s32 %tp1, %ts1, %y_w;
    and.pred %tp0, %tp0, %tp1;
    mov.u32 {dst_u32}, 16;
    @!%tp0 bra L_FY_{idx};
    add.s32 %ts2, %y_y0, %ts0;
    add.s32 %ts3, %y_x0, %ts1;
    mad.lo.s32 %ts4, %ts2, %frame_w, %ts3;
    cvt.u64.s32 %trd0, %ts4;
    add.u64 %trd0, %frame_ptr, %trd0;
    ld.global.nc.u8 {dst_u32}, [%trd0];
L_FY_{idx}:
"""


def _emit_fetch_uv(idx: int, cy: str, cx: str, u_reg: str, v_reg: str) -> str:
    """Emit inline PTX to load one cropped I420 chroma (U, V) pair with pad=128."""
    return f"""
    shr.s32 %ts5, {cy}, 1;
    and.b32 %ts6, {cy}, 1;
    sub.s32 %ts8, %ts5, %uv_dst_y0;
    sub.s32 %ts9, {cx}, %uv_dst_x0;
    setp.ge.s32 %tp2, %ts8, 0;
    setp.lt.s32 %tp3, %ts8, %uv_crop_h;
    and.pred %tp2, %tp2, %tp3;
    setp.ge.s32 %tp3, %ts9, 0;
    and.pred %tp2, %tp2, %tp3;
    setp.lt.s32 %tp3, %ts9, %uv_crop_w;
    and.pred %tp2, %tp2, %tp3;
    mov.u32 {u_reg}, 128;
    mov.u32 {v_reg}, 128;
    @!%tp2 bra L_FUV_{idx};
    add.s32 %ts10, %u_base_y, %ts8;
    add.s32 %ts11, %ts10, %uv_height;
    setp.ne.s32 %tp4, %ts6, 0;
    selp.s32 %ts12, %uv_width, 0, %tp4;
    add.s32 %ts12, %ts12, %uv_x_off;
    add.s32 %ts12, %ts12, %ts9;
    mad.lo.s32 %ts13, %ts10, %frame_w, %ts12;
    cvt.u64.s32 %trd1, %ts13;
    add.u64 %trd1, %frame_ptr, %trd1;
    ld.global.nc.u8 {u_reg}, [%trd1];
    mad.lo.s32 %ts14, %ts11, %frame_w, %ts12;
    cvt.u64.s32 %trd2, %ts14;
    add.u64 %trd2, %frame_ptr, %trd2;
    ld.global.nc.u8 {v_reg}, [%trd2];
L_FUV_{idx}:
"""


def _emit_yuv_to_pix(
    idx: int, y_reg: str, u_reg: str, v_reg: str, c0: str, c1: str, c2: str
) -> str:
    """Emit exact OpenCV 4.14.0 BT.601 20-bit YUV -> RGB/BGR or passthrough YUV."""
    return f"""
    @%is_yuv bra L_PYUV_{idx};
    sub.s32 %ts15, {y_reg}, 16;
    max.s32 %ts15, %ts15, 0;
    mad.lo.s32 %ts15, %ts15, 1220542, 524288;
    sub.s32 %ts16, {u_reg}, 128;
    sub.s32 %ts17, {v_reg}, 128;
    mad.lo.s32 %ts18, %ts17, 1673527, %ts15;
    shr.s32 %ts18, %ts18, 20;
    max.s32 %ts18, %ts18, 0;
    min.s32 %ts18, %ts18, 255;
    mad.lo.s32 %ts19, %ts16, -409993, %ts15;
    mad.lo.s32 %ts19, %ts17, -852492, %ts19;
    shr.s32 %ts19, %ts19, 20;
    max.s32 %ts19, %ts19, 0;
    min.s32 %ts19, %ts19, 255;
    mad.lo.s32 %ts20, %ts16, 2116026, %ts15;
    shr.s32 %ts20, %ts20, 20;
    max.s32 %ts20, %ts20, 0;
    min.s32 %ts20, %ts20, 255;
    selp.u32 {c0}, %ts20, %ts18, %is_bgr;
    mov.u32 {c1}, %ts19;
    selp.u32 {c2}, %ts18, %ts20, %is_bgr;
    bra L_PEND_{idx};
L_PYUV_{idx}:
    mov.u32 {c0}, {y_reg};
    mov.u32 {c1}, {u_reg};
    mov.u32 {c2}, {v_reg};
L_PEND_{idx}:
"""


def _build_ptx_source() -> bytes:
    """Build the PTX module containing fused YUV and HWC uint8 preprocess kernels."""
    parts = [
        """
.version 7.0
.target sm_50
.address_size 64

// Fused I420 crop + BT.601 RGB/BGR/YUV + OpenCV INTER_LINEAR resize + layout/dtype.
// Matches Frigate create_tensor_input + BaseLocalDetector._transform_input bit-for-bit.
.visible .entry preprocess_yuv(
    .param .u64 p_frame,
    .param .u64 p_dst,
    .param .f64 p_scale_x,
    .param .f64 p_scale_y,
    .param .s32 p_frame_w,
    .param .s32 p_frame_h,
    .param .s32 p_r0,
    .param .s32 p_r1,
    .param .s32 p_r2,
    .param .s32 p_r3,
    .param .s32 p_dst_w,
    .param .s32 p_dst_h,
    .param .u32 p_flags
)
{
    .reg .pred %p<12>, %tp<6>, %is_yuv, %is_bgr, %eq_x, %eq_y, %eq_cx, %eq_cy;
    .reg .s32 %dx, %dy, %dst_w, %dst_h, %frame_w, %frame_h, %r0, %r1, %r2, %r3;
    .reg .s32 %cx1, %cy1, %cx2, %cy2, %y_x0, %y_y0, %y_w, %y_h, %y_dst_x0, %y_dst_y0;
    .reg .s32 %uv_width, %uv_height, %uv_x_off, %uv_y_off;
    .reg .s32 %uv_crop_w, %uv_crop_h, %uv_dst_x0, %uv_dst_y0, %u_base_y, %size;
    .reg .s32 %x0, %x1, %ax0, %ax1, %y0, %y1, %ay0, %ay1, %sm1, %sx, %sy;
    .reg .s32 %ch_x0, %ch_x1, %ch_y0, %ch_y1;
    .reg .s32 %ts<24>, %s<8>;
    .reg .u32 %flags, %pix_fmt, %is_chw, %dtype, %do_resize;
    .reg .u32 %y00, %y01, %y10, %y11;
    .reg .u32 %u00, %v00, %u01, %v01, %u10, %v10, %u11, %v11;
    .reg .u32 %c0, %c1, %c2;
    .reg .u32 %p00_<3>, %p01_<3>, %p10_<3>, %p11_<3>;
    .reg .f32 %f<16>;
    .reg .f64 %fd<6>;
    .reg .u64 %frame_ptr, %dst_ptr, %trd<4>, %rd<6>;

    mov.u32 %s0, %ctaid.x;
    mov.u32 %s1, %ntid.x;
    mov.u32 %s2, %tid.x;
    mad.lo.s32 %dx, %s0, %s1, %s2;

    mov.u32 %s3, %ctaid.y;
    mov.u32 %s4, %ntid.y;
    mov.u32 %s5, %tid.y;
    mad.lo.s32 %dy, %s3, %s4, %s5;

    ld.param.s32 %dst_w, [p_dst_w];
    ld.param.s32 %dst_h, [p_dst_h];
    setp.ge.s32 %p0, %dx, %dst_w;
    setp.ge.s32 %p1, %dy, %dst_h;
    or.pred %p0, %p0, %p1;
    @%p0 bra EXIT;

    ld.param.u64 %frame_ptr, [p_frame];
    ld.param.u64 %dst_ptr, [p_dst];
    ld.param.s32 %frame_w, [p_frame_w];
    ld.param.s32 %frame_h, [p_frame_h];
    ld.param.s32 %r0, [p_r0];
    ld.param.s32 %r1, [p_r1];
    ld.param.s32 %r2, [p_r2];
    ld.param.s32 %r3, [p_r3];
    ld.param.u32 %flags, [p_flags];

    // Exact get_yuv_crop + yuv_crop_and_resize geometry
    max.s32 %cx1, %r0, 0;
    max.s32 %cy1, %r1, 0;
    min.s32 %cx2, %r2, %frame_w;
    min.s32 %cy2, %r3, %frame_h;

    shr.s32 %uv_width, %frame_w, 1;
    shr.s32 %uv_height, %frame_h, 2;
    shr.s32 %uv_x_off, %cx1, 1;
    shr.s32 %uv_y_off, %cy1, 2;
    add.s32 %u_base_y, %frame_h, %uv_y_off;

    sub.s32 %s0, %cx2, %cx1;
    shr.s32 %uv_crop_w, %s0, 1;
    sub.s32 %s1, %cy2, %cy1;
    shr.s32 %uv_crop_h, %s1, 2;

    mov.s32 %y_x0, %cx1;
    mov.s32 %y_y0, %cy1;
    shl.b32 %y_w, %uv_crop_w, 1;
    shl.b32 %y_h, %uv_crop_h, 2;

    min.s32 %s2, %r0, 0;
    neg.s32 %y_dst_x0, %s2;
    min.s32 %s3, %r1, 0;
    neg.s32 %y_dst_y0, %s3;
    shr.s32 %uv_dst_x0, %y_dst_x0, 1;
    shr.s32 %uv_dst_y0, %y_dst_y0, 2;

    sub.s32 %s4, %r3, %r1;
    shr.s32 %s4, %s4, 2;
    shl.b32 %size, %s4, 2;

    and.b32 %pix_fmt, %flags, 3;
    setp.eq.u32 %is_yuv, %pix_fmt, 2;
    setp.eq.u32 %is_bgr, %pix_fmt, 1;
    shr.u32 %is_chw, %flags, 2;
    and.b32 %is_chw, %is_chw, 1;
    shr.u32 %dtype, %flags, 3;
    and.b32 %dtype, %dtype, 3;
    shr.u32 %do_resize, %flags, 5;
    and.b32 %do_resize, %do_resize, 1;

    setp.ne.u32 %p2, %do_resize, 0;
    @%p2 bra DO_RESIZE;

    // Fast path: 1:1 region size equals model input dimensions
    shr.s32 %ch_y0, %dy, 1;
    shr.s32 %ch_x0, %dx, 1;
""",
        _emit_fetch_y(0, "%dy", "%dx", "%y00"),
        _emit_fetch_uv(0, "%ch_y0", "%ch_x0", "%u00", "%v00"),
        _emit_yuv_to_pix(0, "%y00", "%u00", "%v00", "%c0", "%c1", "%c2"),
        """
    bra WRITE_OUT;

DO_RESIZE:
    // Exact OpenCV 4.14.0 INTER_LINEAR X indices and 11-bit fixed-point weights
    // Uses explicit separate mul/add (no FMA) to match OpenCV x86_64 rounding.
    ld.param.f64 %fd0, [p_scale_x];
    cvt.rn.f64.s32 %fd1, %dx;
    add.rn.f64 %fd1, %fd1, 0d3FE0000000000000;
    mul.rn.f64 %fd1, %fd1, %fd0;
    add.rn.f64 %fd1, %fd1, 0dBFE0000000000000;
    cvt.rn.f32.f64 %f0, %fd1;
    cvt.rmi.s32.f32 %sx, %f0;
    cvt.rn.f32.s32 %f1, %sx;
    sub.rn.f32 %f0, %f0, %f1;

    sub.s32 %sm1, %size, 1;
    setp.lt.s32 %p3, %sx, 0;
    selp.s32 %sx, 0, %sx, %p3;
    selp.f32 %f0, 0f00000000, %f0, %p3;
    setp.ge.s32 %p4, %sx, %sm1;
    selp.s32 %sx, %sm1, %sx, %p4;
    selp.f32 %f0, 0f00000000, %f0, %p4;

    mov.s32 %x0, %sx;
    add.s32 %x1, %sx, 1;
    min.s32 %x1, %x1, %sm1;
    mov.f32 %f2, 0f3F800000;
    sub.rn.f32 %f3, %f2, %f0;
    mul.rn.f32 %f3, %f3, 0f45000000;
    cvt.rni.s32.f32 %ax0, %f3;
    mul.rn.f32 %f4, %f0, 0f45000000;
    cvt.rni.s32.f32 %ax1, %f4;

    // Exact OpenCV 4.14.0 INTER_LINEAR Y indices (fy stays unzeroed at borders)
    ld.param.f64 %fd2, [p_scale_y];
    cvt.rn.f64.s32 %fd3, %dy;
    add.rn.f64 %fd3, %fd3, 0d3FE0000000000000;
    mul.rn.f64 %fd3, %fd3, %fd2;
    add.rn.f64 %fd3, %fd3, 0dBFE0000000000000;
    cvt.rn.f32.f64 %f5, %fd3;
    cvt.rmi.s32.f32 %sy, %f5;
    cvt.rn.f32.s32 %f6, %sy;
    sub.rn.f32 %f5, %f5, %f6;

    max.s32 %y0, %sy, 0;
    min.s32 %y0, %y0, %sm1;
    add.s32 %y1, %sy, 1;
    max.s32 %y1, %y1, 0;
    min.s32 %y1, %y1, %sm1;
    sub.rn.f32 %f7, %f2, %f5;
    mul.rn.f32 %f7, %f7, 0f45000000;
    cvt.rni.s32.f32 %ay0, %f7;
    mul.rn.f32 %f8, %f5, 0f45000000;
    cvt.rni.s32.f32 %ay1, %f8;

    // Fetch 4 luma samples with border deduplication
    setp.eq.s32 %eq_x, %x0, %x1;
    setp.eq.s32 %eq_y, %y0, %y1;
""",
        _emit_fetch_y(1, "%y0", "%x0", "%y00"),
        """
    mov.u32 %y01, %y00;
    @%eq_x bra L_SKIP_Y01;
""",
        _emit_fetch_y(2, "%y0", "%x1", "%y01"),
        """
L_SKIP_Y01:
    mov.u32 %y10, %y00;
    mov.u32 %y11, %y01;
    @%eq_y bra L_SKIP_Y1X;
""",
        _emit_fetch_y(3, "%y1", "%x0", "%y10"),
        """
    mov.u32 %y11, %y10;
    @%eq_x bra L_SKIP_Y1X;
""",
        _emit_fetch_y(4, "%y1", "%x1", "%y11"),
        """
L_SKIP_Y1X:

    // Fetch chroma samples with 2x2 subsampling deduplication
    shr.s32 %ch_x0, %x0, 1;
    shr.s32 %ch_x1, %x1, 1;
    shr.s32 %ch_y0, %y0, 1;
    shr.s32 %ch_y1, %y1, 1;
    setp.eq.s32 %eq_cx, %ch_x0, %ch_x1;
    setp.eq.s32 %eq_cy, %ch_y0, %ch_y1;
""",
        _emit_fetch_uv(1, "%ch_y0", "%ch_x0", "%u00", "%v00"),
        """
    mov.u32 %u01, %u00;
    mov.u32 %v01, %v00;
    @%eq_cx bra L_SKIP_UV01;
""",
        _emit_fetch_uv(2, "%ch_y0", "%ch_x1", "%u01", "%v01"),
        """
L_SKIP_UV01:
    mov.u32 %u10, %u00;
    mov.u32 %v10, %v00;
    mov.u32 %u11, %u01;
    mov.u32 %v11, %v01;
    @%eq_cy bra L_SKIP_UV1X;
""",
        _emit_fetch_uv(3, "%ch_y1", "%ch_x0", "%u10", "%v10"),
        """
    mov.u32 %u11, %u10;
    mov.u32 %v11, %v10;
    @%eq_cx bra L_SKIP_UV1X;
""",
        _emit_fetch_uv(4, "%ch_y1", "%ch_x1", "%u11", "%v11"),
        """
L_SKIP_UV1X:
""",
        _emit_yuv_to_pix(1, "%y00", "%u00", "%v00", "%p00_0", "%p00_1", "%p00_2"),
        _emit_yuv_to_pix(2, "%y01", "%u01", "%v01", "%p01_0", "%p01_1", "%p01_2"),
        _emit_yuv_to_pix(3, "%y10", "%u10", "%v10", "%p10_0", "%p10_1", "%p10_2"),
        _emit_yuv_to_pix(4, "%y11", "%u11", "%v11", "%p11_0", "%p11_1", "%p11_2"),
        """
    // Exact OpenCV VResizeLinearVec_32s8u fixed-point bilinear interpolation
    mul.lo.s32 %s0, %p00_0, %ax0; mad.lo.s32 %s0, %p01_0, %ax1, %s0; shr.s32 %s0, %s0, 4;
    mul.lo.s32 %s1, %p10_0, %ax0; mad.lo.s32 %s1, %p11_0, %ax1, %s1; shr.s32 %s1, %s1, 4;
    mul.lo.s32 %s0, %s0, %ay0; shr.s32 %s0, %s0, 16;
    mul.lo.s32 %s1, %s1, %ay1; shr.s32 %s1, %s1, 16;
    add.s32 %s0, %s0, %s1; add.s32 %s0, %s0, 2; shr.s32 %s0, %s0, 2;
    max.s32 %s0, %s0, 0; min.s32 %c0, %s0, 255;

    mul.lo.s32 %s0, %p00_1, %ax0; mad.lo.s32 %s0, %p01_1, %ax1, %s0; shr.s32 %s0, %s0, 4;
    mul.lo.s32 %s1, %p10_1, %ax0; mad.lo.s32 %s1, %p11_1, %ax1, %s1; shr.s32 %s1, %s1, 4;
    mul.lo.s32 %s0, %s0, %ay0; shr.s32 %s0, %s0, 16;
    mul.lo.s32 %s1, %s1, %ay1; shr.s32 %s1, %s1, 16;
    add.s32 %s0, %s0, %s1; add.s32 %s0, %s0, 2; shr.s32 %s0, %s0, 2;
    max.s32 %s0, %s0, 0; min.s32 %c1, %s0, 255;

    mul.lo.s32 %s0, %p00_2, %ax0; mad.lo.s32 %s0, %p01_2, %ax1, %s0; shr.s32 %s0, %s0, 4;
    mul.lo.s32 %s1, %p10_2, %ax0; mad.lo.s32 %s1, %p11_2, %ax1, %s1; shr.s32 %s1, %s1, 4;
    mul.lo.s32 %s0, %s0, %ay0; shr.s32 %s0, %s0, 16;
    mul.lo.s32 %s1, %s1, %ay1; shr.s32 %s1, %s1, 16;
    add.s32 %s0, %s0, %s1; add.s32 %s0, %s0, 2; shr.s32 %s0, %s0, 2;
    max.s32 %s0, %s0, 0; min.s32 %c2, %s0, 255;

WRITE_OUT:
    mad.lo.s32 %s6, %dy, %dst_w, %dx;
    mul.lo.s32 %s7, %dst_w, %dst_h;
    setp.eq.u32 %p5, %dtype, 0;
    @!%p5 bra WRITE_FLOAT;
    setp.ne.u32 %p6, %is_chw, 0;
    @%p6 bra WRITE_U8_CHW;
    mul.lo.s32 %s0, %s6, 3;
    cvt.u64.s32 %rd0, %s0;
    add.u64 %rd0, %dst_ptr, %rd0;
    st.global.u8 [%rd0+0], %c0;
    st.global.u8 [%rd0+1], %c1;
    st.global.u8 [%rd0+2], %c2;
    bra EXIT;
WRITE_U8_CHW:
    cvt.u64.s32 %rd0, %s6;
    cvt.u64.s32 %rd1, %s7;
    add.u64 %rd2, %dst_ptr, %rd0;
    st.global.u8 [%rd2], %c0;
    add.u64 %rd2, %rd2, %rd1;
    st.global.u8 [%rd2], %c1;
    add.u64 %rd2, %rd2, %rd1;
    st.global.u8 [%rd2], %c2;
    bra EXIT;
WRITE_FLOAT:
    cvt.rn.f32.u32 %f9,  %c0;
    cvt.rn.f32.u32 %f10, %c1;
    cvt.rn.f32.u32 %f11, %c2;
    setp.eq.u32 %p7, %dtype, 1;
    @!%p7 bra STORE_FLOAT;
    mov.f32 %f12, 0f437F0000;
    div.rn.f32 %f9,  %f9,  %f12;
    div.rn.f32 %f10, %f10, %f12;
    div.rn.f32 %f11, %f11, %f12;
STORE_FLOAT:
    setp.ne.u32 %p8, %is_chw, 0;
    @%p8 bra STORE_F32_CHW;
    mul.lo.s32 %s0, %s6, 3;
    mul.wide.s32 %rd0, %s0, 4;
    add.u64 %rd0, %dst_ptr, %rd0;
    st.global.f32 [%rd0+0], %f9;
    st.global.f32 [%rd0+4], %f10;
    st.global.f32 [%rd0+8], %f11;
    bra EXIT;
STORE_F32_CHW:
    mul.wide.s32 %rd0, %s6, 4;
    mul.wide.s32 %rd1, %s7, 4;
    add.u64 %rd2, %dst_ptr, %rd0;
    st.global.f32 [%rd2], %f9;
    add.u64 %rd2, %rd2, %rd1;
    st.global.f32 [%rd2], %f10;
    add.u64 %rd2, %rd2, %rd1;
    st.global.f32 [%rd2], %f11;
EXIT:
    ret;
}

// Fast GPU HWC uint8 -> HWC/CHW uint8/float32 transform for direct tensor callers.
.visible .entry transform_hwc_u8(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .s32 p_dst_w,
    .param .s32 p_dst_h,
    .param .u32 p_flags
)
{
    .reg .pred %p<6>;
    .reg .s32 %dx, %dy, %dst_w, %dst_h, %idx, %plane, %off3;
    .reg .u32 %flags, %is_chw, %dtype, %c0, %c1, %c2;
    .reg .f32 %f0, %f1, %f2, %f255;
    .reg .u64 %src_ptr, %dst_ptr, %rd0, %rd1, %rd2;

    mov.u32 %idx, %ctaid.x;
    mov.u32 %plane, %ntid.x;
    mov.u32 %off3, %tid.x;
    mad.lo.s32 %dx, %idx, %plane, %off3;

    mov.u32 %idx, %ctaid.y;
    mov.u32 %plane, %ntid.y;
    mov.u32 %off3, %tid.y;
    mad.lo.s32 %dy, %idx, %plane, %off3;

    ld.param.s32 %dst_w, [p_dst_w];
    ld.param.s32 %dst_h, [p_dst_h];
    setp.ge.s32 %p0, %dx, %dst_w;
    setp.ge.s32 %p1, %dy, %dst_h;
    or.pred %p0, %p0, %p1;
    @%p0 bra T_EXIT;

    ld.param.u64 %src_ptr, [p_src];
    ld.param.u64 %dst_ptr, [p_dst];
    ld.param.u32 %flags, [p_flags];

    shr.u32 %is_chw, %flags, 2;
    and.b32 %is_chw, %is_chw, 1;
    shr.u32 %dtype, %flags, 3;
    and.b32 %dtype, %dtype, 3;

    mad.lo.s32 %idx, %dy, %dst_w, %dx;
    mul.lo.s32 %plane, %dst_w, %dst_h;
    mul.lo.s32 %off3, %idx, 3;
    cvt.u64.s32 %rd0, %off3;
    add.u64 %rd0, %src_ptr, %rd0;
    ld.global.nc.u8 %c0, [%rd0+0];
    ld.global.nc.u8 %c1, [%rd0+1];
    ld.global.nc.u8 %c2, [%rd0+2];

    setp.eq.u32 %p2, %dtype, 0;
    @!%p2 bra T_FLOAT;
    setp.ne.u32 %p3, %is_chw, 0;
    @%p3 bra T_U8_CHW;
    cvt.u64.s32 %rd1, %off3;
    add.u64 %rd1, %dst_ptr, %rd1;
    st.global.u8 [%rd1+0], %c0;
    st.global.u8 [%rd1+1], %c1;
    st.global.u8 [%rd1+2], %c2;
    bra T_EXIT;
T_U8_CHW:
    cvt.u64.s32 %rd0, %idx;
    cvt.u64.s32 %rd1, %plane;
    add.u64 %rd2, %dst_ptr, %rd0;
    st.global.u8 [%rd2], %c0;
    add.u64 %rd2, %rd2, %rd1;
    st.global.u8 [%rd2], %c1;
    add.u64 %rd2, %rd2, %rd1;
    st.global.u8 [%rd2], %c2;
    bra T_EXIT;
T_FLOAT:
    cvt.rn.f32.u32 %f0, %c0;
    cvt.rn.f32.u32 %f1, %c1;
    cvt.rn.f32.u32 %f2, %c2;
    setp.eq.u32 %p4, %dtype, 1;
    @!%p4 bra T_STORE_F32;
    mov.f32 %f255, 0f437F0000;
    div.rn.f32 %f0, %f0, %f255;
    div.rn.f32 %f1, %f1, %f255;
    div.rn.f32 %f2, %f2, %f255;
T_STORE_F32:
    setp.ne.u32 %p5, %is_chw, 0;
    @%p5 bra T_F32_CHW;
    mul.wide.s32 %rd0, %off3, 4;
    add.u64 %rd0, %dst_ptr, %rd0;
    st.global.f32 [%rd0+0], %f0;
    st.global.f32 [%rd0+4], %f1;
    st.global.f32 [%rd0+8], %f2;
    bra T_EXIT;
T_F32_CHW:
    mul.wide.s32 %rd0, %idx, 4;
    mul.wide.s32 %rd1, %plane, 4;
    add.u64 %rd2, %dst_ptr, %rd0;
    st.global.f32 [%rd2], %f0;
    add.u64 %rd2, %rd2, %rd1;
    st.global.f32 [%rd2], %f1;
    add.u64 %rd2, %rd2, %rd1;
    st.global.f32 [%rd2], %f2;
T_EXIT:
    ret;
}
""",
    ]
    return "".join(parts).encode("ascii")


_PTX_SOURCE: bytes | None = None


def get_ptx_source() -> bytes:
    """Return cached PTX kernel source bytes."""
    global _PTX_SOURCE
    if _PTX_SOURCE is None:
        _PTX_SOURCE = _build_ptx_source()
    return _PTX_SOURCE


def _encode_format_flags(
    pixel_format: PixelFormatEnum,
    input_tensor: InputTensorEnum,
    input_dtype: InputDTypeEnum,
    do_resize: bool = False,
) -> int:
    """Encode preprocessing mode bits matching the PTX kernel flags layout."""
    if pixel_format == PixelFormatEnum.rgb:
        pix_id = 0
    elif pixel_format == PixelFormatEnum.bgr:
        pix_id = 1
    else:
        pix_id = 2

    is_chw = 1 if input_tensor == InputTensorEnum.nchw else 0

    if input_dtype == InputDTypeEnum.int:
        dt_id = 0
    elif input_dtype == InputDTypeEnum.float:
        dt_id = 1
    else:
        dt_id = 2

    resize_bit = 1 if do_resize else 0
    return pix_id | (is_chw << 2) | (dt_id << 3) | (resize_bit << 5)


def model_output_spec(
    model_config: ModelConfig,
) -> tuple[tuple[int, int, int, int], np.dtype[Any]]:
    """Return the post-transform (shape, numpy dtype) expected by a detector model."""
    h = model_config.height
    w = model_config.width
    if model_config.input_tensor == InputTensorEnum.nchw:
        shape = (1, 3, h, w)
    elif model_config.input_tensor == InputTensorEnum.hwnc:
        shape = (h, w, 1, 3)
    elif model_config.input_tensor == InputTensorEnum.hwcn:
        shape = (h, w, 3, 1)
    else:
        shape = (1, h, w, 3)

    if model_config.input_dtype in (
        InputDTypeEnum.float,
        InputDTypeEnum.float_denorm,
    ):
        dtype: np.dtype[Any] = np.dtype(np.float32)
    else:
        dtype = np.dtype(np.uint8)

    return shape, dtype


def set_yuv_preprocess_capability(
    scene: str, enabled: bool
) -> UntrackedSharedMemory | None:
    """Publish whether all detectors for a model scene accept direct YUV requests."""
    name = f"{_YUV_CAP_SHM_PREFIX}{scene}"
    try:
        shm = UntrackedSharedMemory(name=name, create=True, size=1)
    except FileExistsError:
        try:
            shm = UntrackedSharedMemory(name=name, create=False)
        except OSError:
            return None
    except OSError:
        return None

    if shm.buf is not None:
        shm.buf[0] = 1 if enabled else 0
    return shm


class YuvCapabilityReader:
    """Lightweight SHM reader letting CameraTracker query detector YUV offload."""

    def __init__(self, scene: str) -> None:
        self._name = f"{_YUV_CAP_SHM_PREFIX}{scene}"
        self._shm: UntrackedSharedMemory | None = None

    def is_enabled(self) -> bool:
        """Return True if the scene's detector has advertised YUV GPU offload."""
        if self._shm is None:
            try:
                self._shm = UntrackedSharedMemory(name=self._name, create=False)
            except FileNotFoundError:
                return False
            except OSError:
                return False
        buf = self._shm.buf
        return bool(buf[0]) if buf is not None else False

    def close(self) -> None:
        """Close the cached SHM mapping without unlinking it."""
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None


class CudaPreprocessor:
    """Fused GPU detector input preprocessor backed by libcuda.so.1 PTX kernels."""

    def __init__(
        self,
        device_id: int = 0,
        max_registered_shms: int = _DEFAULT_MAX_REGISTERED_SHMS,
    ) -> None:
        self.device_id = device_id
        self._max_registered_shms = max_registered_shms
        self._closed = False
        self._lib: ctypes.CDLL | None = None
        self._device = ctypes.c_int(0)
        self._ctx = ctypes.c_void_p(0)
        self._module = ctypes.c_void_p(0)
        self._fn_yuv = ctypes.c_void_p(0)
        self._fn_hwc = ctypes.c_void_p(0)
        self._stream = ctypes.c_void_p(0)

        # Device staging buffer used when host registration is unavailable
        self._staging_dev = ctypes.c_uint64(0)
        self._staging_size = 0

        # Output device buffer used only by preprocess_yuv_to_host helper
        self._host_out_dev = ctypes.c_uint64(0)
        self._host_out_size = 0

        # Insertion-ordered cache: key -> (host_ptr, nbytes, dev_ptr)
        self._registered: dict[str, tuple[int, int, int]] = {}
        self._register_supported = True

        # 1-entry cache for hot-path ModelConfig flags and dimensions
        self._cached_model_cfg: ModelConfig | None = None
        self._cached_model_meta: tuple[int, int, int] = (0, 0, 0)

        # Bound helpers for minimum Python call overhead on hot path
        self._pack_yuv = _YUV_PARAM_STRUCT.pack_into
        self._pack_hwc = _HWC_PARAM_STRUCT.pack_into
        self._addressof = ctypes.addressof
        self._from_buffer: Any = ctypes.c_ubyte.from_buffer

        # Pre-allocated launch parameter buffers for zero-allocation launches
        self._yuv_pbuf = (ctypes.c_char * _YUV_PARAM_STRUCT.size)()
        self._yuv_psize = ctypes.c_size_t(_YUV_PARAM_STRUCT.size)
        self._yuv_extra = (ctypes.c_void_p * 5)(
            ctypes.c_void_p(_CU_LAUNCH_PARAM_BUFFER_POINTER),
            ctypes.cast(self._yuv_pbuf, ctypes.c_void_p),
            ctypes.c_void_p(_CU_LAUNCH_PARAM_BUFFER_SIZE),
            ctypes.addressof(self._yuv_psize),
            ctypes.c_void_p(_CU_LAUNCH_PARAM_END),
        )
        self._yuv_extra_ptr = ctypes.addressof(self._yuv_extra)

        self._hwc_pbuf = (ctypes.c_char * _HWC_PARAM_STRUCT.size)()
        self._hwc_psize = ctypes.c_size_t(_HWC_PARAM_STRUCT.size)
        self._hwc_extra = (ctypes.c_void_p * 5)(
            ctypes.c_void_p(_CU_LAUNCH_PARAM_BUFFER_POINTER),
            ctypes.cast(self._hwc_pbuf, ctypes.c_void_p),
            ctypes.c_void_p(_CU_LAUNCH_PARAM_BUFFER_SIZE),
            ctypes.addressof(self._hwc_psize),
            ctypes.c_void_p(_CU_LAUNCH_PARAM_END),
        )
        self._hwc_extra_ptr = ctypes.addressof(self._hwc_extra)

        self._init_cuda()

    def _init_cuda(self) -> None:
        lib = ctypes.CDLL("libcuda.so.1")
        self._lib = lib

        # Bind argtypes/restype for fast ctypes dispatch and 64-bit pointer safety
        lib.cuInit.argtypes = [ctypes.c_uint]
        lib.cuInit.restype = ctypes.c_int

        lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        lib.cuDeviceGet.restype = ctypes.c_int

        lib.cuDevicePrimaryCtxRetain.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
        ]
        lib.cuDevicePrimaryCtxRetain.restype = ctypes.c_int

        lib.cuDevicePrimaryCtxRelease_v2.argtypes = [ctypes.c_int]
        lib.cuDevicePrimaryCtxRelease_v2.restype = ctypes.c_int

        lib.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        lib.cuCtxSetCurrent.restype = ctypes.c_int

        lib.cuModuleLoadDataEx.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.cuModuleLoadDataEx.restype = ctypes.c_int

        lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
        lib.cuModuleUnload.restype = ctypes.c_int

        lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        lib.cuModuleGetFunction.restype = ctypes.c_int

        lib.cuStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        lib.cuStreamCreate.restype = ctypes.c_int

        lib.cuStreamDestroy_v2.argtypes = [ctypes.c_void_p]
        lib.cuStreamDestroy_v2.restype = ctypes.c_int

        lib.cuStreamSynchronize.argtypes = [ctypes.c_void_p]
        lib.cuStreamSynchronize.restype = ctypes.c_int

        lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        lib.cuMemAlloc_v2.restype = ctypes.c_int

        lib.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        lib.cuMemFree_v2.restype = ctypes.c_int

        lib.cuMemsetD8Async.argtypes = [
            ctypes.c_uint64,
            ctypes.c_ubyte,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        lib.cuMemsetD8Async.restype = ctypes.c_int

        lib.cuMemcpyHtoDAsync_v2.argtypes = [
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        lib.cuMemcpyHtoDAsync_v2.restype = ctypes.c_int

        lib.cuMemcpyDtoHAsync_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        lib.cuMemcpyDtoHAsync_v2.restype = ctypes.c_int

        lib.cuMemHostRegister_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint,
        ]
        lib.cuMemHostRegister_v2.restype = ctypes.c_int

        lib.cuMemHostUnregister.argtypes = [ctypes.c_void_p]
        lib.cuMemHostUnregister.restype = ctypes.c_int

        lib.cuMemHostGetDevicePointer_v2.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        lib.cuMemHostGetDevicePointer_v2.restype = ctypes.c_int

        lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.cuLaunchKernel.restype = ctypes.c_int

        # Cache bound functions for hot path
        self._cuLaunchKernel = lib.cuLaunchKernel
        self._cuMemcpyHtoDAsync = lib.cuMemcpyHtoDAsync_v2
        self._cuMemcpyDtoHAsync = lib.cuMemcpyDtoHAsync_v2
        self._cuMemsetD8Async = lib.cuMemsetD8Async
        self._cuStreamSynchronize = lib.cuStreamSynchronize
        self._cuMemHostRegister = lib.cuMemHostRegister_v2
        self._cuMemHostUnregister = lib.cuMemHostUnregister
        self._cuMemHostGetDevicePointer = lib.cuMemHostGetDevicePointer_v2
        self._cuMemAlloc = lib.cuMemAlloc_v2
        self._cuMemFree = lib.cuMemFree_v2

        self._check(lib.cuInit(0), "cuInit")
        self._check(
            lib.cuDeviceGet(ctypes.byref(self._device), self.device_id),
            "cuDeviceGet",
        )
        self._check(
            lib.cuDevicePrimaryCtxRetain(ctypes.byref(self._ctx), self._device),
            "cuDevicePrimaryCtxRetain",
        )
        self._check(lib.cuCtxSetCurrent(self._ctx), "cuCtxSetCurrent")

        ptx = get_ptx_source()
        log_buf = ctypes.create_string_buffer(8192)
        opts = (ctypes.c_int * 2)(
            _CU_JIT_ERROR_LOG_BUFFER,
            _CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        )
        opt_vals = (ctypes.c_void_p * 2)(
            ctypes.cast(log_buf, ctypes.c_void_p),
            ctypes.c_void_p(len(log_buf)),
        )
        err = lib.cuModuleLoadDataEx(ctypes.byref(self._module), ptx, 2, opts, opt_vals)
        if err != _CUDA_SUCCESS:
            jit_log = log_buf.value.decode("utf-8", errors="replace")
            raise RuntimeError(f"cuModuleLoadDataEx failed (err={err}): {jit_log}")

        self._check(
            lib.cuModuleGetFunction(
                ctypes.byref(self._fn_yuv), self._module, b"preprocess_yuv"
            ),
            "cuModuleGetFunction(preprocess_yuv)",
        )
        self._check(
            lib.cuModuleGetFunction(
                ctypes.byref(self._fn_hwc), self._module, b"transform_hwc_u8"
            ),
            "cuModuleGetFunction(transform_hwc_u8)",
        )
        self._check(
            lib.cuStreamCreate(ctypes.byref(self._stream), 0),
            "cuStreamCreate",
        )

    @staticmethod
    def _check(err: int, op: str) -> None:
        if err != _CUDA_SUCCESS:
            raise RuntimeError(f"CUDA driver call {op} failed with error {err}")

    @property
    def stream_handle(self) -> int:
        """Return raw CUstream handle as integer for ORT user_compute_stream."""
        return int(self._stream.value or 0)

    def zero_device_buffer(self, dev_ptr: int, nbytes: int) -> None:
        """Asynchronously zero-initialize a GPU buffer on the compute stream."""
        self._check(
            self._cuMemsetD8Async(dev_ptr, 0, nbytes, self._stream),
            "cuMemsetD8Async",
        )

    def _ensure_staging(self, nbytes: int) -> int:
        if self._staging_size < nbytes:
            if self._staging_dev.value:
                self._cuMemFree(self._staging_dev)
                self._staging_dev.value = 0
                self._staging_size = 0
            self._check(
                self._cuMemAlloc(ctypes.byref(self._staging_dev), nbytes),
                "cuMemAlloc(staging)",
            )
            self._staging_size = nbytes
        return int(self._staging_dev.value)

    def _ensure_host_out(self, nbytes: int) -> int:
        if self._host_out_size < nbytes:
            if self._host_out_dev.value:
                self._cuMemFree(self._host_out_dev)
                self._host_out_dev.value = 0
                self._host_out_size = 0
            self._check(
                self._cuMemAlloc(ctypes.byref(self._host_out_dev), nbytes),
                "cuMemAlloc(host_out)",
            )
            self._host_out_size = nbytes
        return int(self._host_out_dev.value)

    def _get_model_meta(self, model_config: ModelConfig) -> tuple[int, int, int]:
        """Return cached (dst_w, dst_h, base_flags) for a ModelConfig."""
        if model_config is self._cached_model_cfg:
            return self._cached_model_meta
        meta = (
            model_config.width,
            model_config.height,
            _encode_format_flags(
                model_config.input_pixel_format,
                model_config.input_tensor,
                model_config.input_dtype,
                do_resize=False,
            ),
        )
        self._cached_model_cfg = model_config
        self._cached_model_meta = meta
        return meta

    def _resolve_device_src(self, arr: np.ndarray, shm_key: str | None) -> int:
        """Return a GPU-readable device pointer for a contiguous host array.

        When shm_key is given and host registration succeeds, pins the SHM
        mapping once for zero-copy GPU access. Otherwise copies asynchronously
        into a reusable VRAM staging buffer.
        """
        try:
            host_ptr = self._addressof(self._from_buffer(arr))
        except (TypeError, ValueError):
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            host_ptr = arr.ctypes.data
        nbytes = arr.nbytes

        if shm_key is not None and self._register_supported:
            cached = self._registered.get(shm_key)
            if cached is not None:
                if cached[0] == host_ptr and cached[1] == nbytes:
                    return cached[2]
                # Mapping address or size changed; unregister stale entry first
                self._cuMemHostUnregister(cached[0])
                del self._registered[shm_key]

            while len(self._registered) >= self._max_registered_shms:
                oldest_key = next(iter(self._registered))
                ev_host, _, _ = self._registered.pop(oldest_key)
                self._cuMemHostUnregister(ev_host)

            err = self._cuMemHostRegister(
                host_ptr,
                nbytes,
                _CU_MEMHOSTREGISTER_PORTABLE | _CU_MEMHOSTREGISTER_DEVICEMAP,
            )
            if err == _CUDA_SUCCESS:
                dev_ptr = ctypes.c_uint64(0)
                err_dp = self._cuMemHostGetDevicePointer(
                    ctypes.byref(dev_ptr), host_ptr, 0
                )
                if err_dp == _CUDA_SUCCESS:
                    d_val = int(dev_ptr.value)
                    self._registered[shm_key] = (host_ptr, nbytes, d_val)
                    return d_val
                self._cuMemHostUnregister(host_ptr)
            else:
                logger.debug(
                    "cuMemHostRegister failed for %s (err=%s), using VRAM staging",
                    shm_key,
                    err,
                )
                if len(self._registered) == 0:
                    self._register_supported = False

        staging_ptr = self._ensure_staging(nbytes)
        err = self._cuMemcpyHtoDAsync(staging_ptr, host_ptr, nbytes, self._stream)
        if err != _CUDA_SUCCESS:
            self._check(err, "cuMemcpyHtoDAsync")
        return staging_ptr

    def unregister_shm(self, shm_key: str) -> None:
        """Unregister a pinned SHM mapping before the underlying mmap is closed."""
        entry = self._registered.pop(shm_key, None)
        if entry is not None and not self._closed:
            self._cuMemHostUnregister(entry[0])

    def preprocess_yuv_to_device(
        self,
        frame: np.ndarray,
        region: tuple[int, int, int, int] | list[int],
        dst_dev_ptr: int,
        model_config: ModelConfig,
        shm_key: str | None = None,
    ) -> None:
        """Launch fused YUV preprocessing kernel writing directly to dst_dev_ptr.

        Runs asynchronously on self.stream with zero host synchronization.
        """
        frame_h = (frame.shape[0] // 3) * 2
        frame_w = frame.shape[1]
        r0, r1, r2, r3 = region
        dst_w, dst_h, base_flags = self._get_model_meta(model_config)

        size = ((r3 - r1) >> 2) << 2
        if size <= 0:
            raise ValueError(f"Invalid detection region {region} yielding size {size}")

        if size != dst_w or size != dst_h:
            scale_x = 1.0 / (dst_w / size)
            scale_y = 1.0 / (dst_h / size)
            flags = base_flags | 32
        else:
            scale_x = 1.0
            scale_y = 1.0
            flags = base_flags

        src_dev_ptr = self._resolve_device_src(frame, shm_key)
        self._pack_yuv(
            self._yuv_pbuf,
            0,
            src_dev_ptr,
            dst_dev_ptr,
            scale_x,
            scale_y,
            frame_w,
            frame_h,
            r0,
            r1,
            r2,
            r3,
            dst_w,
            dst_h,
            flags,
        )

        err = self._cuLaunchKernel(
            self._fn_yuv,
            (dst_w + 15) >> 4,
            (dst_h + 15) >> 4,
            1,
            16,
            16,
            1,
            0,
            self._stream,
            None,
            self._yuv_extra_ptr,
        )
        if err != _CUDA_SUCCESS:
            self._check(err, "cuLaunchKernel(preprocess_yuv)")

    def preprocess_hwc_u8_to_device(
        self,
        tensor_u8: np.ndarray,
        dst_dev_ptr: int,
        model_config: ModelConfig,
        shm_key: str | None = None,
    ) -> None:
        """Transform a (1, H, W, 3) uint8 NHWC array directly into dst_dev_ptr."""
        dst_w, dst_h, flags = self._get_model_meta(model_config)
        src_dev_ptr = self._resolve_device_src(tensor_u8, shm_key)
        self._pack_hwc(
            self._hwc_pbuf,
            0,
            src_dev_ptr,
            dst_dev_ptr,
            dst_w,
            dst_h,
            flags,
        )

        err = self._cuLaunchKernel(
            self._fn_hwc,
            (dst_w + 15) >> 4,
            (dst_h + 15) >> 4,
            1,
            16,
            16,
            1,
            0,
            self._stream,
            None,
            self._hwc_extra_ptr,
        )
        if err != _CUDA_SUCCESS:
            self._check(err, "cuLaunchKernel(transform_hwc_u8)")

    def preprocess_yuv_to_host(
        self,
        frame: np.ndarray,
        region: tuple[int, int, int, int] | list[int],
        model_config: ModelConfig,
        shm_key: str | None = None,
    ) -> np.ndarray:
        """Run GPU YUV preprocessing and copy the resulting tensor back to host."""
        shape, dtype = model_output_spec(model_config)
        out = np.empty(shape, dtype=dtype)
        dst_dev_ptr = self._ensure_host_out(out.nbytes)
        self.preprocess_yuv_to_device(
            frame, region, dst_dev_ptr, model_config, shm_key=shm_key
        )
        self._check(
            self._cuMemcpyDtoHAsync(
                out.ctypes.data, dst_dev_ptr, out.nbytes, self._stream
            ),
            "cuMemcpyDtoHAsync",
        )
        self._check(self._cuStreamSynchronize(self._stream), "cuStreamSynchronize")
        return out

    def synchronize(self) -> None:
        """Wait for queued preprocessing operations on the compute stream."""
        self._check(self._cuStreamSynchronize(self._stream), "cuStreamSynchronize")

    def close(self) -> None:
        """Release all CUDA resources owned by this preprocessor."""
        if self._closed:
            return
        self._closed = True
        lib = self._lib
        if lib is None:
            return

        for _, (host_ptr, _, _) in list(self._registered.items()):
            try:
                self._cuMemHostUnregister(host_ptr)
            except Exception:
                pass
        self._registered.clear()

        if self._staging_dev.value:
            self._cuMemFree(self._staging_dev)
            self._staging_dev.value = 0
            self._staging_size = 0

        if self._host_out_dev.value:
            self._cuMemFree(self._host_out_dev)
            self._host_out_dev.value = 0
            self._host_out_size = 0

        if self._stream.value:
            lib.cuStreamDestroy_v2(self._stream)
            self._stream.value = 0

        if self._module.value:
            lib.cuModuleUnload(self._module)
            self._module.value = 0

        if self._ctx.value:
            lib.cuDevicePrimaryCtxRelease_v2(self._device)
            self._ctx.value = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def create_cuda_preprocessor(device_id: int = 0) -> CudaPreprocessor | None:
    """Create a CudaPreprocessor if enabled and supported by the host CUDA driver."""
    if not is_cuda_preprocess_enabled():
        return None

    try:
        preprocessor = CudaPreprocessor(device_id=device_id)
    except (OSError, RuntimeError) as err:
        logger.debug(
            "CUDA detector preprocessing unavailable on device %s: %s",
            device_id,
            err,
        )
        return None

    logger.info("Enabled CUDA PTX detector preprocessing on device %s", device_id)
    return preprocessor
