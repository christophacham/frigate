#!/usr/bin/env python3
"""Prune unneeded GPU architectures from NVIDIA ELF .nv_fatbin sections.

CUDA shared libraries (libcublasLt, libcublas, libcudnn_*, and ONNX Runtime's
CUDA provider) embed compiled SASS cubins for 10+ GPU architectures plus PTX
inside `.nv_fatbin`. For a targeted consumer GPU set, 80-95% of `.nv_fatbin`
is unreachable dead code.

This script compacts every fatbin container in `.nv_fatbin` to keep only the
compatible cubins (or PTX fallback) for the requested SM architectures, updates
`.rela.dyn` R_X86_64_RELATIVE entries and `.nvFatBinSegment` pointers to the
compacted offsets, and removes the unused page-aligned tail of `.nv_fatbin` by
splitting its enclosing PT_LOAD segment while preserving every virtual address
outside `.nv_fatbin`.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path

FATBIN_MAGIC = 0xBA55ED50
R_X86_64_RELATIVE = 8
PT_LOAD = 1
PT_PHDR = 6
PF_R = 4


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def _align_down(value: int, alignment: int) -> int:
    return value & ~(alignment - 1)


def select_fatbin_entries(
    entries: list[tuple[int, int, bytes]],
    target_archs: list[int],
    keep_ptx: bool = False,
) -> list[bytes]:
    """Select fatbin entries needed for target_archs.

    CUDA binary compatibility: SASS ELF (kind=2) for sm_XY executes natively on
    sm_XZ when X == X and Y <= Z. PTX (kind=1) for compute_XY JIT-compiles on
    any GPU with compute capability >= XY.
    """
    keep_indices: set[int] = set()

    if keep_ptx:
        for idx, (kind, _arch, _raw) in enumerate(entries):
            if kind == 1:
                keep_indices.add(idx)

    for target in target_archs:
        best_elf_arch = -1
        for kind, arch, _raw in entries:
            if kind == 2 and (arch // 10) == (target // 10) and arch <= target:
                if arch > best_elf_arch:
                    best_elf_arch = arch

        if best_elf_arch >= 0:
            for idx, (kind, arch, _raw) in enumerate(entries):
                if kind == 2 and arch == best_elf_arch:
                    keep_indices.add(idx)
            continue

        # No compatible ELF SASS in this container; fall back to highest PTX <= target.
        best_ptx_arch = -1
        for kind, arch, _raw in entries:
            if kind == 1 and arch <= target:
                if arch > best_ptx_arch:
                    best_ptx_arch = arch

        if best_ptx_arch >= 0:
            for idx, (kind, arch, _raw) in enumerate(entries):
                if kind == 1 and arch == best_ptx_arch:
                    keep_indices.add(idx)

    return [entries[i][2] for i in sorted(keep_indices)]


def prune_elf_fatbin(
    path: Path,
    target_archs: list[int],
    keep_ptx: bool = False,
) -> tuple[int, int]:
    """Compact `.nv_fatbin` in an ELF64 x86_64 shared library in place.

    Returns:
        Tuple of (original_size_bytes, new_size_bytes).
    """
    orig_size = path.stat().st_size
    data = bytearray(path.read_bytes())

    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError(f"{path} is not a 64-bit little-endian ELF file")

    e_phoff, e_shoff = struct.unpack_from("<QQ", data, 32)
    e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(
        "<HHHHH", data, 54
    )

    phdrs = [
        list(struct.unpack_from("<IIQQQQQQ", data, e_phoff + i * e_phentsize))
        for i in range(e_phnum)
    ]
    shdrs = [
        list(struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize))
        for i in range(e_shnum)
    ]

    str_sh = shdrs[e_shstrndx]
    strtab = bytes(data[str_sh[4] : str_sh[4] + str_sh[5]])
    sec_by_name: dict[str, tuple[int, list[int]]] = {}
    for idx, shdr in enumerate(shdrs):
        end = strtab.find(b"\x00", shdr[0])
        name = strtab[shdr[0] : end].decode("ascii", "ignore")
        sec_by_name[name] = (idx, shdr)

    if ".nv_fatbin" not in sec_by_name or ".rela.dyn" not in sec_by_name:
        return orig_size, orig_size

    fb_idx, fb_shdr = sec_by_name[".nv_fatbin"]
    fb_va, fb_off, fb_sz = fb_shdr[3], fb_shdr[4], fb_shdr[5]
    fb_end_va = fb_va + fb_sz

    _rela_idx, rela_shdr = sec_by_name[".rela.dyn"]
    r_off, r_sz, r_ent = rela_shdr[4], rela_shdr[5], rela_shdr[9] or 24

    relocs: list[tuple[int, int, int]] = []
    target_set: set[int] = set()
    for off in range(r_off, r_off + r_sz, r_ent):
        r_offset, r_info, r_addend = struct.unpack_from("<QQq", data, off)
        r_type = r_info & 0xFFFFFFFF
        if fb_va <= r_addend < fb_end_va:
            if r_type != R_X86_64_RELATIVE:
                raise RuntimeError(
                    f"{path}: unexpected relocation type {r_type} into .nv_fatbin"
                )
            relocs.append((off, r_offset, r_addend))
            target_set.add(r_addend)

    if not target_set:
        return orig_size, orig_size

    va_map: dict[int, int] = {}
    new_fb = bytearray()

    for old_va in sorted(target_set):
        c_off = fb_off + (old_va - fb_va)
        magic, version, hdr_sz, fb_payload_sz = struct.unpack_from("<IHHQ", data, c_off)
        if magic != FATBIN_MAGIC or version != 1 or hdr_sz != 16:
            raise RuntimeError(
                f"{path}: invalid fatbin container header at VA 0x{old_va:x}"
            )

        epos = c_off + 16
        cend = c_off + 16 + fb_payload_sz
        entries: list[tuple[int, int, bytes]] = []
        while epos + 16 <= cend:
            kind, _unk, ehdr_sz, payload_sz = struct.unpack_from("<HHIQ", data, epos)
            if ehdr_sz < 16 or epos + ehdr_sz + payload_sz > cend:
                raise RuntimeError(
                    f"{path}: malformed fatbin entry inside container at VA 0x{old_va:x}"
                )
            arch = struct.unpack_from("<I", data, epos + 28)[0] if ehdr_sz >= 32 else 0
            entries.append(
                (kind, arch, bytes(data[epos : epos + ehdr_sz + payload_sz]))
            )
            epos += ehdr_sz + payload_sz

        kept = select_fatbin_entries(entries, target_archs, keep_ptx=keep_ptx)
        while len(new_fb) % 8 != 0:
            new_fb.append(0)

        va_map[old_va] = fb_va + len(new_fb)
        payload = b"".join(kept)
        new_fb += struct.pack("<IHHQ", FATBIN_MAGIC, 1, 16, len(payload))
        new_fb += payload

    new_fb_len = len(new_fb)

    load_idx = None
    for idx, phdr in enumerate(phdrs):
        if (
            phdr[0] == PT_LOAD
            and phdr[2] <= fb_off
            and (phdr[2] + phdr[5]) >= (fb_off + fb_sz)
        ):
            load_idx = idx
            break
    if load_idx is None:
        raise RuntimeError(f"{path}: no PT_LOAD segment encloses .nv_fatbin")

    load_seg = phdrs[load_idx]
    p_align = max(load_seg[7], 0x1000)

    # Align the removed hole size to p_align so every subsequent segment keeps
    # p_offset % p_align == p_vaddr % p_align with identical virtual addresses.
    hole_start_off = _align_up(fb_off + new_fb_len, 0x1000)
    max_hole_end = _align_down(fb_off + fb_sz, 0x1000)
    hole_size = _align_down(max_hole_end - hole_start_off, p_align)
    if hole_size <= 0:
        return orig_size, orig_size
    hole_end_off = hole_start_off + hole_size

    for phdr in phdrs:
        if phdr[0] != PT_LOAD and phdr[5] > 0:
            p_start, p_end = phdr[2], phdr[2] + phdr[5]
            if not (p_end <= hole_start_off or p_start >= hole_end_off):
                raise RuntimeError(
                    f"{path}: non-LOAD segment type {phdr[0]} overlaps fatbin hole"
                )

    data[fb_off : fb_off + new_fb_len] = new_fb
    data[fb_off + new_fb_len : hole_start_off] = b"\x00" * (
        hole_start_off - (fb_off + new_fb_len)
    )

    fbs_va, fbs_off, fbs_sz = (0, 0, 0)
    if ".nvFatBinSegment" in sec_by_name:
        fbs = sec_by_name[".nvFatBinSegment"][1]
        fbs_va, fbs_off, fbs_sz = fbs[3], fbs[4], fbs[5]

    for rela_off, r_offset, old_va in relocs:
        new_va = va_map[old_va]
        struct.pack_into("<q", data, rela_off + 16, new_va)
        if fbs_va <= r_offset < fbs_va + fbs_sz:
            fo = fbs_off + (r_offset - fbs_va)
            if struct.unpack_from("<Q", data, fo)[0] == old_va:
                struct.pack_into("<Q", data, fo, new_va)

    for sym_sec_name in (".dynsym", ".symtab"):
        if sym_sec_name in sec_by_name:
            sym_shdr = sec_by_name[sym_sec_name][1]
            for off in range(sym_shdr[4], sym_shdr[4] + sym_shdr[5], 24):
                st_val = struct.unpack_from("<Q", data, off + 8)[0]
                if st_val in va_map:
                    struct.pack_into("<Q", data, off + 8, va_map[st_val])

    # Remove the dead tail bytes from the ELF image.
    out = bytearray(data[:hole_start_off])
    out += data[hole_end_off:]

    # Split the enclosing PT_LOAD segment around the removed hole.
    _l_type, l_flags, l_off, l_vaddr, l_paddr, l_filesz, l_memsz, l_align = load_seg
    l1_sz = hole_start_off - l_off
    seg_before = [PT_LOAD, l_flags, l_off, l_vaddr, l_paddr, l1_sz, l1_sz, l_align]
    l2_delta = hole_end_off - l_off
    seg_after = [
        PT_LOAD,
        l_flags,
        hole_start_off,
        l_vaddr + l2_delta,
        l_paddr + l2_delta,
        l_filesz - l2_delta,
        l_memsz - l2_delta,
        l_align,
    ]

    new_phdrs: list[list[int]] = []
    for idx, phdr in enumerate(phdrs):
        if idx == load_idx:
            new_phdrs.append(seg_before)
            if seg_after[6] > 0:
                new_phdrs.append(seg_after)
        else:
            updated = list(phdr)
            if updated[2] >= hole_end_off:
                updated[2] -= hole_size
            new_phdrs.append(updated)

    new_shoff = e_shoff - hole_size if e_shoff >= hole_end_off else e_shoff
    for idx, shdr in enumerate(shdrs):
        if idx == fb_idx:
            shdr[5] = new_fb_len
        elif shdr[4] >= hole_end_off:
            shdr[4] -= hole_size
        struct.pack_into("<IIQQQQIIQQ", out, new_shoff + idx * e_shentsize, *shdr)

    # Append the extended program header table inside a 4 KiB read-only PT_LOAD
    # page at the end of the file so existing headers never need to shift.
    max_va = max(p[3] + p[6] for p in new_phdrs if p[0] == PT_LOAD)
    ph_load_va = _align_up(max_va, 0x200000)
    out += b"\x00" * (_align_up(len(out), 0x1000) - len(out))
    new_phoff = len(out)

    ph_table_sz = (len(new_phdrs) + 1) * e_phentsize
    ph_load_sz = _align_up(ph_table_sz, 0x1000)
    new_phdrs.append(
        [
            PT_LOAD,
            PF_R,
            new_phoff,
            ph_load_va,
            ph_load_va,
            ph_load_sz,
            ph_load_sz,
            0x1000,
        ]
    )

    for phdr in new_phdrs:
        if phdr[0] == PT_PHDR:
            phdr[2] = new_phoff
            phdr[3] = ph_load_va
            phdr[4] = ph_load_va
            phdr[5] = ph_table_sz
            phdr[6] = ph_table_sz

    ph_bytes = b"".join(struct.pack("<IIQQQQQQ", *p) for p in new_phdrs)
    out += ph_bytes + b"\x00" * (ph_load_sz - len(ph_bytes))

    struct.pack_into("<QQ", out, 32, new_phoff, new_shoff)
    struct.pack_into("<H", out, 56, len(new_phdrs))

    tmp_path = path.with_suffix(path.suffix + ".pruned")
    tmp_path.write_bytes(out)
    os.chmod(tmp_path, path.stat().st_mode)
    os.replace(tmp_path, path)
    return orig_size, len(out)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Compact NVIDIA .nv_fatbin sections in ELF64 shared libraries."
    )
    parser.add_argument(
        "--archs",
        required=True,
        help="Comma-separated SM architecture integers to keep (e.g. 75 or 75,86,89).",
    )
    parser.add_argument(
        "--keep-ptx",
        action="store_true",
        help="Also retain PTX entries for forward compatibility on future GPUs.",
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="Paths to ELF64 shared libraries to prune in place.",
    )
    args = parser.parse_args(argv)
    target_archs = [int(a.strip()) for a in args.archs.split(",") if a.strip()]
    if not target_archs:
        raise SystemExit("At least one target SM architecture must be provided")

    total_before = 0
    total_after = 0
    for raw_path in args.files:
        path = Path(raw_path)
        if not path.is_file() or path.is_symlink():
            continue
        before, after = prune_elf_fatbin(path, target_archs, keep_ptx=args.keep_ptx)
        total_before += before
        total_after += after
        print(
            f"pruned {path.name}: "
            f"{before / 1048576:.1f} MB -> {after / 1048576:.1f} MB "
            f"(-{(before - after) / 1048576:.1f} MB)"
        )

    print(
        f"fatbin prune total (archs={args.archs}): "
        f"{total_before / 1048576:.1f} MB -> {total_after / 1048576:.1f} MB "
        f"(-{(total_before - total_after) / 1048576:.1f} MB)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
