#!/usr/bin/env python3
"""Bytes per returned position under each DPU output encoding, measured on exported DPU inputs (pim/export_dpu.c).

For every query on a DPU, look it up exactly as the SEED kernel does (Fibonacci-hashed linear probing, mid_occ cutoff)
and count the bytes its kept position list takes as
  raw    8 B per position (u64: ref_id << 32 | pos << 1 | strand)
  pack5  5 B per position (ref_id < 256, so the low 40 bits are lossless)
  varint delta from the previous position in the list (lists are sorted), LEB128; first value absolute
  split5 per list: u32 low words, then one high byte each, padded to 4 B (kernel mode 3)
Headers (one per lookup) are excluded; the model accounts for them separately.
Usage: position_bytes.py <seed_inputs dir> [out.csv]
"""
import os, sys
import numpy as np


def leb_bytes(v):
    n = np.ones(len(v), dtype=np.int64); x = v >> np.uint64(7)
    while (x > 0).any():
        n += (x > 0); x = x >> np.uint64(7)
    return n


def one(D):
    nq, ns, npos, mo = map(int, open(f"{D}/meta.txt").read().split())
    tbl = np.fromfile(f"{D}/table.bin", dtype="<u8").reshape(-1, 2)
    pos = np.fromfile(f"{D}/pos.bin", dtype="<u8"); qry = np.fromfile(f"{D}/qry.bin", dtype="<u8")
    shift, mask, EMPTY = 32 - int(np.log2(ns)), ns - 1, 2**64 - 1
    keys, vals = tbl[:, 0].tolist(), tbl[:, 1].tolist()
    firsts, gaps, hits, split5 = [], [], 0, 0
    for x in qry.tolist():
        h = (((x >> 14) & 0xFFFFFFFF) * 0x9E3779B1 & 0xFFFFFFFF) >> shift
        cnt = 0
        while keys[h] != EMPTY:
            if keys[h] >> 1 == x:
                single = keys[h] & 1; v = vals[h]; cnt = 1 if single else v & 0xFFFFFFFF
                break
            h = (h + 1) & mask
        if cnt == 0 or cnt > mo:
            continue
        hits += cnt
        split5 += 4 * cnt + (cnt + 3) // 4 * 4
        if single:
            firsts.append(v); continue
        lst = pos[(v >> 32):(v >> 32) + cnt]
        firsts.append(int(lst[0]))
        if cnt > 1:
            gaps.append(np.diff(lst))   # sorted lists -> non-negative uint64 deltas
    g = np.concatenate(gaps) if gaps else np.zeros(0, dtype=np.uint64)
    varint = leb_bytes(np.array(firsts, dtype=np.uint64)).sum() + leb_bytes(g).sum()
    return dict(hits=hits, lists=len(firsts), raw=8.0, pack5=5.0, split5=split5 / max(hits, 1), varint=varint / max(hits, 1),
                median_gap=float(np.median(g)) if len(g) else 0.0, frac_gap_lt_2_16=float((g < 2**16).mean()) if len(g) else 0.0)


if __name__ == "__main__":
    root = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "position_bytes.csv"
    rows = []
    for p in sorted(os.listdir(root)):
        if not os.path.isdir(f"{root}/{p}"):
            continue
        for d in sorted(os.listdir(f"{root}/{p}")):
            if d.startswith("dpu") and os.path.exists(f"{root}/{p}/{d}/meta.txt"):
                r = one(f"{root}/{p}/{d}"); r.update(preset=p, dpu=int(d[3:])); rows.append(r)
                print(f"{p:9s} {d:8s} hits={r['hits']:8d} split5={r['split5']:.2f} varint={r['varint']:.2f} B/pos  median gap={r['median_gap']:.3g}", flush=True)
    cols = ["preset", "dpu", "hits", "lists", "raw", "pack5", "split5", "varint", "median_gap", "frac_gap_lt_2_16"]
    with open(out, "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in cols) + "\n")
