# -*- coding: UTF-8 -*-
"""Theoretical KV-cache accounting for the ReChorus CollectiveKV adaptation.

All numbers are per layer, per sequence position, excluding the globally shared
pool (stored once per layer, independent of the number of users).  The paper's
CR is compressed cache size / original cache size.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def accounting(d_model=64, n_heads=1, user_kv_dim=1, pool_size=1024,
               share_k=True, share_v=True) -> dict:
    head_dim = d_model // n_heads
    global_head_dim = head_dim - user_kv_dim
    index_bits = math.ceil(math.log2(pool_size))
    original_bits = 2 * d_model * 32  # K and V, fp32
    compressed_bits = 0
    compressed_bits_u16 = 0
    for shared in (share_k, share_v):
        if shared:
            compressed_bits += n_heads * user_kv_dim * 32 + index_bits
            compressed_bits_u16 += n_heads * user_kv_dim * 32 + 16
        else:
            compressed_bits += d_model * 32
            compressed_bits_u16 += d_model * 32
    # Each shared K/V head owns one m x d_g pool; heads are independent rows.
    pool_bits = 0
    for shared in (share_k, share_v):
        if shared:
            pool_bits += pool_size * n_heads * global_head_dim * 32
    return {
        "d_model": d_model, "n_heads": n_heads, "head_dim": head_dim,
        "user_kv_dim_per_head": user_kv_dim, "global_dim_per_head": global_head_dim,
        "user_fraction_of_head": user_kv_dim / head_dim,
        "pool_size": pool_size, "index_bits": index_bits,
        "share_k": share_k, "share_v": share_v,
        "original_bits_per_token": original_bits,
        "compressed_bits_per_token": compressed_bits,
        "compressed_bits_per_token_uint16_index": compressed_bits_u16,
        "compression_rate_bitpacked": compressed_bits / original_bits,
        "compression_rate_uint16": compressed_bits_u16 / original_bits,
        "global_pool_KiB_per_layer": pool_bits / 8 / 1024,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/cache_accounting.json")
    args = ap.parse_args()
    variants = {
        "main_pool1024": accounting(pool_size=1024),
        "pool256": accounting(pool_size=256),
        "pool512": accounting(pool_size=512),
        "pool4096": accounting(pool_size=4096),
        "pool10000_paper": accounting(pool_size=10000),
        "CollectiveK_only": accounting(pool_size=1024, share_k=True, share_v=False),
        "CollectiveV_only": accounting(pool_size=1024, share_k=False, share_v=True),
        "baseline_dense": accounting(pool_size=1024, share_k=False, share_v=False),
    }
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(variants, indent=2), encoding="utf-8")
    for name, v in variants.items():
        print(f"{name:22s} CR(bitpacked)={v['compression_rate_bitpacked']:.4%} "
              f"CR(uint16)={v['compression_rate_uint16']:.4%} "
              f"pool={v['global_pool_KiB_per_layer']:.1f} KiB/layer")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
