#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
predict_parquet.py -- run the S4PRED ensemble over every protein in
full-cds-dataset.parquet and write a sidecar Parquet of per-residue
secondary structure.

Design decisions, and why
-------------------------
* SIDECAR, NOT IN-PLACE. This writes a separate Parquet keyed on `ID` rather
  than rewriting your 280 GB file. Rewriting would double the storage and
  make the job non-restartable. Join on `ID` at analysis time.

* SHARDED BY ROW COUNT, NOT ROW-GROUP COUNT. Row groups in the input parquet
  are not uniform in size -- the combine script that built the file buffers
  variable-length CSV rows before flushing at a ~200k-row target, routinely
  overshoots, and PyArrow silently splits the overshoot into a full group
  plus a small leftover group. The OLD `shard_row_groups()` here sliced
  `n_row_groups / num_shards` contiguous GROUPS per shard, which assumes
  uniform size and can hand one shard mostly-small groups and another
  mostly-full ones even with the same group count. The FIX below reads each
  row group's real `num_rows` (free -- metadata only, no data read) and
  greedily bin-packs groups onto shards so every shard gets close to the same
  total ROW COUNT. One SLURM array task per shard; a task that dies just
  leaves a missing output file and the driver reruns it. Nothing is
  checkpointed mid-shard, so keep shards small enough that losing one is
  cheap.

* DEDUPLICATION. Identical protein sequences recur constantly (multiple CDS
  per protein, orthologues, and plain duplicate assemblies). We predict once
  per unique sequence within the buffer and fan the result back out to every
  row. Use --report-dedup on one shard to see what fraction you are saving.
  Cross-shard duplicates are not caught; that would need a global unique-
  sequence pass, which is worth doing separately if the rate looks high.

* COLUMN PROJECTION. Only `ID` and `Protein` are read. The `CDS` column is
  roughly half the file and is never touched during inference.

Output columns
--------------
  ID          string          join key, identical to the source column
  SS          large_string    one char per residue from {C,H,E}, len == len(Protein)
  SS_conf     large_binary    uint8 per residue, round(max_class_prob * 255)
  SS_len      int32           length, for a cheap join sanity check
  SS_status   string (dict)   ok | too_short | too_long | bad_chars | empty

With --full-probs you additionally get P_C, P_H, P_E as large_binary uint8
(probability * 255). That triples output size; only do it if you actually
need soft assignments, since SS + SS_conf already supports confidence
filtering.

Usage
-----
  # one shard, with dedup stats
  python predict_parquet.py --parquet full-cds-dataset.parquet \
      --out ss/shard_0007.parquet --shard 7 --num-shards 2000 --report-dedup

  # print how balanced the shards are before committing a GPU-week
  python predict_parquet.py --parquet full-cds-dataset.parquet \
      --out ss/shard_0000.parquet --shard 0 --num-shards 2000 --print-balance

  # SLURM array
  #SBATCH --array=0-1999
  python predict_parquet.py --parquet full-cds-dataset.parquet \
      --out ss/shard_${SLURM_ARRAY_TASK_ID}.parquet \
      --shard ${SLURM_ARRAY_TASK_ID} --num-shards 2000
"""
from __future__ import annotations

import argparse
import hashlib
import os
import time

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from s4batch import BatchedS4PRED, bucket_batches

# Residues the model was never trained on. Sequences dominated by these are
# not worth annotating -- the LOW QUALITY PROTEIN records in RefSeq are the
# main offender.
CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")

OUT_SCHEMA_BASE = [
    ("ID", pa.string()),
    ("SS", pa.large_string()),
    ("SS_conf", pa.large_binary()),
    ("SS_len", pa.int32()),
    ("SS_status", pa.string()),
]
PROB_FIELDS = [("P_C", pa.large_binary()),
               ("P_H", pa.large_binary()),
               ("P_E", pa.large_binary())]


def build_schema(full_probs):
    fields = list(OUT_SCHEMA_BASE) + (PROB_FIELDS if full_probs else [])
    return pa.schema(fields)


def clean(seq):
    """Normalise a RefSeq translation. Returns (seq, status)."""
    if seq is None:
        return "", "empty"
    s = seq.strip().upper().rstrip("*")
    if not s:
        return "", "empty"
    n_bad = sum(1 for c in s if c not in CANONICAL)
    if n_bad / len(s) > 0.02:
        return s, "bad_chars"
    return s, "ok"


def shard_row_groups(pf, num_shards):
    """FIX: balance shards by total ROW COUNT, not by row-group index/count.

    Row groups are not uniform in size (see module docstring), so the old
    contiguous-block-by-index assignment could give one shard mostly small
    groups and another mostly large ones. This reads `num_rows` per row
    group from the metadata (no data read -- effectively free) and greedily
    bin-packs groups onto shards using largest-first (LPT) assignment, which
    gets very close to perfectly even totals in practice.

    Returns: (shard_bins, shard_totals)
      shard_bins[s]   -> sorted list of row-group indices for shard s
      shard_totals[s] -> total row count assigned to shard s
    """
    n_rg = pf.num_row_groups
    rg_sizes = [pf.metadata.row_group(i).num_rows for i in range(n_rg)]

    shard_totals = [0] * num_shards
    shard_bins = [[] for _ in range(num_shards)]

    for i in sorted(range(n_rg), key=lambda i: -rg_sizes[i]):
        s = min(range(num_shards), key=lambda s: shard_totals[s])
        shard_bins[s].append(i)
        shard_totals[s] += rg_sizes[i]

    for s in range(num_shards):
        shard_bins[s].sort()  # keep reads roughly sequential within a shard

    return shard_bins, shard_totals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fp16", action="store_true", default=True)
    ap.add_argument("--fp32", dest="fp16", action="store_false")
    ap.add_argument("--members", type=int, default=None,
                    help="Use only first N ensemble members (default all 5).")
    ap.add_argument("--batch-tokens", type=int, default=200_000)
    ap.add_argument("--max-batch", type=int, default=1024)
    ap.add_argument("--min-len", type=int, default=10,
                    help="Below this, predictions are meaningless; flagged not run.")
    ap.add_argument("--max-len", type=int, default=10_000,
                    help="Above this, flagged and skipped rather than run.")
    ap.add_argument("--buffer-rows", type=int, default=200_000,
                    help="Rows pooled before length-bucketing. Bigger = tighter "
                         "buckets = less padding waste, at the cost of RAM.")
    ap.add_argument("--row-group-size", type=int, default=100_000)
    ap.add_argument("--full-probs", action="store_true")
    ap.add_argument("--report-dedup", action="store_true")
    ap.add_argument("--print-balance", action="store_true",
                    help="Print the row-count-per-shard table before running "
                         "(sanity check that sharding is actually balanced).")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if os.path.exists(args.out) and not args.overwrite:
        print(f"{args.out} already exists; nothing to do (use --overwrite).")
        return

    pf = pq.ParquetFile(args.parquet)

    # FIX: row-count-balanced assignment replaces the old contiguous
    # `n_row_groups / num_shards` index slice.
    shard_bins, shard_totals = shard_row_groups(pf, args.num_shards)
    rgs = shard_bins[args.shard]

    if args.print_balance:
        print("Row-count balance across shards (rows per shard):")
        for s, tot in enumerate(shard_totals):
            marker = "  <-- this shard" if s == args.shard else ""
            print(f"  shard {s:>4d}: {tot:>14,} rows, "
                  f"{len(shard_bins[s]):>5,} row groups{marker}")

    if not rgs:
        print(f"Shard {args.shard} is empty ({pf.num_row_groups} row groups).")
        return

    n_rows = sum(pf.metadata.row_group(i).num_rows for i in rgs)
    print(f"[shard {args.shard}] {len(rgs)} row groups "
          f"({n_rows:,} rows)")

    model = BatchedS4PRED(device=args.device, fp16=args.fp16, members=args.members)
    schema = build_schema(args.full_probs)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    tmp_out = args.out + ".partial"
    writer = pq.ParquetWriter(
        tmp_out, schema,
        compression="zstd", compression_level=9,
        use_dictionary=["SS_status"],
        write_statistics=True, version="2.6",
    )

    stats = {"unique": 0, "residues": 0,
             "ok": 0, "too_short": 0, "too_long": 0, "bad_chars": 0, "empty": 0}
    out_buf = {f.name: [] for f in schema}
    t0 = time.time()

    def flush(force=False):
        if not out_buf["ID"]:
            return
        if not force and len(out_buf["ID"]) < args.row_group_size:
            return
        arrays = [pa.array(out_buf[f.name], type=f.type) for f in schema]
        writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
        for v in out_buf.values():
            v.clear()

    def emit(rid, ss, conf, status, probs=None):
        out_buf["ID"].append(rid)
        out_buf["SS"].append(ss)
        out_buf["SS_conf"].append(conf)
        out_buf["SS_len"].append(len(ss))
        out_buf["SS_status"].append(status)
        if args.full_probs:
            trio = probs if probs is not None else (b"", b"", b"")
            for name, arr in zip(("P_C", "P_H", "P_E"), trio):
                out_buf[name].append(arr)

    def process_buffer(buf_ids, buf_seqs):
        """buf_* are parallel lists for one pooled chunk of rows."""
        # ---- deduplicate on sequence hash -------------------------------
        uniq = {}            # digest -> sequence
        members = {}         # digest -> [row ids]
        for rid, seq in zip(buf_ids, buf_seqs):
            s, status = clean(seq)
            if status != "ok":
                stats[status] += 1
                emit(rid, "", b"", status)
                continue
            if len(s) < args.min_len:
                stats["too_short"] += 1
                emit(rid, "", b"", "too_short")
                continue
            if len(s) > args.max_len:
                stats["too_long"] += 1
                emit(rid, "", b"", "too_long")
                continue
            d = hashlib.blake2b(s.encode("ascii"), digest_size=16).digest()
            if d not in uniq:
                uniq[d] = s
                members[d] = []
            members[d].append(rid)
        stats["unique"] += len(uniq)

        # ---- predict once per unique sequence ---------------------------
        for batch in bucket_batches(list(uniq.items()),
                                    max_tokens=args.batch_tokens,
                                    max_batch=args.max_batch):
            seqs = [s for _, s in batch]
            if args.full_probs:
                states, confs, probs = model.predict_batch_probs(seqs)
            else:
                states, confs = model.predict_batch(seqs)
                probs = [None] * len(seqs)
            stats["residues"] += sum(len(s) for s in seqs)
            for i, (d, s) in enumerate(batch):
                ss = model.to_string(states[i])
                cb = confs[i].tobytes()
                if args.full_probs:
                    p = probs[i]
                    pb = (p[:, 0].tobytes(), p[:, 1].tobytes(), p[:, 2].tobytes())
                else:
                    pb = None
                for rid in members[d]:
                    stats["ok"] += 1
                    emit(rid, ss, cb, "ok", pb)
            flush()

    # ---- stream the shard ----------------------------------------------
    buf_ids, buf_seqs = [], []
    bar = tqdm(total=n_rows, unit="seq", unit_scale=True,
               desc=f"shard {args.shard}", dynamic_ncols=True)
    try:
        for rg in rgs:
            tbl = pf.read_row_group(rg, columns=["ID", "Protein"])
            ids = tbl.column("ID").to_pylist()
            seqs = tbl.column("Protein").to_pylist()
            del tbl
            for rid, seq in zip(ids, seqs):
                buf_ids.append(rid)
                buf_seqs.append(seq)
                if len(buf_ids) >= args.buffer_rows:
                    process_buffer(buf_ids, buf_seqs)
                    bar.update(len(buf_ids))
                    bar.set_postfix_str(
                        f"{stats['residues']/max(time.time()-t0,1e-9):,.0f} res/s",
                        refresh=False)
                    buf_ids, buf_seqs = [], []
        if buf_ids:
            process_buffer(buf_ids, buf_seqs)
            bar.update(len(buf_ids))
    finally:
        bar.close()
        flush(force=True)
        writer.close()

    os.replace(tmp_out, args.out)
    dt = time.time() - t0
    print(f"\n[shard {args.shard}] done in {dt/60:.1f} min")
    print(f"  rows            {n_rows:>12,}")
    print(f"  unique seqs     {stats['unique']:>12,} "
          f"({100*stats['unique']/max(n_rows,1):.1f}% of rows)")
    print(f"  residues run    {stats['residues']:>12,}")
    print(f"  throughput      {stats['residues']/max(dt,1e-9):>12,.0f} residues/sec")
    for k in ("ok", "too_short", "too_long", "bad_chars", "empty"):
        print(f"  {k:<15s} {stats[k]:>12,}")
    print(f"  output          {os.path.getsize(args.out)/1e9:.2f} GB")
    if args.report_dedup:
        saved = 1.0 - stats["unique"] / max(n_rows, 1)
        print(f"\n  dedup saved {100*saved:.1f}% of inference work on this shard.")
        print("  If that is high, a global unique-protein pass before inference "
              "is worth the extra shuffle.")


if __name__ == "__main__":
    main()
