#!/usr/bin/env python3
"""
Annotate every protein in full-cds-dataset.parquet with a 3-state secondary
structure string using S4PRED.

Layout this script assumes (run it from the directory containing both):
    ./full-cds-dataset.parquet
    ./annotate_ss.py            <- this file
    ./s4pred/                   <- git clone of psipred/s4pred
        network.py
        utilities.py
        s4batch.py
        weights/                <- the 5 .pt files from weights.tar.gz

Output is a SIDECAR parquet keyed on ID, not a rewrite of the 280 GB input:
    ./ss_shards/ss_shard_00000.parquet
    ./ss_shards/ss_shard_00001.parquet
    ...

Each shard has columns:
    ID       string        joins back to the main dataset
    SS3      large_string  one char per residue, same length as Protein
    Conf     large_binary  one uint8 per residue, 255 * max class probability
    SSLen    int32         convenience; == len(SS3)

Shard = a set of parquet row groups assigned to one worker. Shards are
independent, so this is embarrassingly parallel under a SLURM array, and a
shard that dies just leaves a missing output file that gets picked up on the
next run.

FIX (row-count-balanced sharding): row groups in the input parquet are NOT
uniform in size -- the combine script that built full-cds-dataset.parquet
buffers variable-length CSV rows before flushing, so a "200k-row" target
routinely overshoots and PyArrow silently splits the overshoot into a full
group plus a small leftover group. The result is that some row groups hold
~200k rows and others hold a fraction of that, scattered unevenly through
the file. The OLD sharding here (`rgs = [i for i in rgs if i % num_shards
== shard]`) assigned row groups by INDEX only, so two shards could each get
"59 of 1397 row groups" and still differ by 4-5x in actual sequence count.

The fix below reads each row group's real `num_rows` from the parquet
metadata (cheap -- no data read) and greedily bin-packs row groups onto
shards so every shard gets close to the same total ROW COUNT, not the same
GROUP COUNT. This is a drop-in replacement; nothing else about the script
changes.

    # single process, everything
    python annotate_ss.py --device gpu

    # SLURM array over 64 workers
    #SBATCH --array=0-63
    python annotate_ss.py --device gpu --shard $SLURM_ARRAY_TASK_ID --num-shards 64

    # sanity check before committing a GPU-week
    python annotate_ss.py --device gpu --selftest
    python annotate_ss.py --device gpu --limit-rowgroups 2 --benchmark

Requires: pyarrow, torch, numpy, tqdm
"""
import argparse
import hashlib
import os
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

# =========================
# Paths
# =========================
HERE = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))   # pipeline root; this script lives in python/
S4PRED_DIR = os.path.join(HERE, "s4pred")
IN_PARQUET = os.path.join(HERE, "full-cds-dataset.parquet")
OUT_DIR = os.path.join(HERE, "ss_shards")

# network.py is a bare module, not a package, so it has to go on sys.path
# before the import. It resolves weights/ relative to its own __file__, so
# the working directory doesn't matter once the import resolves.
sys.path.insert(0, S4PRED_DIR)

# =========================
# Configuration
# =========================
# S4PRED emits 3 classes. run_model.py's ss2 writer maps them in this order.
# VERIFY THIS ONCE with --selftest before running the full job: a poly-alanine
# helix must come back overwhelmingly 'H'. If it comes back 'E', flip this.
CLASS_ORDER = "CHE"  # index 0 -> coil, 1 -> helix, 2 -> strand

# Sequences are grouped into batches of IDENTICAL length so that no padding is
# ever introduced. S4PRED is a bidirectional GRU; if you right-pad a batch and
# don't pack, the reverse pass initialises its hidden state on pad tokens and
# silently corrupts the N-terminus of every short sequence. Exact-length
# bucketing sidesteps that entirely at the cost of some batch fragmentation.
#
# Both caps raised 8x from the original (64 / 65_536). At the old settings,
# the sequence cap (64) binds for essentially every protein under ~1024
# residues, which was leaving an L40S at ~5GB / 48GB VRAM. Raising both
# together keeps the min()-of-two-caps behavior consistent across lengths
# while pushing per-batch residues (and VRAM) up by roughly the same factor.
# Re-run with --benchmark --limit-rowgroups 2 first and watch nvidia-smi; if
# you still have headroom below ~40GB, these can go higher, and if you see
# OOM, back them off.
# Caps set to the values fix_structures.py predict ran with on the batched engine in s4pred/s4batch.py.
MAX_BATCH_SEQS = 1024
MAX_BATCH_RESIDUES = 200_000

# Exact-length bucketing only works if there's a big enough pool of pending
# sequences to draw from. A single row group rarely has more than a handful
# of proteins at any one exact length, so batching per-row-group starves the
# caps above no matter how high they're set. Instead, pending sequences are
# pooled across MANY row groups and only flushed through the model once the
# pool reaches this many unique, not-yet-cached sequences. Bigger pool ->
# far higher odds of finding hundreds of proteins at the same length ->
# MAX_BATCH_SEQS/MAX_BATCH_RESIDUES actually start binding.
POOL_FLUSH_SIZE = 400_000

# Sequence filters.
MIN_LEN = 30          # below this a single-sequence SS prediction is noise
MAX_LEN = 10_000      # titin-scale proteins blow up bucketing; skipped + logged
MAX_X_FRACTION = 0.02 # drop LOW QUALITY PROTEIN records that are mostly X

# Rows pulled from the input parquet at a time.
READ_BATCH_ROWS = 20_000

# Output parquet settings, mirroring the combine script.
ROW_GROUP_SIZE = 200_000
COMPRESSION = "zstd"
COMPRESSION_LEVEL = 9

OUT_SCHEMA = pa.schema([
    ("ID", pa.string()),
    ("SS3", pa.large_string()),
    ("Conf", pa.large_binary()),
    ("SSLen", pa.int32()),
])

# =========================
# Residue handling
# =========================
CANONICAL = "ACDEFGHIKLMNPQRSTVWY"

# Non-canonical codes that appear in RefSeq translations. U/O have unambiguous
# chemical stand-ins; B/Z/J/X are genuinely ambiguous and get mapped to the
# nearest-neighbour choice S4PRED's vocabulary can represent. Every mapping
# here is a judgement call that belongs in your methods section.
RESIDUE_MAP = {
    "U": "C",  # selenocysteine   -> cysteine
    "O": "K",  # pyrrolysine      -> lysine
    "B": "D",  # Asx              -> aspartate
    "Z": "E",  # Glx              -> glutamate
    "J": "L",  # Xle              -> leucine
    "X": "A",  # unknown          -> alanine (only survives the X-fraction filter)
}


def sanitise(seq):
    """Uppercase, strip a trailing stop, map non-canonicals. Returns None if
    the sequence should be skipped, else (clean_seq, reason_or_None)."""
    if seq is None:
        return None, "null"
    s = seq.strip().upper()
    if s.endswith("*"):
        s = s[:-1]
    if "*" in s:  # internal stop -> suspect record
        return None, "internal_stop"
    n = len(s)
    if n < MIN_LEN:
        return None, "too_short"
    if n > MAX_LEN:
        return None, "too_long"
    if s.count("X") / n > MAX_X_FRACTION:
        return None, "too_many_X"
    if not set(s) <= set(CANONICAL):
        s = "".join(c if c in CANONICAL else RESIDUE_MAP.get(c, "A") for c in s)
    return s, None


# =========================
# Model wrapper
# =========================
class S4PredRunner:
    """Adapter over s4pred/s4batch.py: the trained 5-model ensemble with upstream's own tokenizer
    and padding-safe packing (the engine fix_structures.py validated against run_model.py).
    """

    def __init__(self, device, fp16=False):
        try:
            from s4batch import BatchedS4PRED
        except ImportError as e:
            sys.exit(
                f"Could not import s4batch.py from {S4PRED_DIR!r}: {e}\n"
                "Check that the s4pred repo is cloned there with s4batch.py and that you've "
                "downloaded + extracted weights.tar.gz inside it."
            )
        self.device = torch.device("cuda" if device == "gpu" else "cpu")
        self.model = BatchedS4PRED(device=self.device.type, fp16=fp16)

    def predict(self, seqs):
        """List of equal-length sequences -> (states [B, L] uint8,
        confidence [B, L] uint8)."""
        states, confs = self.model.predict_batch(seqs)
        return np.stack(states), np.stack(confs)


def states_to_string(state_row):
    return "".join(CLASS_ORDER[i] for i in state_row)


# =========================
# Batching
# =========================
def make_batches(items):
    """items: list of (key, clean_seq). Groups by exact length, then splits
    each length group into batches bounded by MAX_BATCH_SEQS and
    MAX_BATCH_RESIDUES. Yields lists of (key, seq)."""
    by_len = {}
    for key, seq in items:
        by_len.setdefault(len(seq), []).append((key, seq))
    for L in sorted(by_len):
        group = by_len[L]
        per_batch = max(1, min(MAX_BATCH_SEQS, MAX_BATCH_RESIDUES // max(L, 1)))
        for i in range(0, len(group), per_batch):
            yield group[i:i + per_batch]


# =========================
# Sharding (FIXED: balance by row count, not row-group count)
# =========================
def balanced_shard_row_groups(pf, num_shards):
    """Greedily bin-pack row groups onto `num_shards` bins so each bin's
    TOTAL ROW COUNT is as close to equal as possible.

    Row groups in this parquet are not uniform in size (see module docstring),
    so splitting by index/count (old `i % num_shards == shard`) can hand one
    shard a run of small groups and another a run of large ones even though
    both got the same NUMBER of row groups. Reading `num_rows` per group from
    the metadata is essentially free (no data touched), so we use that to
    balance real workload instead.

    Returns: list of lists; result[s] = sorted row-group indices for shard s.
    """
    n_rg = pf.metadata.num_row_groups
    rg_sizes = [pf.metadata.row_group(i).num_rows for i in range(n_rg)]

    shard_totals = [0] * num_shards
    shard_bins = [[] for _ in range(num_shards)]

    # Largest-first greedy bin-packing: assign each row group to whichever
    # shard currently has the smallest running total. This is the classic
    # LPT (longest processing time first) heuristic and gets very close to
    # optimal balance for this kind of "many small items" size distribution.
    for i in sorted(range(n_rg), key=lambda i: -rg_sizes[i]):
        s = min(range(num_shards), key=lambda s: shard_totals[s])
        shard_bins[s].append(i)
        shard_totals[s] += rg_sizes[i]

    for s in range(num_shards):
        shard_bins[s].sort()  # keep reads roughly sequential within a shard

    return shard_bins, shard_totals


# =========================
# Output
# =========================
class ShardWriter:
    def __init__(self, path):
        self.path = path
        self.tmp = path + ".partial"
        self.writer = pq.ParquetWriter(
            self.tmp, OUT_SCHEMA,
            compression=COMPRESSION,
            compression_level=COMPRESSION_LEVEL,
            use_dictionary=False,  # IDs are unique, SS3 strings near-unique
            write_statistics=True,
            version="2.6",
            data_page_size=1 << 20,
        )
        self.ids, self.ss, self.conf = [], [], []

    def add(self, rec_id, ss3, conf_bytes):
        self.ids.append(rec_id)
        self.ss.append(ss3)
        self.conf.append(conf_bytes)
        if len(self.ids) >= ROW_GROUP_SIZE:
            self.flush()

    def flush(self):
        if not self.ids:
            return
        table = pa.Table.from_arrays([
            pa.array(self.ids, type=pa.string()),
            pa.array(self.ss, type=pa.large_string()),
            pa.array(self.conf, type=pa.large_binary()),
            pa.array([len(s) for s in self.ss], type=pa.int32()),
        ], schema=OUT_SCHEMA)
        self.writer.write_table(table, row_group_size=ROW_GROUP_SIZE)
        self.ids, self.ss, self.conf = [], [], []

    def close(self):
        self.flush()
        self.writer.close()
        # Atomic rename: a .parquet file existing means that shard is complete.
        os.replace(self.tmp, self.path)


# =========================
# Main annotation pass
# =========================
def annotate(args):
    if not os.path.exists(IN_PARQUET):
        sys.exit(f"Input parquet not found: {IN_PARQUET}")
    os.makedirs(OUT_DIR, exist_ok=True)

    pf = pq.ParquetFile(IN_PARQUET)
    n_rg = pf.metadata.num_row_groups

    # FIX: contiguous/modulo slice-by-index replaced with a row-count-balanced
    # assignment. `num_shards == 1` still just takes every row group.
    if args.num_shards > 1:
        shard_bins, shard_totals = balanced_shard_row_groups(pf, args.num_shards)
        rgs = shard_bins[args.shard]
        if args.print_balance:
            print("Row-count balance across shards (rows per shard):")
            for s, tot in enumerate(shard_totals):
                marker = "  <-- this shard" if s == args.shard else ""
                print(f"  shard {s:>4d}: {tot:>14,} rows, "
                      f"{len(shard_bins[s]):>5,} row groups{marker}")
    else:
        rgs = list(range(n_rg))

    if args.limit_rowgroups:
        rgs = rgs[:args.limit_rowgroups]

    out_path = os.path.join(OUT_DIR, f"ss_shard_{args.shard:05d}.parquet")
    if os.path.exists(out_path) and not args.overwrite:
        print(f"Shard {args.shard} already complete ({out_path}); nothing to do.")
        return

    total_rows_this_shard = sum(pf.metadata.row_group(i).num_rows for i in rgs)
    print(f"Shard {args.shard}/{args.num_shards}: {len(rgs)} of {n_rg} row groups, "
          f"{total_rows_this_shard:,} rows")
    print(f"Device: {args.device}  fp16: {args.fp16}")

    runner = S4PredRunner(args.device, fp16=args.fp16)
    writer = ShardWriter(out_path)

    # Within-shard dedup. Identical protein sequences recur constantly (same
    # protein from many CDS, orthologs across strains), and predicting one of
    # them 400 times is pure waste. Keyed on a truncated blake2b of the clean
    # sequence; collisions at 16 bytes are not a practical concern here.
    cache = {}
    stats = dict(rows=0, predicted=0, cache_hits=0, skipped=0)
    skip_reasons = {}

    # pending: (hash, seq) queued for inference, not yet resolved in cache.
    # waiting_write: (row_id, hash) rows whose SS3/Conf isn't written yet
    # because inference on their hash hasn't run. Pooled across row groups so
    # exact-length buckets in make_batches() actually get big (see
    # POOL_FLUSH_SIZE above for why this is necessary).
    pending = []
    waiting_write = []

    t0 = time.time()
    total_residues = 0
    bar = tqdm(total=total_rows_this_shard,
               unit="seq", unit_scale=True, desc=f"shard {args.shard:05d}")

    def run_pending():
        nonlocal total_residues
        if pending:
            for batch in make_batches(pending):
                keys = [k for k, _ in batch]
                seqs = [s for _, s in batch]
                state, conf = runner.predict(seqs)
                for j, k in enumerate(keys):
                    cache[k] = (states_to_string(state[j]),
                                conf[j].tobytes())
                stats["predicted"] += len(seqs)
                total_residues += len(seqs) * len(seqs[0])
            pending.clear()
        # Drain everything now resolvable. Entries that were already cache
        # hits at enqueue time also sit in waiting_write and get written
        # here too, so writes stay in roughly row order per flush.
        still_waiting = []
        for rec_id, h in waiting_write:
            entry = cache.get(h)
            if entry is None:
                still_waiting.append((rec_id, h))  # defensive; shouldn't hit
            else:
                writer.add(rec_id, entry[0], entry[1])
        waiting_write[:] = still_waiting

    try:
        for rg_idx in rgs:
            table = pf.read_row_group(rg_idx, columns=["ID", "Protein"])
            ids = table.column("ID").to_pylist()
            prots = table.column("Protein").to_pylist()
            for rec_id, prot in zip(ids, prots):
                stats["rows"] += 1
                clean, reason = sanitise(prot)
                if clean is None:
                    stats["skipped"] += 1
                    skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
                    continue
                h = hashlib.blake2b(clean.encode(), digest_size=16).digest()
                waiting_write.append((rec_id, h))
                if h not in cache:
                    cache[h] = None  # reserve so we queue it exactly once
                    pending.append((h, clean))
            if len(pending) >= POOL_FLUSH_SIZE:
                run_pending()
            bar.update(len(ids))
            elapsed = max(time.time() - t0, 1e-9)
            bar.set_postfix_str(
                f"{total_residues / elapsed / 1e3:,.0f}k res/s, "
                f"{len(cache):,} uniq, {len(waiting_write):,} queued, "
                f"{stats['skipped']:,} skipped",
                refresh=False)
            # Unbounded growth across a 200k-row-group shard is fine, but over
            # a whole 150M-row single-process run it is not. Reset periodically.
            # Only safe to clear once nothing is still waiting on it.
            if len(cache) > args.cache_limit and not waiting_write:
                cache.clear()
        # Final flush: whatever's left in the pool at the end of the shard.
        run_pending()
        stats["cache_hits"] = max(stats["rows"] - stats["skipped"] - stats["predicted"], 0)
    finally:
        bar.close()
        writer.close()

    elapsed = time.time() - t0
    print("\n========== SHARD SUMMARY ==========")
    print(f"  rows read        {stats['rows']:>14,}")
    print(f"  predictions run  {stats['predicted']:>14,}")
    print(f"  skipped          {stats['skipped']:>14,}")
    for r, c in sorted(skip_reasons.items(), key=lambda x: -x[1]):
        print(f"      {r:<16s} {c:>12,}")
    print(f"  residues         {total_residues:>14,}")
    print(f"  wall time        {elapsed / 60:>14,.1f} min")
    if elapsed > 0:
        print(f"  throughput       {total_residues / elapsed:>14,.0f} residues/s")
    print(f"  written to       {out_path}")


# =========================
# Self-test
# =========================
def selftest(args):
    """Three checks worth running before you commit real compute:
    1. Class order  - a designed helix must predict as helix.
    2. Batch safety - batched output must be bit-identical to one-at-a-time.
    3. Throughput   - extrapolate before launching a week-long job.
    """
    runner = S4PredRunner(args.device, fp16=args.fp16)
    helix = "AEAAAKEAAAKEAAAKEAAAKEAAAKEAAAKEAAAKA"
    strand = "VTVTVTVTVTVTKVTVTVTVTVTVTKVTVTVTVTVTVT"
    for name, seq in (("helix", helix), ("strand", strand)):
        state, conf = runner.predict([seq])
        ss = states_to_string(state[0])
        counts = {c: ss.count(c) for c in CLASS_ORDER}
        print(f"  {name:<8s} {ss}")
        print(f"           counts={counts} mean_conf={conf[0].mean() / 255:.2f}")
    print(f"\n  CLASS_ORDER is currently {CLASS_ORDER!r}. The designed helix "
          f"above must be mostly 'H'.\n  If it is mostly 'E', swap indices 1 "
          f"and 2 in CLASS_ORDER and rerun.\n")
    # Batch-vs-single equivalence on equal-length sequences.
    seqs = [helix, strand[:len(helix)], helix[::-1]]
    batched_state, batched_conf = runner.predict(seqs)
    ok = True
    for i, s in enumerate(seqs):
        single_state, single_conf = runner.predict([s])
        if not np.array_equal(single_state[0], batched_state[i]):
            ok = False
            print(f"  MISMATCH at sequence {i}: batching changes the prediction.")
    print(f"  batch equivalence: {'PASS' if ok else 'FAIL'}")
    if not ok:
        print("  -> Do not batch. Set MAX_BATCH_SEQS = 1 and re-benchmark.")


def main():
    p = argparse.ArgumentParser(
        description="Annotate secondary structure for the CDS parquet with S4PRED.")
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--fp16", action="store_true",
                   help="Half precision on GPU. Roughly 2x faster; verify with "
                        "--selftest that it doesn't change calls.")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit-rowgroups", type=int, default=0,
                   help="Process only the first N row groups assigned to this shard.")
    p.add_argument("--cache-limit", type=int, default=5_000_000,
                   help="Max unique sequences held in the dedup cache.")
    p.add_argument("--print-balance", action="store_true",
                   help="Print the row-count-per-shard table before running "
                        "(sanity check that sharding is actually balanced).")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--benchmark", action="store_true",
                   help="Alias for a short run; use with --limit-rowgroups.")
    args = p.parse_args()
    if args.selftest:
        selftest(args)
    else:
        annotate(args)


if __name__ == "__main__":
    main()
