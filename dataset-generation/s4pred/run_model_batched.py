#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_model_batched.py -- batched replacement for upstream run_model.py.

Same idea as upstream (FASTA in, secondary structure out) but it batches with
length bucketing and padding-safe packing, so it saturates a GPU instead of
trickling one sequence at a time through it.

Place next to network.py / utilities.py / s4batch.py in the s4pred checkout.

Usage
-----
  # sanity check against upstream on the bundled example -- DO THIS FIRST
  python run_model_batched.py --validate

  # normal run
  python run_model_batched.py input.fasta -d gpu -t ss2 -o preds/

  # throughput benchmark (tells you if you are compute- or IO-bound)
  python run_model_batched.py input.fasta -d gpu --benchmark
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import numpy as np

from s4batch import CLASS_ORDER, BatchedS4PRED, bucket_batches


def read_fasta(path):
    """Minimal FASTA reader. Returns list of (id, sequence)."""
    recs, name, buf = [], None, []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    recs.append((name, "".join(buf)))
                name, buf = line[1:].split()[0] if len(line) > 1 else "seq", []
            else:
                buf.append(line.upper())
    if name is not None:
        recs.append((name, "".join(buf)))
    return recs


def write_ss2(fh, seq, states, confs, probs=None):
    """PSIPRED .ss2 format. Probabilities are reconstructed from the uint8
    confidence when full probabilities were not retained (the remaining mass
    is split evenly across the two non-predicted classes), which is fine for
    eyeballing but is NOT what you should publish -- use --full-probs."""
    fh.write("# PSIPRED VFORMAT (S4PRED V1.2.1, batched)\n\n")
    for i, (aa, s, c) in enumerate(zip(seq, states, confs), start=1):
        p = np.zeros(3, dtype=np.float32)
        if probs is not None:
            p = probs[i - 1]
        else:
            top = c / 255.0
            p[:] = (1.0 - top) / 2.0
            p[s] = top
        fh.write(f"{i:4d} {aa} {CLASS_ORDER[s]}   "
                 f"{p[0]:.3f}  {p[1]:.3f}  {p[2]:.3f}\n")


def write_horiz(fh, name, seq, states):
    ss = "".join(CLASS_ORDER[s] for s in states)
    fh.write(f"# {name}\n")
    for i in range(0, len(seq), 60):
        fh.write(f"Conf: {'':60s}\n")
        fh.write(f"Pred: {ss[i:i+60]}\n")
        fh.write(f"  AA: {seq[i:i+60]}\n")
        fh.write(f"       {i+1}\n\n")


# ---------------------------------------------------------------------------
# Validation against upstream
# ---------------------------------------------------------------------------
def validate(device):
    """Run upstream run_model.py and this one on the example FASTA, compare.

    This is the step that confirms (a) the tokeniser calibration, (b) the
    CLASS_ORDER constant, and (c) that the packing hooks reproduce
    one-at-a-time inference exactly. Do not run 150M sequences until this
    passes.
    """
    here = os.path.dirname(os.path.realpath(__file__))
    example = None
    for cand in ("example/1qys.fasta", "example/example.fasta"):
        if os.path.exists(os.path.join(here, cand)):
            example = os.path.join(here, cand)
            break
    if example is None:
        ex_dir = os.path.join(here, "example")
        fastas = [f for f in os.listdir(ex_dir)] if os.path.isdir(ex_dir) else []
        if not fastas:
            print("No example FASTA found; pass one explicitly with --validate-on")
            return 1
        example = os.path.join(ex_dir, fastas[0])

    print(f"[validate] reference file: {example}")

    ref_out = subprocess.run(
        [sys.executable, os.path.join(here, "run_model.py"), example,
         "-d", device, "-t", "ss2"],
        capture_output=True, text=True, cwd=here,
    )
    if ref_out.returncode != 0:
        print("[validate] upstream run_model.py failed:\n" + ref_out.stderr)
        return 1

    ref_states = [ln.split()[2] for ln in ref_out.stdout.splitlines()
                  if ln.strip() and not ln.startswith("#") and len(ln.split()) >= 3]

    recs = read_fasta(example)
    model = BatchedS4PRED(device="cuda" if device == "gpu" else "cpu")

    # Deliberately mix in short padding partners so the reverse-direction pass
    # has something to get wrong if the hooks are not working.
    padded_recs = recs + [("decoy_short", "MKV"), ("decoy_mid", "MKVLAAGIVGLNQ")]
    states, _ = model.predict_batch([s for _, s in padded_recs])

    ours = "".join(
        CLASS_ORDER[x] for st, (_, _s) in zip(states, padded_recs)
        for x in st
    )[: len(ref_states)]
    theirs = "".join(ref_states)

    if len(ours) != len(theirs):
        print(f"[validate] LENGTH MISMATCH ours={len(ours)} upstream={len(theirs)}")
        return 1

    agree = sum(a == b for a, b in zip(ours, theirs))
    pct = 100.0 * agree / max(len(theirs), 1)
    print(f"[validate] per-residue agreement with upstream: {agree}/{len(theirs)} ({pct:.2f}%)")
    print(f"[validate] upstream : {theirs[:80]}")
    print(f"[validate] batched  : {ours[:80]}")
    if pct > 99.5:
        print("[validate] PASS")
        return 0
    print("[validate] FAIL -- check CLASS_ORDER in s4batch.py (try a permutation "
          "of 'CHE') and confirm the tokeniser map printed above.")
    return 1


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Batched S4PRED secondary structure prediction.")
    ap.add_argument("input", nargs="?", help="FASTA file.")
    ap.add_argument("-d", "--device", default="gpu", choices=["cpu", "gpu"])
    ap.add_argument("-t", "--outfmt", default="ss2", choices=["ss2", "fas", "horiz"])
    ap.add_argument("-o", "--outdir", default=None,
                    help="Write one file per sequence here; default is stdout.")
    ap.add_argument("--batch-tokens", type=int, default=200_000,
                    help="Cap on batch_size * max_len per batch (default 200k).")
    ap.add_argument("--max-batch", type=int, default=1024)
    ap.add_argument("--members", type=int, default=None,
                    help="Use only the first N ensemble members (default: all 5).")
    ap.add_argument("--fp16", action="store_true", default=True)
    ap.add_argument("--fp32", dest="fp16", action="store_false")
    ap.add_argument("--benchmark", action="store_true",
                    help="Report residues/sec and skip writing output.")
    ap.add_argument("--validate", action="store_true",
                    help="Compare against upstream run_model.py and exit.")
    args = ap.parse_args()

    if args.validate:
        sys.exit(validate(args.device))

    if not args.input:
        ap.error("input FASTA required (or use --validate)")

    recs = read_fasta(args.input)
    print(f"[s4batch] {len(recs):,} sequences, "
          f"{sum(len(s) for _, s in recs):,} residues", file=sys.stderr)

    model = BatchedS4PRED(device="cuda" if args.device == "gpu" else "cpu",
                          fp16=args.fp16, members=args.members)

    if args.outdir:
        os.makedirs(args.outdir, exist_ok=True)

    t0 = time.time()
    n_res = 0

    for batch in bucket_batches(recs, max_tokens=args.batch_tokens,
                                max_batch=args.max_batch):
        seqs = [s for _, s in batch]
        states, confs = model.predict_batch(seqs)
        n_res += sum(len(s) for s in seqs)

        if args.benchmark:
            continue

        for (name, seq), st, cf in zip(batch, states, confs):
            if args.outdir:
                path = os.path.join(args.outdir, f"{name}.{args.outfmt}")
                fh = open(path, "w")
            else:
                fh = sys.stdout
            try:
                if args.outfmt == "ss2":
                    write_ss2(fh, seq, st, cf)
                elif args.outfmt == "horiz":
                    write_horiz(fh, name, seq, st)
                else:
                    fh.write(f">{name}\n{seq}\n"
                             f"{''.join(CLASS_ORDER[x] for x in st)}\n")
            finally:
                if fh is not sys.stdout:
                    fh.close()

    dt = time.time() - t0
    print(f"[s4batch] {n_res:,} residues in {dt:.1f}s "
          f"= {n_res/max(dt,1e-9):,.0f} residues/sec", file=sys.stderr)
    if args.benchmark:
        est = 5.0e10 / max(n_res / dt, 1e-9) / 3600.0
        print(f"[s4batch] extrapolated to 5e10 residues: {est:.1f} GPU-hours",
              file=sys.stderr)


if __name__ == "__main__":
    main()
