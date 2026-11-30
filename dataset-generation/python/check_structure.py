#!/usr/bin/env python3
"""
check_structure.py -- confirm that annotate_ss.py predicts secondary structure correctly.

Takes real proteins from full-cds-dataset.parquet and predicts them twice:
  1. through annotate_ss.py's own code path (sanitise -> exact-length batches -> S4PredRunner)
  2. through the unmodified upstream s4pred/run_model.py, one sequence at a time
then compares the two residue by residue. Exits 1 if agreement is below --min-agreement
(default 98%; the small gap is fp16 vs fp32), so the pipeline stops before the full annotation.

    python python/check_structure.py --device gpu
"""
import argparse
import os
import random
import subprocess
import sys
import tempfile

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import annotate_ss as ann


def sample_sequences(path, n, seed):
    """Real proteins from random row groups, sanitised exactly as annotate_ss.py does, <= 1,000 aa."""
    rng = random.Random(seed)
    pf = pq.ParquetFile(path)
    seqs = []
    for rg in rng.sample(range(pf.num_row_groups), min(20, pf.num_row_groups)):
        prots = pf.read_row_group(rg, columns=["Protein"]).column("Protein").to_pylist()
        rng.shuffle(prots)
        for p in prots[:200]:
            s, _ = ann.sanitise(p)
            if s and len(s) <= 1000:
                seqs.append(s)
    rng.shuffle(seqs)
    return seqs[:n]


def predict_with_annotate(seqs, device, fp16):
    runner = ann.S4PredRunner(device, fp16=fp16)
    out = {}
    for batch in ann.make_batches(list(enumerate(seqs))):
        states, _ = runner.predict([s for _, s in batch])
        for (key, _), st in zip(batch, states):
            out[key] = ann.states_to_string(st)
    return [out[i] for i in range(len(seqs))]


def predict_with_upstream(seqs, device, chunk=200):
    """Upstream run_model.py, parsing its .ss2 output (column 3 is the call)."""
    out = []
    for start in range(0, len(seqs), chunk):
        part = seqs[start:start + chunk]
        with tempfile.NamedTemporaryFile("w", suffix=".fasta", delete=False) as fh:
            for i, s in enumerate(part):
                fh.write(f">s{start + i}\n{s}\n")
            path = fh.name
        try:
            res = subprocess.run(
                [sys.executable, os.path.join(ann.S4PRED_DIR, "run_model.py"), path, "-d", device, "-t", "ss2"],
                capture_output=True, text=True, cwd=ann.S4PRED_DIR)
        finally:
            os.unlink(path)
        if res.returncode != 0:
            sys.exit(f"upstream run_model.py failed:\n{res.stderr}")
        records, cur = [], None
        for line in res.stdout.splitlines():
            if line.startswith("# PSIPRED"):
                if cur is not None:
                    records.append("".join(cur))
                cur = []
                continue
            f = line.split()
            if cur is not None and len(f) >= 3 and f[0].isdigit():
                cur.append(f[2])
        if cur is not None:
            records.append("".join(cur))
        if len(records) != len(part):
            sys.exit(f"parsed {len(records)} upstream records, expected {len(part)}")
        out.extend(records)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=ann.IN_PARQUET)
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--fp32", dest="fp16", action="store_false", help="Disable half precision (default fp16).")
    ap.add_argument("--n", type=int, default=300, help="Number of proteins to compare.")
    ap.add_argument("--min-agreement", type=float, default=98.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seqs = sample_sequences(args.input, args.n, args.seed)
    print(f"[check] {len(seqs)} proteins, lengths {min(map(len, seqs))}-{max(map(len, seqs))}")
    ours = predict_with_annotate(seqs, args.device, args.fp16)
    print("[check] running upstream run_model.py one sequence at a time ...")
    ref = predict_with_upstream(seqs, args.device)

    agree = total = 0
    worst = 1.0
    for s, a, b in zip(seqs, ours, ref):
        if len(a) != len(b):
            sys.exit(f"[check] length mismatch: annotate_ss {len(a)} vs upstream {len(b)}")
        m = sum(x == y for x, y in zip(a, b))
        agree += m
        total += len(b)
        worst = min(worst, m / len(b))
    pct = 100 * agree / total
    comp = lambda x: "  ".join(f"{c}={x.count(c) / len(x):.3f}" for c in "CHE")
    print(f"[check] residue agreement annotate_ss vs upstream: {pct:.2f}% of {total:,}")
    print(f"[check] worst protein: {100 * worst:.1f}%")
    print(f"[check] composition annotate_ss: {comp(''.join(ours))}")
    print(f"[check] composition upstream   : {comp(''.join(ref))}")
    if pct >= args.min_agreement:
        print("[check] PASS")
        return 0
    print(f"[check] FAIL (< {args.min_agreement}%): do not run the full annotation.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
