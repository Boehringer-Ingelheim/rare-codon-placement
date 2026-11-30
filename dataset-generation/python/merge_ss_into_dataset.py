#!/usr/bin/env python3
"""
merge_ss_into_dataset.py -- join the S4PRED secondary-structure shards back
into full-cds-dataset.parquet, keyed on ID.

Input layout assumed:
    ./full-cds-dataset.parquet
    ./ss_shards/ss_shard_00000.parquet ... ss_shard_00023.parquet
        (each has ID, SS3, Conf, SSLen -- see annotate_ss.py)

Adds two columns to every row of the main dataset:
    SS3   large_string   predicted secondary structure, one char per residue
    Conf  large_binary   per-residue confidence, uint8 (0-255)
Rows whose ID has no match in any shard (filtered out upstream by
annotate_ss.py's sanitise(): too_short / too_long / too_many_X /
internal_stop / null) get SS3 = None, Conf = None.

Two phases, each with a MAJOR bar (overall progress) and a MINOR bar
(progress within the current shard / row group):
    Phase 1: read every ss_shard_*.parquet into an ID -> (SS3, Conf) dict.
    Phase 2: stream full-cds-dataset.parquet one row group at a time,
             look up each row's ID, append the two new columns, write out.

Row group boundaries of the main file are preserved exactly (each input row
group is written back out as one output row group), so nothing about the
file's row-group-based sharding downstream needs to change.

Requires: pyarrow, tqdm
"""
import argparse
import glob
import os
import time

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

# Dictionary-encode the same low-cardinality columns the original
# combine-datasets.py used. SS3/Conf are intentionally NOT dictionary-encoded
# (IDs are unique, SS3 strings are near-unique), matching annotate_ss.py.
BASE_DICT_COLUMNS = ["Species", "Group", "PathChoice", "TaxID",
                      "OrganismName", "Molecule", "GeneticCode"]

COMPRESSION = "zstd"
COMPRESSION_LEVEL = 9


def load_ss_lookup(shards_dir):
    """Read every ss_shard_*.parquet and build ID -> (SS3, Conf).
    MAJOR bar: shard files. MINOR bar: row groups within the current shard.
    """
    shard_paths = sorted(glob.glob(os.path.join(shards_dir, "ss_shard_*.parquet")))
    if not shard_paths:
        raise SystemExit(f"No shard files found in {shards_dir!r}")

    lookup = {}
    major = tqdm(shard_paths, desc="ALL SHARDS", unit="shard",
                 position=0, leave=True)
    for path in major:
        pf = pq.ParquetFile(path)
        n_rg = pf.metadata.num_row_groups
        minor = tqdm(total=n_rg, desc=f"{os.path.basename(path):<24}",
                     unit="rg", position=1, leave=False)
        for rg in range(n_rg):
            table = pf.read_row_group(rg, columns=["ID", "SS3", "Conf"])
            ids = table.column("ID").to_pylist()
            ss3 = table.column("SS3").to_pylist()
            conf = table.column("Conf").to_pylist()
            for rec_id, s, c in zip(ids, ss3, conf):
                lookup[rec_id] = (s, c)
            minor.update(1)
            minor.set_postfix_str(f"{len(lookup):,} IDs so far", refresh=False)
        minor.close()
        major.set_postfix_str(f"{len(lookup):,} IDs loaded", refresh=False)
    major.close()
    return lookup


def merge(main_path, lookup, out_path):
    pf = pq.ParquetFile(main_path)
    n_rg = pf.metadata.num_row_groups
    base_schema = pf.schema_arrow
    out_schema = pa.schema(
        list(base_schema)
        + [pa.field("SS3", pa.large_string()), pa.field("Conf", pa.large_binary())]
    )
    dict_cols = [c for c in BASE_DICT_COLUMNS if c in base_schema.names]

    writer = pq.ParquetWriter(
        out_path, out_schema,
        compression=COMPRESSION,
        compression_level=COMPRESSION_LEVEL,
        use_dictionary=dict_cols,
        write_statistics=True,
        version="2.6",
        data_page_size=1 << 20,
    )

    matched, unmatched = 0, 0
    t0 = time.time()

    major = tqdm(total=n_rg, desc="ROW GROUPS", unit="rg",
                 position=0, leave=True)
    for rg in range(n_rg):
        table = pf.read_row_group(rg)
        ids = table.column("ID").to_pylist()

        ss3_col = [None] * len(ids)
        conf_col = [None] * len(ids)

        minor = tqdm(total=len(ids), desc=f"rg {rg:05d}", unit="row",
                     position=1, leave=False)
        for i, rec_id in enumerate(ids):
            hit = lookup.get(rec_id)
            if hit is not None:
                ss3_col[i], conf_col[i] = hit
                matched += 1
            else:
                unmatched += 1
            minor.update(1)
        minor.close()

        out_table = table.append_column("SS3", pa.array(ss3_col, type=pa.large_string()))
        out_table = out_table.append_column("Conf", pa.array(conf_col, type=pa.large_binary()))
        writer.write_table(out_table, row_group_size=table.num_rows)

        major.update(1)
        elapsed = max(time.time() - t0, 1e-9)
        major.set_postfix_str(
            f"{matched:,} matched, {unmatched:,} unmatched, "
            f"{(matched + unmatched) / elapsed:,.0f} rows/s",
            refresh=False)
    major.close()
    writer.close()

    elapsed = time.time() - t0
    total = matched + unmatched
    print("\n========== MERGE SUMMARY ==========")
    print(f"  rows matched     {matched:>14,}  ({100 * matched / max(total, 1):.1f}%)")
    print(f"  rows unmatched   {unmatched:>14,}  ({100 * unmatched / max(total, 1):.1f}%)")
    print(f"  total rows       {total:>14,}")
    print(f"  wall time        {elapsed / 60:>14,.1f} min")
    print(f"  written to       {os.path.abspath(out_path)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="full-cds-dataset.parquet")
    ap.add_argument("--shards-dir", default="ss_shards")
    ap.add_argument("--out", default="rare-codon-placement.parquet")
    args = ap.parse_args()

    if not os.path.exists(args.main):
        raise SystemExit(f"Main parquet not found: {args.main}")

    print("Phase 1/2: loading SS shards into memory...")
    lookup = load_ss_lookup(args.shards_dir)
    print(f"Loaded {len(lookup):,} unique predicted IDs.\n")

    print("Phase 2/2: merging into main dataset...")
    merge(args.main, lookup, args.out)


if __name__ == "__main__":
    main()
