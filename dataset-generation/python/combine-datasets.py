#!/usr/bin/env python3
"""
Combine per-organism-group CDS CSVs (<group>/<group>.csv) into a single
Parquet file suitable for upload to Hugging Face.

Streams each CSV in batches so nothing (e.g. bacteria) is ever fully loaded
into RAM. Progress is reported with tqdm: an outer bar over total bytes
across all groups, and an inner bar over the bytes of the current file.

Requires: pyarrow, tqdm
"""

import os
import sys
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from tqdm import tqdm
from tqdm.utils import CallbackIOWrapper

# =========================
# Configuration
# =========================
ORGANISM_GROUPS = [
    "archaea",
    "bacteria",
    "fungi",
    "invertebrate",
    "plant",
    "protozoa",
    "vertebrate_mammalian",
    "vertebrate_other",
    "viral",
]

OUT_PARQUET = "full-cds-dataset.parquet"

# Rows per batch handed to the Parquet writer.
# Lower this if you hit memory pressure on bacteria.
BATCH_ROWS = 50_000

# Bytes of CSV read per block by the Arrow reader.
READ_BLOCK_SIZE = 64 << 20  # 64 MB

# Row group size in the output file. 100k-500k is a good range for HF:
# big enough for a good compression ratio, small enough that the datasets
# library can stream without pulling huge chunks.
ROW_GROUP_SIZE = 200_000

COMPRESSION = "zstd"
COMPRESSION_LEVEL = 9

# Columns written by the collection script, in order.
CSV_FIELDS = ["CDS", "Protein", "Species", "ID", "Group", "PathChoice",
              "TaxID", "OrganismName", "Molecule", "GeneticCode"]

# Explicit schema. Everything is a string except GeneticCode, so a blank or
# odd value in one group's CSV can't silently change a column's type between
# files and break the concatenated write. large_string() for the sequence
# columns because those chunks exceed the 2 GB int32 offset limit.
SCHEMA = pa.schema([
    ("CDS", pa.large_string()),
    ("Protein", pa.large_string()),
    ("Species", pa.string()),
    ("ID", pa.string()),
    ("Group", pa.string()),
    ("PathChoice", pa.string()),
    ("TaxID", pa.string()),
    ("OrganismName", pa.string()),
    ("Molecule", pa.string()),
    ("GeneticCode", pa.int32()),
])

# Dictionary-encode the low-cardinality columns; these repeat across millions
# of rows and this is where most of the size win comes from.
DICT_COLUMNS = ["Species", "Group", "PathChoice", "TaxID",
                "OrganismName", "Molecule", "GeneticCode"]


def group_csv_path(group):
    return os.path.join(group, f"{group}.csv")


def make_reader(fileobj):
    """Open a CSV file object as a streaming batch reader with the fixed schema."""
    return pacsv.open_csv(
        fileobj,
        read_options=pacsv.ReadOptions(
            block_size=READ_BLOCK_SIZE,
            use_threads=True,
        ),
        parse_options=pacsv.ParseOptions(newlines_in_values=False),
        convert_options=pacsv.ConvertOptions(
            column_types={f.name: f.type for f in SCHEMA},
            include_columns=CSV_FIELDS,
            strings_can_be_null=True,
            # Only blank fields are null. "na" is a REAL value in the
            # Molecule column (54.8% of rows) and must not be collapsed.
            null_values=[""],
        ),
    )


def rebatch(batch, max_rows):
    """Split an arrow RecordBatch into slices of at most max_rows."""
    for start in range(0, batch.num_rows, max_rows):
        yield batch.slice(start, min(max_rows, batch.num_rows - start))


class RowGroupBuffer:
    """Accumulate small batches and flush one row group at a time.

    Every ParquetWriter.write_table() call starts a new row group, so writing
    each 50k-row batch directly would produce thousands of tiny row groups
    (worse compression, bloated footer metadata). This buffers until
    ROW_GROUP_SIZE rows are available, then writes them as a single group.
    """

    def __init__(self, writer, schema, target_rows):
        self.writer = writer
        self.schema = schema
        self.target = target_rows
        self.buf = []
        self.buffered = 0

    def add(self, chunk):
        self.buf.append(chunk)
        self.buffered += chunk.num_rows
        if self.buffered >= self.target:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        table = pa.Table.from_batches(self.buf, schema=None).cast(self.schema)
        self.writer.write_table(table, row_group_size=self.target)
        self.buf = []
        self.buffered = 0


def human(nbytes):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(nbytes) < 1024 or unit == "TB":
            return f"{nbytes:,.1f} {unit}"
        nbytes /= 1024


def main():
    present = [g for g in ORGANISM_GROUPS if os.path.exists(group_csv_path(g))]
    missing = [g for g in ORGANISM_GROUPS if g not in present]
    if missing:
        print(f"Warning: no CSV found for: {', '.join(missing)} (skipping)")
    if not present:
        print("No input CSVs found. Run this from the directory containing the "
              "per-group folders.")
        sys.exit(1)

    sizes = {g: os.path.getsize(group_csv_path(g)) for g in present}
    grand_total_bytes = sum(sizes.values())
    print(f"Combining {len(present)} groups, {human(grand_total_bytes)} of CSV "
          f"-> {OUT_PARQUET} ({COMPRESSION} level {COMPRESSION_LEVEL})\n")

    writer = pq.ParquetWriter(
        OUT_PARQUET,
        SCHEMA,
        compression=COMPRESSION,
        compression_level=COMPRESSION_LEVEL,
        use_dictionary=DICT_COLUMNS,
        write_statistics=True,
        version="2.6",
        data_page_size=1 << 20,
    )

    rg = RowGroupBuffer(writer, SCHEMA, ROW_GROUP_SIZE)
    total_rows = 0
    per_group = {}

    # Outer bar: bytes of CSV consumed across every group.
    overall = tqdm(
        total=grand_total_bytes,
        unit="B", unit_scale=True, unit_divisor=1024,
        desc="ALL GROUPS", position=0, leave=True,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
    )

    try:
        for group in present:
            path = group_csv_path(group)
            group_rows = 0

            # Inner bar: bytes of THIS file, driven by tqdm.wrapattr patching
            # read() on the underlying file handle, so it advances as Arrow
            # actually pulls data rather than only at batch boundaries.
            inner = tqdm(
                total=sizes[group],
                unit="B", unit_scale=True, unit_divisor=1024,
                desc=f"{group:<20}", position=1, leave=False,
            )

            raw = open(path, "rb")
            last_pos = 0
            try:
                # CallbackIOWrapper patches read() so the inner bar advances
                # as Arrow actually pulls bytes, not only at batch boundaries.
                wrapped = CallbackIOWrapper(inner.update, raw, "read")
                reader = make_reader(wrapped)
                try:
                    while True:
                        try:
                            batch = reader.read_next_batch()
                        except StopIteration:
                            break
                        for chunk in rebatch(batch, BATCH_ROWS):
                            rg.add(chunk)
                            group_rows += chunk.num_rows
                            total_rows += chunk.num_rows

                        # Advance the outer bar by however many bytes the inner
                        # bar moved since the last batch.
                        overall.update(inner.n - last_pos)
                        last_pos = inner.n
                        overall.set_postfix_str(f"{total_rows:,} rows", refresh=False)
                        inner.set_postfix_str(f"{group_rows:,} rows", refresh=False)
                finally:
                    reader.close()
            finally:
                raw.close()
                # Make sure both bars land exactly on the file size even if the
                # reader stopped short of reading the final trailing bytes.
                overall.update(sizes[group] - last_pos)
                inner.close()

            # Flush at the group boundary so no row group ever straddles two
            # organism groups - keeps Parquet row-group statistics useful for
            # predicate pushdown when filtering by Group.
            rg.flush()
            per_group[group] = group_rows
            tqdm.write(f"  {group:<20} {group_rows:>12,} rows")
    finally:
        rg.flush()
        overall.close()
        writer.close()

    out_bytes = os.path.getsize(OUT_PARQUET)

    print("\n========== SUMMARY ==========")
    for group in present:
        print(f"  {group:<24s} {per_group[group]:>12,} rows")
    print(f"  {'TOTAL':<24s} {total_rows:>12,} rows")
    print(f"\nInput CSV total : {human(grand_total_bytes)}")
    print(f"Output Parquet  : {human(out_bytes)}  "
          f"({grand_total_bytes / max(out_bytes, 1):.1f}x smaller)")
    print(f"Written to      : {os.path.abspath(OUT_PARQUET)}")


if __name__ == "__main__":
    main()
