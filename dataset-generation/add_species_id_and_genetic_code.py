#!/usr/bin/env python3
"""
add_species_id_and_genetic_code.py
===================================
Adds two columns to the long-format per-species effect table produced by
codon_structure_paper.py (--species-effects-out):

    SpeciesID     string   the species' TaxID, majority-voted from
                           rare-codon-placement.parquet
    GeneticCode   int      the species' dominant genetic code, taken from
                           the pipeline's own dominant_genetic_code_by_species.parquet
                           (the same file determine_dominant_genetic_codes()
                           wrote out during the main run -- no rescanning needed
                           for this part).

TaxID is NOT in that pre-computed file, so this script does one lightweight
pass over rare-codon-placement.parquet (columns Species, TaxID only) to
majority-vote a TaxID per species, exactly the same way GeneticCode was
majority-voted upstream. Species with more than one distinct TaxID across
their rows are logged as a QC warning (should be rare/never -- one TaxID
per species is expected).

Usage
-----
python add_species_id_and_genetic_code.py \
    --main rare-codon-placement.parquet \
    --dominant-codes codon_structure_work/dominant_genetic_code_by_species.parquet \
    --species-effects codon_structure_results_species_effects.parquet \
    --out codon_structure_results_species_effects_annotated.parquet
"""
import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm


def scan_species_taxids(main_path):
    """One pass over the main dataset, columns=['Species','TaxID'] only.
    Returns (species -> majority TaxID) and a QC list of species with more
    than one distinct TaxID observed."""
    pf = pq.ParquetFile(main_path)
    n_rg = pf.metadata.num_row_groups

    counts = defaultdict(lambda: defaultdict(int))  # species -> {taxid: rowcount}

    major = tqdm(total=n_rg, desc="ROW GROUPS (scanning Species/TaxID)",
                 unit="rg", position=0, leave=True)
    for rg in range(n_rg):
        table = pf.read_row_group(rg, columns=["Species", "TaxID"])
        df = table.to_pandas()
        minor = tqdm(total=len(df), desc=f"  rg {rg:05d}", unit="row",
                     position=1, leave=False)
        # Vectorized tally within this row group, then fold into the running dict.
        vc = df.groupby(["Species", "TaxID"], dropna=False).size()
        for (sp, taxid), cnt in vc.items():
            if sp is None:
                continue
            counts[sp][taxid] += int(cnt)
        minor.update(len(df))
        minor.close()
        major.update(1)
        major.set_postfix_str(f"{len(counts):,} species so far", refresh=False)
    major.close()

    records = []
    multi_taxid_species = []
    for sp, taxmap in counts.items():
        best_taxid, best_cnt = sorted(taxmap.items(), key=lambda kv: (-kv[1], str(kv[0])))[0]
        records.append((sp, best_taxid))
        if len(taxmap) > 1:
            multi_taxid_species.append((sp, dict(taxmap)))

    taxid_df = pd.DataFrame(records, columns=["Species", "SpeciesID"])
    return taxid_df, multi_taxid_species


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--main", default="rare-codon-placement.parquet",
                     help="Main CDS dataset (needs Species, TaxID columns).")
    ap.add_argument("--dominant-codes",
                     default="./codon_structure_work/dominant_genetic_code_by_species.parquet",
                     help="Pre-computed Species -> DominantGeneticCode table "
                          "written by codon_structure_paper.py.")
    ap.add_argument("--species-effects", required=True,
                     help="The per-species effects parquet to annotate "
                          "(e.g. codon_structure_results_species_effects.parquet).")
    ap.add_argument("--out", default=None,
                     help="Output path. Default: <species-effects>_annotated.parquet")
    args = ap.parse_args()

    out_path = args.out or (str(Path(args.species_effects).with_suffix("")) + "_annotated.parquet")

    print(f"Loading dominant genetic codes from {args.dominant_codes} ...")
    dom = pd.read_parquet(args.dominant_codes, columns=["Species", "DominantGeneticCode"])
    dom = dom.rename(columns={"DominantGeneticCode": "GeneticCode"})
    print(f"  {len(dom):,} species with a dominant genetic code on file.")

    print(f"\nScanning {args.main} for per-species TaxID (majority vote) ...")
    taxid_df, multi_taxid = scan_species_taxids(args.main)
    print(f"  {len(taxid_df):,} species with a resolved SpeciesID (TaxID).")
    if multi_taxid:
        print(f"  WARNING: {len(multi_taxid)} species had >1 distinct TaxID; "
              f"majority TaxID kept for each. First few:")
        for sp, taxmap in multi_taxid[:10]:
            print(f"    {sp}: {taxmap}")

    print(f"\nLoading species-effects table: {args.species_effects}")
    eff = pd.read_parquet(args.species_effects)
    print(f"  {len(eff):,} rows before annotation.")

    before_cols = set(eff.columns)
    eff = eff.merge(taxid_df, on="Species", how="left")
    eff = eff.merge(dom, on="Species", how="left")

    missing_id = eff["SpeciesID"].isna().sum()
    missing_code = eff["GeneticCode"].isna().sum()
    if missing_id:
        print(f"  NOTE: {missing_id:,} rows had no matching Species in {args.main} "
              f"(SpeciesID left null).")
    if missing_code:
        print(f"  NOTE: {missing_code:,} rows had no matching Species in "
              f"{args.dominant_codes} (GeneticCode left null).")

    new_cols = [c for c in eff.columns if c not in before_cols]
    print(f"  Added columns: {new_cols}")

    eff.to_parquet(out_path, index=False, engine="pyarrow", compression="zstd")
    print(f"\nWritten to {out_path}  ({len(eff):,} rows, {len(eff.columns)} columns).")


if __name__ == "__main__":
    main()
