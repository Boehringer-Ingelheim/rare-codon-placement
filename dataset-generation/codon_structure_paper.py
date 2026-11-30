#!/usr/bin/env python3
"""
codon_structure_paper.py
========================
Two-pass, row-group-parallel analysis of rare-codon-placement.parquet, followed by the
third-base (GC3) controls. Pass 2 counts narrow marginal tables as int64 keys (see the
Pass 2 section); `--stats-only` reruns just the statistics from workdir/aggregated/.

Outputs, all written next to --output:
  <output>                                      main results
  <output stem>_species_effects.parquet         per-species effects (or --species-effects-out)
  <output stem>_species_effects_annotated.parquet   the same plus SpeciesID (majority TaxID) and GeneticCode
  gc3_positional_results.csv, gc3_positional_species_effects.parquet
  rare_within_gc3_results.csv, rare_within_gc3_species_effects.parquet
  structure_within_gc3_results.csv, structure_within_gc3_results_species_effects.parquet

METHOD
------
The unit of inference is the SPECIES, not the codon. With ~10^10 codons a 1.8% effect
returns p = 0 and a CI of width 0.001, and every CMH heterogeneity test returns p_het = 0,
which invalidates the common-odds-ratio assumption of a codon-level table.

1.  SPECIES-LEVEL EFFECTS ARE THE PRIMARY OUTPUT. For every hypothesis x
    Group, a Mantel-Haenszel log-odds-ratio is computed *within each species*
    (pooling that species' amino-acid strata, with Robins-Breslow-Greenland
    standard errors). Those per-species logORs are then combined with a
    DerSimonian-Laird random-effects meta-analysis. Reported: RE odds ratio,
    RE 95% CI, tau^2, I^2, and a 95% PREDICTION interval (the range a new
    species is expected to fall in -- this is the number that honestly conveys
    how consistent the effect is, and it will be much wider than the CI).

2.  SIGNIFICANCE IS DRIVEN BY SPECIES, NOT CODONS. Primary p-value is a
    Wilcoxon signed-rank test on the per-species logORs (n = number of species,
    typically 10^2-10^4, not 10^10), backed by an exact sign test on the
    fraction of species whose effect points the same way. The CMH p-value
    is still emitted as `p_value_cmh_codonlevel` but is explicitly labelled
    non-primary. BH-FDR is computed on the species-level p-value.

3.  CONSISTENCY, NOT SIGNIFICANCE, IS THE HEADLINE STATISTIC.
    `frac_species_positive` (what share of species show OR > 1) plus a
    bootstrap CI on the median per-species logOR. A 1.03 OR replicated in 97%
    of 22,000 species is a real finding; a 1.03 OR with p = 0 and 51% of
    species positive is not.

4.  MINIMUM-EFFECT (EQUIVALENCE-STYLE) TESTING. `--min-effect-logor` (default
    0.02 ~= a 2% odds change) defines a smallest effect size of interest. Each
    test reports `p_min_effect` (one-sided test that |mu| exceeds delta) and
    `exceeds_min_effect`. This is the direct answer to "your p-values only
    reflect sample size".

5.  PHYLOGENETIC SENSITIVITY ANALYSIS. Genus is parsed from the first token of
    the binomial species name. Per-species logORs are averaged within genus and
    the meta-analysis is re-run across genera (`or_genus_random`, `n_genera`).
    If the effect survives genus collapsing, the "you have 269 mammals, not 269
    independent points" objection is answered with data instead of a caveat.

6.  REASSIGNED-CODON FILTERING (fixes the protozoa/archaea TAG/TGA artifacts).
    Codons whose amino-acid assignment under the species' genetic code differs
    from the standard table (code 1) -- ciliate TAA/TAG->Q, Mycoplasma TGA->W,
    etc. -- are excluded by default (`--exclude-reassigned-codons`). These
    produce OR = 10 "hits" with NaN q-values when included. Counts are logged to QC.
    Use `--keep-reassigned-codons` for a sensitivity run.

7.  NO NaN q-VALUES. Non-finite ORs (empty or zero-margin strata) are
    not emitted as tests at all; they are logged as `analysis_warning`
    rows. p-values of exactly 0 are floored at 1e-300 so BH behaves.

8.  RAMP / STRUCTURE DECONFOUNDING. N-terminal regions are
    coil-enriched, so a "rare codons prefer coil" result can be a disguised
    ramp effect. All structure contrasts are also run restricted to
    RampZone == "interior" (hypothesis suffix `_interior_only`). If the
    structure effect vanishes there, it was the ramp.

9.  FINE POSITIONAL PROFILE. Pass 2 emits PosWindow: N-terminal codons
    binned 0-9,10-19,...,90-99 and C-terminal codons likewise, vs "mid".
    Gives a per-codon-window OR profile -- this is the figure that shows the
    prokaryote ramp and the mammalian inversion side by side.

10. LENGTH-STRATIFIED RAMP. Pass 2 emits LenBin. The ramp contrast is
    re-run within each length class, because short genes have a mechanically
    larger fraction of their codons inside a fixed 50-codon window.

11. HELIX-VS-STRAND CONTRAST, alongside each against coil.

12. PERMUTATION NEGATIVE CONTROL (`--n-perm`). Rarity labels are shuffled
    among synonymous codons within each (Species, GeneticCode, AminoAcid)
    family and the key contrasts re-run. Gives an empirical null for the
    species-level statistics. Emitted as family "negative_control".

13. PER-SPECIES EFFECT EXPORT (`--species-effects-out`). Long-format
    parquet: one row per (hypothesis, Group, Species) with logOR, SE, weight
    and codon counts. This is the file to plot -- bar of the Group-level RE
    estimate with SD whiskers and every species overlaid as a point.

14. THIRD-BASE (GC3) CONTROLS, run from the same saved tables after the main
    statistics (functions below, section "Third-base (GC3) controls"):
      gc3_positional_*        GC3 itself (codon ends in G/C) along the gene.
      rare_within_gc3_*       rare vs common synonymous codons that end in the same kind
                              of base; strata are GeneticCode x AminoAcid x GC3 class.
      structure_within_gc3_*  the structure contrasts under the same matching, plus GC3
                              by structure.

IMPORTANT INTERPRETATION
------------------------
S4PRED Conf is confidence in the predicted H/E/C class. Low confidence is NOT
an intrinsic-disorder prediction.

Example
-------
python codon_structure_paper.py \
  --input rare-codon-placement.parquet \
  --output codon_structure_results.csv \
  --workdir codon_structure_work \
  --workers 32 --min-species 5 --ramp-window 50 --n-perm 20
"""
from __future__ import annotations
import argparse, json, math, os, shutil, sys, time, traceback
import multiprocessing as mp
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from Bio.Data import CodonTable
from scipy.stats import chi2, norm, t as tdist, wilcoxon, binomtest
from tqdm.auto import tqdm

AA20 = set("ACDEFGHIKLMNPQRSTVWY")
SS = set("HEC")
BASE_COLS = ["CDS", "Protein", "Species", "GeneticCode", "Group", "Molecule", "SS3", "Conf"]
P_FLOOR = 1e-300

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--species-effects-out", default=None,
                   help="Optional parquet path for the long-format per-species effect table "
                        "(hypothesis x Group x Species logOR/SE). Use this for the "
                        "bar-plus-points figures.")
    p.add_argument("--workdir", default="codon_structure_work")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--max-row-groups", type=int, default=None)
    p.add_argument("--conf-high", type=int, default=204, help=">= threshold; 204=0.80*255")
    p.add_argument("--conf-low", type=int, default=153, help="<= threshold; 153=0.60*255")
    p.add_argument("--boundary-width", type=int, default=3)
    p.add_argument("--rare-rscu", type=float, default=1.0)
    p.add_argument("--min-family-count", type=int, default=100)
    p.add_argument("--min-context-count", type=int, default=50,
                   help="Per-cell min count for codon-specific (AA-fixed) tests")
    p.add_argument("--min-stratum-count", type=int, default=20,
                   help="Per-cell min count within each (Species,GeneticCode,AminoAcid) stratum")
    p.add_argument("--min-species", type=int, default=5,
                   help="Min distinct species contributing before a test is reported")
    p.add_argument("--ramp-window", type=int, default=50,
                   help="N-/C-terminal codons defining 'ramp'/'tail' zones")
    p.add_argument("--pos-window-size", type=int, default=10,
                   help="Width of the fine N-/C-terminal positional windows")
    p.add_argument("--pos-window-span", type=int, default=100,
                   help="How many N-/C-terminal codons the fine windows cover")
    p.add_argument("--min-effect-logor", type=float, default=0.02,
                   help="Smallest effect size of interest, on the natural-log OR scale. "
                        "0.02 ~= 2%% change in odds. Used for the minimum-effect test.")
    p.add_argument("--n-boot", type=int, default=2000,
                   help="Bootstrap resamples for the median per-species logOR CI")
    p.add_argument("--n-perm", type=int, default=20,
                   help="Permutation replicates for the rarity-label negative control (0 disables)")
    p.add_argument("--include-codon-species-effects", action="store_true",
                   help="Also export per-species effects for the codon-specific tier "
                        "(large: thousands of hypotheses x species)")
    p.add_argument("--keep-non-dominant-genetic-codes", action="store_true")
    p.add_argument("--keep-reassigned-codons", action="store_true",
                   help="Disable filtering of codons whose assignment differs from the "
                        "standard genetic code (default is to EXCLUDE them).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stats-only", action="store_true",
                   help="Skip passes 1-2 and the combine; load workdir/aggregated/*.parquet "
                        "and only recompute the statistics/results.")
    return p.parse_args()

# ---------------------------------------------------------------------------
# Genetic code handling
# ---------------------------------------------------------------------------

_STD_FORWARD = CodonTable.unambiguous_dna_by_id[1].forward_table
_STD_STOPS = set(CodonTable.unambiguous_dna_by_id[1].stop_codons)


def table_for(code):
    t = CodonTable.unambiguous_dna_by_id[int(code)]
    return t.forward_table, set(t.start_codons), set(t.stop_codons)


def reassigned_codons(code):
    """Codons whose meaning under `code` differs from the standard table 1.

    Covers both (a) sense codons recoded to a different amino acid and
    (b) standard stops read through as sense (ciliate TAA/TAG->Gln,
    Mycoplasma/mitochondrial TGA->Trp). These are exactly the codons that
    produce spurious OR ~ 10 protozoa/archaea hits: they are
    vanishingly rare by RSCU yet structurally non-random, so they dominate
    any rare-vs-common contrast."""
    try:
        forward, _starts, stops = table_for(code)
    except Exception:
        return set()
    out = set()
    for codon, aa in forward.items():
        if codon in _STD_STOPS:
            out.add(codon)
        elif _STD_FORWARD.get(codon) != aa:
            out.add(codon)
    for codon in stops:
        if codon not in _STD_STOPS:
            out.add(codon)
    return out


def normalized_strings(batch):
    d = batch.to_pydict()
    n = len(d["CDS"])
    for i in range(n):
        yield tuple(d[c][i] for c in BASE_COLS)


def protein_codons(cds, protein, code, drop_reassigned=True):
    """Yield (position, aa, codon, is_reassigned) after strict CDS/protein/code checks."""
    if not cds or not protein:
        return
    cds = cds.upper(); protein = protein.upper().rstrip("*")
    if len(cds) % 3 or len(cds) < 6 or any(x not in "ACGT" for x in cds):
        return
    try:
        forward, starts, stops = table_for(code)
    except Exception:
        return
    reass = reassigned_codons(code)
    codons = [cds[i:i + 3] for i in range(0, len(cds), 3)]
    if codons[-1] not in stops:
        return
    sense = codons[:-1]
    if len(sense) != len(protein):
        return
    for i, (codon, aa) in enumerate(zip(sense, protein)):
        if aa not in AA20:
            continue
        translated = forward.get(codon)
        legal_alt_start = (i == 0 and aa == "M" and codon in starts)
        if translated == aa or legal_alt_start:
            is_re = codon in reass
            if is_re and drop_reassigned:
                continue
            yield i, aa, codon, is_re

# ---------------------------------------------------------------------------
# Dominant genetic code scan
# ---------------------------------------------------------------------------

def scan_codes_worker(job):
    infile, rg = job
    pf = pq.ParquetFile(infile)
    tab = pf.read_row_group(rg, columns=["Species", "GeneticCode"], use_threads=False)
    d = tab.to_pydict()
    c = Counter()
    for sp, code in zip(d["Species"], d["GeneticCode"]):
        if not sp or code is None:
            continue
        c[(sp, int(code))] += 1
    return rg, c


def determine_dominant_genetic_codes(counts, workdir):
    per_species = defaultdict(dict)
    for (sp, code), cnt in counts.items():
        per_species[sp][code] = per_species[sp].get(code, 0) + cnt
    records = []; multi = 0; dropped_rows = 0
    for sp, codemap in per_species.items():
        total = sum(codemap.values())
        best = sorted(codemap.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        dropped = total - codemap[best]
        if len(codemap) > 1:
            multi += 1; dropped_rows += dropped
        records.append(dict(Species=sp, DominantGeneticCode=best, TotalRows=total,
                            DominantRows=codemap[best], NumDistinctGeneticCodes=len(codemap),
                            RowsDropped=dropped))
    df = pd.DataFrame.from_records(records)
    path = Path(workdir) / "dominant_genetic_code_by_species.parquet"
    df.to_parquet(path, index=False, engine="pyarrow", compression="zstd")
    diag = dict(n_species_total=int(len(df)),
                n_species_multi_genetic_code=int(multi),
                n_rows_dropped_non_dominant=int(dropped_rows))
    (Path(workdir) / "genetic_code_diagnostics.json").write_text(json.dumps(diag, indent=2))
    return str(path), diag


def _load_dominant_map(path):
    if not path:
        return None
    df = pd.read_parquet(path, columns=["Species", "DominantGeneticCode"])
    return dict(zip(df.Species, df.DominantGeneticCode))

# ---------------------------------------------------------------------------
# Pass 1: RSCU background
# ---------------------------------------------------------------------------

def pass1_worker(job):
    infile, rg, out, dom_file, drop_reassigned = job
    dom_map = _load_dominant_map(dom_file)
    pf = pq.ParquetFile(infile)
    tab = pf.read_row_group(rg, columns=BASE_COLS, use_threads=False)
    counts = Counter(); qc = Counter()
    for cds, protein, species, code, group, molecule, ss3, conf in normalized_strings(tab):
        qc["rows_seen"] += 1
        if not species or code is None:
            qc["missing_group_key"] += 1; continue
        if dom_map is not None:
            dcode = dom_map.get(species)
            if dcode is None:
                qc["species_missing_from_dominant_map"] += 1; continue
            if int(code) != int(dcode):
                qc["rows_dropped_non_dominant_genetic_code"] += 1; continue
        seen = 0
        for _, aa, codon, is_re in protein_codons(cds, protein, code, drop_reassigned) or ():
            counts[(species, int(code), group or "", aa, codon)] += 1
            seen += 1
            if is_re:
                qc["reassigned_codons_kept"] += 1
        if seen:
            qc["rows_codon_valid"] += 1; qc["sense_codons"] += seen
        else:
            qc["rows_codon_invalid"] += 1
    df = pd.DataFrame([(*k, v) for k, v in counts.items()],
                      columns=["Species", "GeneticCode", "Group", "AminoAcid", "Codon", "Count"])
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out, compression="zstd")
    return rg, dict(qc)

# ---------------------------------------------------------------------------
# Structural / positional annotation
# ---------------------------------------------------------------------------

def classify_segments(ss3, width):
    n = len(ss3); loc = ["coil" if x == "C" else "interior" for x in ss3]
    i = 0
    while i < n:
        j = i + 1
        while j < n and ss3[j] == ss3[i]:
            j += 1
        state = ss3[i]; L = j - i
        if state in "HE":
            if L == 1:
                loc[i] = "singleton"
            else:
                w = min(width, max(1, L // 2))
                for k in range(i, min(j, i + w)):
                    loc[k] = "start"
                for k in range(max(i, j - w), j):
                    loc[k] = "end"
                if L <= 2 * w:
                    for k in range(i, j):
                        if loc[k] not in ("start", "end"):
                            loc[k] = "boundary_overlap"
        i = j
    return loc


def conf_bin(v, low, high):
    if v >= high:
        return "high"
    if v <= low:
        return "low"
    return "mid"


def ramp_zone(pos, plen, window):
    if plen < 2 * window:
        return "NA"
    if pos < window:
        return "ramp"
    if pos >= plen - window:
        return "tail"
    return "interior"


def pos_window(pos, plen, size, span):
    """Fine absolute-position window. 'N0' = codons 0..size-1, 'N1' = next block,
    ... out to `span` codons; symmetric 'C0'.. from the C-terminus; 'mid'
    otherwise. 'NA' if the protein is too short for N and C spans to be
    disjoint, so the same codon can never be counted as both."""
    if plen < 2 * span:
        return "NA"
    if pos < span:
        return f"N{pos // size}"
    if pos >= plen - span:
        return f"C{(plen - 1 - pos) // size}"
    return "mid"


def len_bin(plen):
    if plen < 200:
        return "L1_lt200"
    if plen < 400:
        return "L2_200_399"
    if plen < 800:
        return "L3_400_799"
    return "L4_ge800"

# ---------------------------------------------------------------------------
# Pass 2: structure-conditioned sufficient statistics (low memory)
# ---------------------------------------------------------------------------
#
# Counting every codon under one wide key (Species x Codon x SS3 x StructLoc x
# ConfBin x Decile x RampZone x PosWindow x LenBin x ...) makes that key nearly
# unique per codon, so the aggregated table approaches the size of the raw codon
# stream. No test ever uses all of those dims jointly, so pass 2 instead counts
# several narrow marginal tables, each holding exactly the dims its tests need,
# encoded as int64 keys. Each test only ever sums over the dims it does not use.
#
#   struct : fam, group, SS3, StructLoc, ConfBin, RampZone   (structure tests,
#            interior-only tests, codon-specific tier, permutation control)
#   len    : fam, group, RampZone, LenBin                    (ramp, ramp x length)
#   dec    : fam, group, PositionDecile                      (decile gradient)
#   pw     : fam, group, PosWindow                           (fine profile)
#   desc   : group, IsRare, SS3, StructLoc, ConfBin, RampZone, LenBin  (summary)
#
# fam = row index into the (Species, GeneticCode, AminoAcid, Codon, IsRare)
# lookup written once in main(), so a single integer carries five columns.

SS_LUT = np.full(256, 255, dtype=np.uint8)
for _i, _c in enumerate("HEC"):
    SS_LUT[ord(_c)] = _i
SS_LABELS = ["H", "E", "C"]
LOC_LABELS = ["coil", "interior", "start", "end", "singleton", "boundary_overlap"]
CB_LABELS = ["low", "mid", "high"]
RZ_LABELS = ["NA", "ramp", "tail", "interior"]
LB_LABELS = ["L1_lt200", "L2_200_399", "L3_400_799", "L4_ge800"]
N_SS, N_LOC, N_CB, N_RZ, N_LB, N_DEC = 3, 6, 3, 4, 4, 10


def pw_labels(size, span):
    nwin = -(-span // size)
    return ["NA", "mid"] + [f"N{k}" for k in range(nwin)] + [f"C{k}" for k in range(nwin)]


def loc_codes(ss, width):
    """Numeric twin of classify_segments(); identical output, coded via LOC_LABELS."""
    n = len(ss)
    loc = np.where(ss == 2, 0, 1).astype(np.int64)
    if n == 0:
        return loc
    change = np.flatnonzero(ss[1:] != ss[:-1]) + 1
    starts = np.concatenate(([0], change)); ends = np.concatenate((change, [n]))
    for i, j in zip(starts.tolist(), ends.tolist()):
        if ss[i] == 2:
            continue
        L = j - i
        if L == 1:
            loc[i] = 4; continue
        w = min(width, max(1, L // 2))
        loc[i:i + w] = 2
        loc[max(i, j - w):j] = 3
        if L <= 2 * w:
            seg = loc[i:j]; seg[(seg != 2) & (seg != 3)] = 5
    return loc


def reduce_kc(keys, counts):
    """Sum counts over duplicate int64 keys (exact integer arithmetic)."""
    if len(keys) == 0:
        return keys.astype(np.int64), counts.astype(np.int64)
    o = np.argsort(keys)
    k = keys[o]; c = counts[o]
    first = np.flatnonzero(np.concatenate(([True], k[1:] != k[:-1])))
    return k[first], np.add.reduceat(c, first).astype(np.int64)


class KeyAcc:
    """Accumulates int64 keys, compacting whenever the raw buffer gets large."""
    def __init__(self, flush_at=4_000_000):
        self.raw = []; self.n_raw = 0; self.k = np.empty(0, np.int64)
        self.c = np.empty(0, np.int64); self.flush_at = flush_at

    def add(self, keys):
        self.raw.append(keys); self.n_raw += len(keys)
        if self.n_raw >= self.flush_at:
            self.compact()

    def compact(self):
        if not self.raw:
            return
        rk = np.concatenate(self.raw); self.raw = []; self.n_raw = 0
        self.k, self.c = reduce_kc(np.concatenate((self.k, rk)),
                                   np.concatenate((self.c, np.ones(len(rk), np.int64))))


TABLES = ("struct", "len", "dec", "pw", "desc")
TABLES_DECODED = ("struct", "codon", "len", "dec", "pw", "desc")


_B2I = np.full(256, 255, dtype=np.uint8)
for _i, _c in enumerate("ACGT"):
    _B2I[ord(_c)] = _i
_IDX2CODON = ["".join(x) for x in __import__("itertools").product("ACGT", repeat=3)]
_DEL_ACGT = str.maketrans("", "", "ACGT")
_DEL_HEC = str.maketrans("", "", "HEC")
_AA20_MASK = np.zeros(256, bool)
for _c in AA20:
    _AA20_MASK[ord(_c)] = True
_CODE_CACHE = {}


def _code_arrays(code):
    """64-entry arrays for one genetic code: translated aa byte (0 = stop/none),
    start mask, stop set, reassigned mask. None if the code is unknown."""
    code = int(code)
    if code not in _CODE_CACHE:
        try:
            forward, starts, stops = table_for(code)
        except Exception:
            _CODE_CACHE[code] = None
            return None
        reass = reassigned_codons(code)
        aa = np.zeros(64, np.uint8); st = np.zeros(64, bool); re_ = np.zeros(64, bool)
        for i, cod in enumerate(_IDX2CODON):
            if cod in forward:
                aa[i] = ord(forward[cod])
            st[i] = cod in starts; re_[i] = cod in reass
        _CODE_CACHE[code] = (aa, st, frozenset(stops), re_)
    return _CODE_CACHE[code]


_DENSE_LIMIT = 1 << 25   # max bins per table for bincount counting (~256 MB int64)


class _Acc:
    """Counts local int64 keys. Dense bincount when the key space is small
    (the normal case), sort-reduce otherwise. Integer counts, so both are exact."""
    def __init__(self, space):
        self.dense = space <= _DENSE_LIMIT
        self.space = space
        self.cnt = np.zeros(space, np.int64) if self.dense else None
        self.ka = None if self.dense else KeyAcc()

    def add(self, keys):
        if self.dense:
            self.cnt += np.bincount(keys, minlength=self.space)
        else:
            self.ka.add(keys)

    def result(self):
        if self.dense:
            k = np.flatnonzero(self.cnt); return k.astype(np.int64), self.cnt[k]
        self.ka.compact(); return self.ka.k, self.ka.c


def pass2_worker(job):
    """Each row group is decoded as numpy arrays (Python touches each ROW once,
    never each codon), and counted into a dense local key space that is mapped
    back to the global int64 keys at the end. Output is byte-identical to the
    per-codon version."""
    (infile, rg, out, lookup_file, ngroups_file, conf_low, conf_high, width,
     ramp_window, dom_file, drop_reassigned, pw_size, pw_span) = job
    dom_map = _load_dominant_map(dom_file)
    gvocab = json.loads(Path(ngroups_file).read_text())
    gidx = {g: i for i, g in enumerate(gvocab)}; NG = len(gvocab)
    nwin = -(-pw_span // pw_size); NPW = 2 + 2 * nwin

    pf = pq.ParquetFile(infile)
    tab = pf.read_row_group(rg, columns=BASE_COLS, use_threads=False)
    qc = Counter()
    keep = dict(cds=[], prot=[], ss=[], conf=[], scg=[], code=[])
    scg_index = {}
    for cds, protein, species, code, group, molecule, ss3, conf in normalized_strings(tab):
        qc["rows_seen"] += 1
        if not species or code is None or ss3 is None or conf is None or not protein:
            qc["rows_missing_ss_or_key"] += 1; continue
        if dom_map is not None:
            dcode = dom_map.get(species)
            if dcode is None:
                qc["species_missing_from_dominant_map"] += 1; continue
            if int(code) != int(dcode):
                qc["rows_dropped_non_dominant_genetic_code"] += 1; continue
        pc = protein.upper().rstrip("*")
        if len(ss3) != len(pc) or len(conf) != len(ss3):
            qc["rows_length_mismatch"] += 1; continue
        if ss3.translate(_DEL_HEC):
            qc["rows_bad_ss_alphabet"] += 1; continue
        g = gidx.get(group or "")
        if g is None:
            qc["rows_group_not_in_vocab"] += 1; continue
        # protein_codons() row-level gates
        if not cds:
            continue
        cu = cds.upper()
        if len(cu) % 3 or len(cu) < 6 or cu.translate(_DEL_ACGT):
            continue
        ca = _code_arrays(code)
        if ca is None or cu[-3:] not in ca[2] or len(cu) // 3 - 1 != len(pc):
            continue
        key = (species, int(code), g)
        if key not in scg_index:
            scg_index[key] = len(scg_index)
        keep["cds"].append(cu[:-3]); keep["prot"].append(pc); keep["ss"].append(ss3)
        keep["conf"].append(conf if isinstance(conf, (bytes, bytearray)) else bytes(conf))
        keep["scg"].append(scg_index[key]); keep["code"].append(int(code))
    del tab

    res = {t: (np.empty(0, np.int64), np.empty(0, np.int64)) for t in TABLES}
    if keep["prot"]:
        # Local id = one (family member, group) pair present in this row group.
        species_here = sorted({k[0] for k in scg_index})
        lk = pq.read_table(lookup_file, filters=[("Species", "in", species_here)]).to_pandas()
        want = pd.DataFrame([(k[0], k[1], k[2], i) for k, i in scg_index.items()],
                            columns=["Species", "GeneticCode", "grp", "scg"])
        lk = lk.merge(want, on=["Species", "GeneticCode"], how="inner").reset_index(drop=True)
        NL = max(1, len(lk))
        loc_fam = lk.fam_id.to_numpy(np.int64); loc_grp = lk.grp.to_numpy(np.int64)
        loc_rare = lk.IsRare.to_numpy(np.int64)
        FAM = np.full((len(scg_index), 64), -1, np.int64); alt = {}
        if len(lk):
            cidx = (_B2I[np.frombuffer("".join(lk.Codon).encode(), np.uint8)]
                    .astype(np.int64).reshape(-1, 3) @ np.array([16, 4, 1]))
            for i, (s_, c_, a_, g_) in enumerate(zip(lk.scg.to_numpy(), cidx,
                                                     lk.AminoAcid.to_numpy(), lk.GeneticCode.to_numpy())):
                ca = _code_arrays(g_)
                if ca is not None and ca[0][c_] == ord(a_):
                    FAM[s_, c_] = i
                else:
                    alt[(int(s_), int(c_), a_)] = i      # e.g. M/TTG alternative start
        del lk
        accs = dict(struct=_Acc(NL * N_SS * N_LOC * N_CB * N_RZ), len=_Acc(NL * N_RZ * N_LB),
                    dec=_Acc(NL * N_DEC), pw=_Acc(NL * NPW),
                    desc=_Acc(NG * 2 * N_SS * N_LOC * N_CB * N_RZ * N_LB))
        codes_all = np.array(keep["code"]); ucodes = np.unique(codes_all)
        AAT = np.stack([_code_arrays(c)[0] for c in ucodes])
        STT = np.stack([_code_arrays(c)[1] for c in ucodes])
        RET = np.stack([_code_arrays(c)[3] for c in ucodes])
        cpos_all = np.searchsorted(ucodes, codes_all)
        scg_all = np.asarray(keep["scg"], np.int64)
        plen_all = np.fromiter((len(p) for p in keep["prot"]), np.int64, len(keep["prot"]))

        # chunk rows so temporaries stay ~ a few hundred MB per worker
        csum = np.cumsum(plen_all); nrows = len(plen_all); r0 = 0
        while r0 < nrows:
            base_c = csum[r0 - 1] if r0 else 0
            r1 = int(np.searchsorted(csum, base_c + 4_000_000, side="right")); r1 = max(r1, r0 + 1)
            sl = slice(r0, r1); r0 = r1
            plen = plen_all[sl]; nrow = len(plen)
            off = np.concatenate(([0], np.cumsum(plen)))
            row = np.repeat(np.arange(nrow), plen); pos = np.arange(off[-1]) - off[row]
            cb_ = _B2I[np.frombuffer("".join(keep["cds"][sl]).encode(), np.uint8)].astype(np.int64)
            cod = cb_[0::3] * 16 + cb_[1::3] * 4 + cb_[2::3]; del cb_
            aa = np.frombuffer("".join(keep["prot"][sl]).encode("latin-1", "replace"), np.uint8)
            ss_all = SS_LUT[np.frombuffer("".join(keep["ss"][sl]).encode(), np.uint8)].astype(np.int64)
            cf_all = np.frombuffer(b"".join(keep["conf"][sl]), np.uint8).astype(np.int64)
            rc = cpos_all[sl][row]
            tr = AAT[rc, cod]; aa20 = _AA20_MASK[aa]
            match = aa20 & (tr == aa)
            altst = aa20 & ~match & (pos == 0) & (aa == ord("M")) & STT[rc, cod]
            isre = RET[rc, cod]
            valid = match | altst
            if drop_reassigned:
                valid &= ~isre
            scr = scg_all[sl][row]
            lid = np.where(match, FAM[scr, cod], -1)
            for i in np.flatnonzero(altst & valid):
                lid[i] = alt.get((int(scr[i]), int(cod[i]), chr(aa[i])), -1)
            qc["codons_below_family_min"] += int((valid & (lid < 0)).sum())
            sel = valid & (lid >= 0)
            if not drop_reassigned:
                nre = int((sel & isre).sum())
                if nre:
                    qc["reassigned_codons_kept"] += nre
            # structural location over concatenated SS, runs broken at row edges
            n = len(ss_all)
            brk = np.ones(n, bool); brk[1:] = ss_all[1:] != ss_all[:-1]; brk[off[:-1]] = True
            rs = np.flatnonzero(brk); rend = np.append(rs[1:], n); L = rend - rs
            rid = np.repeat(np.arange(len(rs)), L); ar = np.arange(n)
            o = ar - rs[rid]; e = rend[rid] - 1 - ar; Lp = L[rid]
            w = np.minimum(width, np.maximum(1, Lp // 2))
            loc = np.where(ss_all == 2, 0, np.where(Lp == 1, 4, np.where(e < w, 3, np.where(
                o < w, 2, np.where(Lp <= 2 * w, 5, 1)))))
            del brk, rid, ar, o, e, Lp, w
            nper = np.bincount(row[sel], minlength=nrow)
            qc["rows_analyzed"] += int((nper > 0).sum()); qc["codons_analyzed"] += int(sel.sum())
            row = row[sel]; pos = pos[sel]; lid = lid[sel]; P = plen[row]
            ssv = ss_all[sel]; locv = loc[sel]; cf = cf_all[sel]
            cbv = np.where(cf >= conf_high, 2, np.where(cf <= conf_low, 0, 1))
            rz = np.where(P < 2 * ramp_window, 0,
                          np.where(pos < ramp_window, 1, np.where(pos >= P - ramp_window, 2, 3)))
            pw = np.where(P < 2 * pw_span, 0,
                          np.where(pos < pw_span, 2 + pos // pw_size,
                                   np.where(pos >= P - pw_span, 2 + nwin + (P - 1 - pos) // pw_size, 1)))
            lb = np.where(P < 200, 0, np.where(P < 400, 1, np.where(P < 800, 2, 3)))
            dec = np.minimum(9, (10 * pos) // np.maximum(1, P))
            accs["struct"].add((((lid * N_SS + ssv) * N_LOC + locv) * N_CB + cbv) * N_RZ + rz)
            accs["len"].add((lid * N_RZ + rz) * N_LB + lb)
            accs["dec"].add(lid * N_DEC + dec)
            accs["pw"].add(lid * NPW + pw)
            grp = loc_grp[lid]; rare = loc_rare[lid]
            accs["desc"].add((((((grp * 2 + rare) * N_SS + ssv) * N_LOC + locv)
                               * N_CB + cbv) * N_RZ + rz) * N_LB + lb)

        def to_global(k, inner):
            # local key = lid * inner + rest  ->  global key = (fam*NG + grp) * inner + rest
            lid_ = k // inner
            return (loc_fam[lid_] * NG + loc_grp[lid_]) * inner + k % inner
        inners = dict(struct=N_SS * N_LOC * N_CB * N_RZ, len=N_RZ * N_LB, dec=N_DEC, pw=NPW)
        for t in TABLES:
            k, c = accs[t].result()
            if t in inners:
                k = to_global(k, inners[t])
            o_ = np.argsort(k); res[t] = (k[o_], c[o_])
    arrs = {}
    for t in TABLES:
        arrs[f"{t}_k"], arrs[f"{t}_c"] = res[t]
    tmp = str(out) + ".tmp.npz"
    np.savez(tmp, **arrs)
    os.replace(tmp, out)
    return rg, dict(qc)

# ---------------------------------------------------------------------------
# Combine compact pass-2 parts (int64 keys, no pandas until the very end)
# ---------------------------------------------------------------------------

def _reduce_chunk(job):
    paths, out = job
    res = {}
    for t in TABLES:
        ks, cs = [], []
        for p in paths:
            with np.load(p) as z:
                ks.append(z[f"{t}_k"]); cs.append(z[f"{t}_c"])
        res[f"{t}_k"], res[f"{t}_c"] = reduce_kc(np.concatenate(ks), np.concatenate(cs))
    np.savez(out, **res)
    return out


def combine_compact(paths, workers, workdir):
    tmpdir = Path(workdir) / "_combine_compact"
    shutil.rmtree(tmpdir, ignore_errors=True); tmpdir.mkdir(parents=True)
    n = max(1, min(workers, len(paths)))
    # contiguous chunks: row groups are species-ordered, so partials barely overlap
    chunks = [list(c) for c in np.array_split(np.array(paths, dtype=object), n) if len(c)]
    jobs = [([str(p) for p in c], str(tmpdir / f"part_{i:04d}.npz")) for i, c in enumerate(chunks)]
    parts = []
    with ProcessPoolExecutor(max_workers=n) as ex:
        fut = [ex.submit(_reduce_chunk, j) for j in jobs]
        with tqdm(total=len(fut), desc="Combining pass2 parts", position=1,
                  leave=False, unit="chunk") as bar:
            for f in as_completed(fut):
                parts.append(f.result()); bar.update(1)
    out = {}
    for t in TABLES:
        ks, cs = [], []
        for p in parts:
            with np.load(p) as z:
                ks.append(z[f"{t}_k"]); cs.append(z[f"{t}_c"])
        out[t] = reduce_kc(np.concatenate(ks), np.concatenate(cs))
        del ks, cs
    shutil.rmtree(tmpdir, ignore_errors=True)
    return out


def _peel(k, *sizes):
    """Split a mixed-radix key into components, innermost first."""
    comps = []
    for s in sizes:
        comps.append(k % s); k = k // s
    return comps, k


def _cat(codes, labels):
    return pd.Categorical.from_codes(np.asarray(codes, dtype=np.int64), categories=labels)


def decode_tables(kc, lookup, gvocab, pw_size, pw_span):
    """Turn int64 keys back into the categorical DataFrames make_results() expects."""
    NG = len(gvocab)
    nwin = -(-pw_span // pw_size); NPW = 2 + 2 * nwin
    lk = lookup.sort_values("fam_id").reset_index(drop=True)
    sp_codes, sp_labels = pd.factorize(lk.Species, sort=True)
    aa_codes, aa_labels = pd.factorize(lk.AminoAcid, sort=True)
    cd_codes, cd_labels = pd.factorize(lk.Codon, sort=True)
    gc = lk.GeneticCode.to_numpy(np.int16); rare = lk.IsRare.to_numpy(np.int8)
    grp_labels = list(gvocab)

    def fam_cols(fam, grp, with_codon=True):
        d = {"Species": _cat(sp_codes[fam], sp_labels), "GeneticCode": gc[fam],
             "Group": _cat(grp, grp_labels), "AminoAcid": _cat(aa_codes[fam], aa_labels)}
        if with_codon:
            d["Codon"] = _cat(cd_codes[fam], cd_labels)
        d["IsRare"] = rare[fam]
        return d

    def disorder(ss, cb):
        dp = np.full(len(ss), 2, np.int64)
        dp[(ss == 2) & (cb == 0)] = 0; dp[(ss == 2) & (cb == 2)] = 1
        return _cat(dp, ["low_confidence_coil_proxy", "high_confidence_coil", "other"])

    T = {}
    # struct -> aa-level structure table (Codon summed out) + codon table (ConfBin summed out)
    k, c = kc["struct"]
    (rz, cb, loc, ss, grp), fam = _peel(k, N_RZ, N_CB, N_LOC, N_SS, NG)
    # aa-level: re-key with an (Species,GC,AA,IsRare) id instead of fam
    aafam_codes = lk.groupby(["Species", "GeneticCode", "AminoAcid", "IsRare"],
                             sort=False, observed=True).ngroup().to_numpy(np.int64)
    aafam_rep = np.zeros(aafam_codes.max() + 1, np.int64)
    aafam_rep[aafam_codes] = np.arange(len(aafam_codes))   # any representative fam per aafam
    a = aafam_codes[fam].astype(np.int64)
    k2, c2 = reduce_kc(((((a * NG + grp) * N_SS + ss) * N_LOC + loc) * N_CB + cb) * N_RZ + rz, c)
    (rz2, cb2, loc2, ss2, grp2), a2 = _peel(k2, N_RZ, N_CB, N_LOC, N_SS, NG)
    rep = aafam_rep[a2]
    d = fam_cols(rep, grp2, with_codon=False)
    d.update(SS3=_cat(ss2, SS_LABELS), StructLoc=_cat(loc2, LOC_LABELS),
             ConfBin=_cat(cb2, CB_LABELS), DisorderProxy=disorder(ss2, cb2),
             RampZone=_cat(rz2, RZ_LABELS), Count=c2)
    T["struct"] = pd.DataFrame(d)
    del k2, c2, d
    k3, c3 = reduce_kc((((fam * NG + grp) * N_SS + ss) * N_LOC + loc) * N_RZ + rz, c)
    (rz3, loc3, ss3, grp3), fam3 = _peel(k3, N_RZ, N_LOC, N_SS, NG)
    d = fam_cols(fam3, grp3)
    d.update(SS3=_cat(ss3, SS_LABELS), StructLoc=_cat(loc3, LOC_LABELS),
             RampZone=_cat(rz3, RZ_LABELS), Count=c3)
    T["codon"] = pd.DataFrame(d)
    del k, c, k3, c3, d, rz, cb, loc, ss, grp, fam

    k, c = kc["len"]
    (lb, rz, grp), fam = _peel(k, N_LB, N_RZ, NG)
    d = fam_cols(fam, grp); d.update(RampZone=_cat(rz, RZ_LABELS), LenBin=_cat(lb, LB_LABELS), Count=c)
    T["len"] = pd.DataFrame(d)

    k, c = kc["dec"]
    (dec, grp), fam = _peel(k, N_DEC, NG)
    d = fam_cols(fam, grp); d.update(PositionDecile=dec.astype(np.int8), Count=c)
    T["dec"] = pd.DataFrame(d)

    k, c = kc["pw"]
    (pw, grp), fam = _peel(k, NPW, NG)
    d = fam_cols(fam, grp); d.update(PosWindow=_cat(pw, pw_labels(pw_size, pw_span)), Count=c)
    T["pw"] = pd.DataFrame(d)

    k, c = kc["desc"]
    (lb, rz, cb, loc, ss, rr), grp = _peel(k, N_LB, N_RZ, N_CB, N_LOC, N_SS, 2)
    T["desc"] = pd.DataFrame(dict(Group=_cat(grp, grp_labels), SS3=_cat(ss, SS_LABELS),
                                  StructLoc=_cat(loc, LOC_LABELS), ConfBin=_cat(cb, CB_LABELS),
                                  DisorderProxy=disorder(ss, cb), RampZone=_cat(rz, RZ_LABELS),
                                  LenBin=_cat(lb, LB_LABELS), IsRare=rr.astype(np.int8), Count=c))
    return T

# ---------------------------------------------------------------------------
# Job dispatch + parallel combine (pass 1 only; pass 2 uses combine_compact)
# ---------------------------------------------------------------------------

def run_jobs(fn, jobs, workers, desc="Processing", position=1):
    qc = Counter(); failed = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fut = {ex.submit(fn, j): j for j in jobs}
        with tqdm(total=len(jobs), desc=desc, position=position, leave=False, unit="rg") as bar:
            for f in as_completed(fut):
                try:
                    rg, q = f.result(); qc.update(q)
                    bar.set_postfix_str(f"last rg={rg}")
                except Exception as e:
                    failed.append((fut[f][1], repr(e), traceback.format_exc()))
                bar.update(1)
    if failed:
        raise RuntimeError("Worker failures:\n" + "\n".join(map(str, failed[:5])))
    return qc


def _map_partition(job):
    paths, groupcols, n_buckets, shuffle_dir, task_id = job
    frames = [pd.read_parquet(p) for p in paths if Path(p).exists()]
    if not frames:
        return task_id
    df = pd.concat(frames, ignore_index=True).groupby(groupcols, observed=True, as_index=False).Count.sum()
    if df.empty:
        return task_id
    h = (pd.util.hash_pandas_object(df[groupcols], index=False).to_numpy() % n_buckets)
    for b in np.unique(h):
        sub = df[h == b]
        outdir = Path(shuffle_dir) / f"bucket_{int(b):04d}"
        outdir.mkdir(parents=True, exist_ok=True)
        sub.to_parquet(outdir / f"task_{task_id:05d}.parquet", index=False,
                       engine="pyarrow", compression="zstd")
    return task_id


def _reduce_bucket(job):
    bucket_dir, groupcols = job
    files = list(Path(bucket_dir).glob("*.parquet"))
    if not files:
        return pd.DataFrame(columns=groupcols + ["Count"])
    frames = [pd.read_parquet(f) for f in files]
    return pd.concat(frames, ignore_index=True).groupby(groupcols, observed=True, as_index=False).Count.sum()


def combine_parts(paths, groupcols, workers, workdir, desc="Combining parts", position=1):
    existing = [p for p in paths if Path(p).exists()]
    if not existing:
        return pd.DataFrame(columns=groupcols + ["Count"])
    n_chunks = max(1, min(workers, len(existing)))
    chunks = [existing[i::n_chunks] for i in range(n_chunks)]
    n_buckets = max(1, workers)
    shuffle_dir = Path(workdir) / f"_shuffle_{'_'.join(groupcols)[:40]}"
    if shuffle_dir.exists():
        shutil.rmtree(shuffle_dir)
    shuffle_dir.mkdir(parents=True, exist_ok=True)
    map_jobs = [(chunk, groupcols, n_buckets, str(shuffle_dir), i)
                for i, chunk in enumerate(chunks) if chunk]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fut = {ex.submit(_map_partition, j): j for j in map_jobs}
        with tqdm(total=len(map_jobs), desc=f"{desc} (map+partition)", position=position,
                  leave=False, unit="chunk") as bar:
            for f in as_completed(fut):
                f.result(); bar.update(1)
    bucket_dirs = sorted(shuffle_dir.glob("bucket_*"))
    reduce_jobs = [(str(bd), groupcols) for bd in bucket_dirs]
    partials = []
    if reduce_jobs:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fut = {ex.submit(_reduce_bucket, j): j for j in reduce_jobs}
            with tqdm(total=len(reduce_jobs), desc=f"{desc} (parallel reduce)",
                      position=position, leave=False, unit="bucket") as bar:
                for f in as_completed(fut):
                    partials.append(f.result()); bar.update(1)
    shutil.rmtree(shuffle_dir, ignore_errors=True)
    if not partials:
        return pd.DataFrame(columns=groupcols + ["Count"])
    return pd.concat(partials, ignore_index=True)

# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def bh(p):
    p = np.asarray(p, float); q = np.full(len(p), np.nan); ok = np.isfinite(p)
    x = p[ok]; n = len(x)
    if not n:
        return q
    order = np.argsort(x); ranked = x[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    qo = np.empty(n); qo[order] = np.minimum(ranked, 1); q[ok] = qo
    return q


def mh_logor(tabs, correction=0.5):
    """Mantel-Haenszel common log-OR with a Robins-Breslow-Greenland SE.

    RBG is used instead of a naive inverse-variance SE because many strata are
    sparse; RBG stays valid under both large-strata and sparse-data asymptotics.
    Returns NaN SE when the estimate is degenerate (all-zero margin), which the
    caller must drop rather than emit."""
    tabs = [(a, b, c, d) for (a, b, c, d) in tabs if (a + b) > 0 and (c + d) > 0]
    k = len(tabs)
    if k == 0:
        return dict(k=0, logor=np.nan, se=np.nan, n_events=0, n_total=0)
    R = S = 0.0; PR = PSQR = QS = 0.0
    n_total = 0; n_events = 0
    for a, b, c, d in tabs:
        n = a + b + c + d
        if n <= 0:
            continue
        n_total += n; n_events += a + c
        r = a * d / n; s = b * c / n
        P = (a + d) / n; Q = (b + c) / n
        R += r; S += s
        PR += P * r; QS += Q * s; PSQR += P * s + Q * r
    if R <= 0 or S <= 0:
        # Fall back to a continuity-corrected inverse-variance estimate so a
        # genuinely extreme-but-real effect is not silently dropped.
        logs = []; ws = []
        for a, b, c, d in tabs:
            aa, bb, cc, dd = (x + correction for x in (a, b, c, d))
            logs.append(math.log((aa * dd) / (bb * cc)))
            ws.append(1.0 / sum(1.0 / x for x in (aa, bb, cc, dd)))
        if not ws or sum(ws) <= 0:
            return dict(k=k, logor=np.nan, se=np.nan, n_events=n_events, n_total=n_total)
        w = np.array(ws); l = np.array(logs)
        mu = float(np.sum(w * l) / w.sum())
        return dict(k=k, logor=mu, se=float(math.sqrt(1.0 / w.sum())),
                    n_events=n_events, n_total=n_total)
    logor = math.log(R / S)
    var = PR / (2 * R * R) + PSQR / (2 * R * S) + QS / (2 * S * S)
    se = math.sqrt(var) if var > 0 else np.nan
    return dict(k=k, logor=logor, se=se, n_events=n_events, n_total=n_total)


def cmh_p(tabs):
    """Classical CMH chi-square p-value. Retained ONLY as a secondary,
    codon-level diagnostic; it is driven by total codon count and is not the
    primary inferential quantity."""
    num = 0.0; var = 0.0
    for a, b, c, d in tabs:
        n = a + b + c + d
        if n <= 1:
            continue
        num += a - ((a + b) * (a + c) / n)
        var += ((a + b) * (c + d) * (a + c) * (b + d)) / ((n ** 2) * (n - 1))
    if var <= 0:
        return np.nan
    stat = num ** 2 / var
    return max(float(chi2.sf(stat, 1)), P_FLOOR)


def dersimonian_laird(logors, ses):
    """Random-effects meta-analysis across species. Returns the RE mean, its CI,
    tau^2, I^2 and a 95% PREDICTION interval. The prediction interval is the
    honest summary of a cross-species effect: it answers 'where would a new
    species land', not 'how precisely did we pin down the average'."""
    l = np.asarray(logors, float); s = np.asarray(ses, float)
    ok = np.isfinite(l) & np.isfinite(s) & (s > 0)
    l = l[ok]; s = s[ok]; k = len(l)
    out = dict(k=k, mu=np.nan, se=np.nan, ci_low=np.nan, ci_high=np.nan,
               tau2=np.nan, i2=np.nan, pi_low=np.nan, pi_high=np.nan, p=np.nan)
    if k == 0:
        return out
    v = s ** 2; w = 1.0 / v
    mu_f = float(np.sum(w * l) / w.sum())
    Q = float(np.sum(w * (l - mu_f) ** 2))
    C = float(w.sum() - np.sum(w ** 2) / w.sum())
    tau2 = max(0.0, (Q - (k - 1)) / C) if (k > 1 and C > 0) else 0.0
    wr = 1.0 / (v + tau2)
    mu = float(np.sum(wr * l) / wr.sum())
    se = float(math.sqrt(1.0 / wr.sum()))
    i2 = max(0.0, (Q - (k - 1)) / Q) * 100 if (k > 1 and Q > 0) else 0.0
    out.update(mu=mu, se=se, ci_low=mu - 1.96 * se, ci_high=mu + 1.96 * se,
               tau2=tau2, i2=i2, p=max(float(2 * norm.sf(abs(mu / se))), P_FLOOR) if se > 0 else np.nan)
    if k > 2:
        tcrit = float(tdist.ppf(0.975, k - 2))
        half = tcrit * math.sqrt(tau2 + se ** 2)
        out.update(pi_low=mu - half, pi_high=mu + half)
    return out


def species_level_summary(sp_logor, sp_se, sp_species, delta, n_boot, rng):
    """The core inference. Given one logOR per species, produce every
    statistic the paper should actually report.

    Primary p-value: Wilcoxon signed-rank on the per-species logORs (n = species).
    Supporting: exact sign test on direction, bootstrap CI on the median,
    random-effects pooled OR with prediction interval, and a minimum-effect
    test against `delta`."""
    l = np.asarray(sp_logor, float); s = np.asarray(sp_se, float)
    sp = np.asarray(sp_species, object)
    ok = np.isfinite(l) & np.isfinite(s) & (s > 0)
    l = l[ok]; s = s[ok]; sp = sp[ok]
    k = len(l)
    res = dict(n_species=k, median_logor=np.nan, mean_logor=np.nan,
               sd_logor=np.nan, iqr_low=np.nan, iqr_high=np.nan,
               frac_species_positive=np.nan, sign_test_p=np.nan,
               wilcoxon_p=np.nan, boot_ci_low=np.nan, boot_ci_high=np.nan,
               or_random=np.nan, ci_random_low=np.nan, ci_random_high=np.nan,
               pi_low=np.nan, pi_high=np.nan, tau2=np.nan, i2=np.nan,
               re_p=np.nan, p_min_effect=np.nan, exceeds_min_effect=False,
               or_genus_random=np.nan, n_genera=0, genus_ci_low=np.nan,
               genus_ci_high=np.nan, genus_frac_positive=np.nan)
    if k == 0:
        return res
    res["median_logor"] = float(np.median(l))
    res["mean_logor"] = float(np.mean(l))
    res["sd_logor"] = float(np.std(l, ddof=1)) if k > 1 else np.nan
    res["iqr_low"] = float(np.percentile(l, 25))
    res["iqr_high"] = float(np.percentile(l, 75))
    npos = int(np.sum(l > 0)); nnz = int(np.sum(l != 0))
    res["frac_species_positive"] = npos / k
    if nnz > 0:
        res["sign_test_p"] = max(float(binomtest(npos, nnz, 0.5).pvalue), P_FLOOR)
    if k >= 6:
        try:
            res["wilcoxon_p"] = max(float(wilcoxon(l, zero_method="wilcox",
                                                   alternative="two-sided").pvalue), P_FLOOR)
        except Exception:
            res["wilcoxon_p"] = res["sign_test_p"]
    else:
        res["wilcoxon_p"] = res["sign_test_p"]
    if k > 1 and n_boot > 0:
        idx = rng.integers(0, k, size=(min(n_boot, 5000), k))
        meds = np.median(l[idx], axis=1)
        res["boot_ci_low"] = float(np.percentile(meds, 2.5))
        res["boot_ci_high"] = float(np.percentile(meds, 97.5))
    dl = dersimonian_laird(l, s)
    res.update(or_random=math.exp(dl["mu"]) if np.isfinite(dl["mu"]) else np.nan,
               ci_random_low=math.exp(dl["ci_low"]) if np.isfinite(dl["ci_low"]) else np.nan,
               ci_random_high=math.exp(dl["ci_high"]) if np.isfinite(dl["ci_high"]) else np.nan,
               pi_low=math.exp(dl["pi_low"]) if np.isfinite(dl["pi_low"]) else np.nan,
               pi_high=math.exp(dl["pi_high"]) if np.isfinite(dl["pi_high"]) else np.nan,
               tau2=dl["tau2"], i2=dl["i2"], re_p=dl["p"])
    # Minimum-effect test: is |mu| credibly LARGER than the smallest effect
    # size worth caring about? This is the direct rebuttal to "p=0 only because
    # n is astronomical".
    if np.isfinite(dl["mu"]) and np.isfinite(dl["se"]) and dl["se"] > 0:
        z = (abs(dl["mu"]) - delta) / dl["se"]
        res["p_min_effect"] = max(float(norm.sf(z)), P_FLOOR)
        res["exceeds_min_effect"] = bool(res["p_min_effect"] < 0.05)
    # Genus-collapsed sensitivity analysis (phylogenetic non-independence).
    genera = np.array([str(x).split()[0] if x else "" for x in sp], dtype=object)
    gdf = pd.DataFrame(dict(genus=genera, logor=l, se=s))
    gdf = gdf[gdf.genus != ""]
    if len(gdf):
        g = gdf.groupby("genus").agg(logor=("logor", "mean"),
                                     se=("se", lambda x: float(np.sqrt(np.mean(np.square(x)) / len(x)))))
        gdl = dersimonian_laird(g.logor.values, g.se.values)
        res["n_genera"] = int(len(g))
        res["genus_frac_positive"] = float(np.mean(g.logor.values > 0))
        if np.isfinite(gdl["mu"]):
            res["or_genus_random"] = math.exp(gdl["mu"])
            res["genus_ci_low"] = math.exp(gdl["ci_low"])
            res["genus_ci_high"] = math.exp(gdl["ci_high"])
    return res

# ---------------------------------------------------------------------------
# Table construction
# ---------------------------------------------------------------------------

def _eq(series, val):
    """Fast equality on categorical columns (compares int codes, not strings)."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        cats = series.cat.categories
        if val not in cats:
            return np.zeros(len(series), bool)
        return series.cat.codes.to_numpy() == cats.get_loc(val)
    return series.to_numpy() == val


def _strata_prep(x, strat):
    """Stratum id per row (sorted like groupby) and the species of each stratum."""
    if x.empty:
        return np.empty(0, np.int64), 0, np.empty(0, object)
    gid = x.groupby(strat, observed=True, sort=True).ngroup().to_numpy().astype(np.int64)
    G = int(gid.max()) + 1
    _, first = np.unique(gid, return_index=True)
    sp = np.asarray(x.Species.to_numpy(), dtype=object)[first]
    return gid, G, sp


def _strata_from(x, mask, prep, feature, level, flag_col, min_context):
    """Same {species: [(a,b,c,d), ...]} as groupby().unstack().iterrows() on x[mask]:
    strata in sorted order, Python ints. a/b = level & flag 1/0, c/d = reference & flag 1/0."""
    gid, G, sp = prep
    if G == 0 or not mask.any():
        return {}
    g = gid[mask]
    cell = (np.where(_eq(x[feature], level)[mask], 0, 2)
            + (1 - x[flag_col].to_numpy()[mask].astype(np.int64)))
    M = np.bincount(g * 4 + cell, weights=x.Count.to_numpy(np.float64)[mask],
                    minlength=G * 4).reshape(G, 4).astype(np.int64)
    present = np.bincount(g, minlength=G) > 0
    ok = present & ((M[:, 0] + M[:, 1]) >= min_context) & ((M[:, 2] + M[:, 3]) >= min_context)
    out = {}
    for s_, row in zip(sp[ok].tolist(), M[ok].tolist()):
        out.setdefault(s_, []).append(tuple(row))
    return out


def _strata_tables(x, strat, feature, level, flag_col, min_context):
    return _strata_from(x, np.ones(len(x), bool), _strata_prep(x, strat), feature, level,
                        flag_col, min_context)


_GROUP_CACHE = {}


def _group_slice(df, group, strat):
    key = (id(df), group, tuple(strat))
    if key not in _GROUP_CACHE:
        x = df[_eq(df.Group, group)].reset_index(drop=True)
        _GROUP_CACHE[key] = (x, _strata_prep(x, strat))
    return _GROUP_CACHE[key]


def build_species_tables(df, group, feature, level, reference, min_context,
                         aa_stratified=True, restrict=None, use_cache=True):
    """Return {species: [(a,b,c,d), ...]} where each inner table is one
    (Species, GeneticCode, AminoAcid) stratum. Keeping the species key lets us
    compute a within-species MH effect and then treat SPECIES as the unit of
    replication, which is the whole point of the species-level design."""
    strat = ["Species", "GeneticCode", "AminoAcid"] if aa_stratified else ["Species", "GeneticCode"]
    if not use_cache:
        x = df[df.Group == group]
        if restrict is not None:
            col, val = restrict
            x = x[x[col] == val]
        x = x[(x[feature] == level) | (x[feature] == reference)]
        return _strata_tables(x, strat, feature, level, "IsRare", min_context)
    x, prep = _group_slice(df, group, strat)
    mask = _eq(x[feature], level) | _eq(x[feature], reference)
    if restrict is not None:
        mask &= _eq(x[restrict[0]], restrict[1])
    return _strata_from(x, mask, prep, feature, level, "IsRare", min_context)


def species_effect_frame(sp_tables):
    """Collapse each species' strata to a single MH logOR + RBG SE."""
    recs = []
    for sp, tabs in sp_tables.items():
        m = mh_logor(tabs)
        if not np.isfinite(m["logor"]) or not np.isfinite(m["se"]) or m["se"] <= 0:
            continue
        recs.append(dict(Species=sp, logor=m["logor"], se=m["se"], n_strata=m["k"],
                         n_events=m["n_events"], n_codons=m["n_total"]))
    return pd.DataFrame.from_records(recs) if recs else pd.DataFrame(
        columns=["Species", "logor", "se", "n_strata", "n_events", "n_codons"])


def flat_tables(sp_tables):
    return [t for tabs in sp_tables.values() for t in tabs]

# ---------------------------------------------------------------------------
# Result row assembly
# ---------------------------------------------------------------------------

RESULT_COLS = ["record_type", "family", "hypothesis", "Group", "AminoAcid", "Codon",
               "feature", "level", "reference", "metric", "value", "ci_low", "ci_high",
               "pi_low", "pi_high", "median_logor", "sd_logor", "iqr_low", "iqr_high",
               "n_species", "n_genera", "n_strata", "n_codons",
               "frac_species_positive", "genus_frac_positive",
               "or_genus_random", "genus_ci_low", "genus_ci_high",
               "tau2", "i2", "p_value", "sign_test_p", "re_p",
               "p_value_cmh_codonlevel", "p_min_effect", "exceeds_min_effect",
               "boot_ci_low", "boot_ci_high", "notes"]


def make_row(family, hypothesis, group, stats, cmh, n_strata, n_codons,
             aa="ALL", codon="ALL", feature="", level="", reference="", notes=""):
    return dict(record_type="test", family=family, hypothesis=hypothesis, Group=group,
                AminoAcid=aa, Codon=codon, feature=feature, level=str(level),
                reference=str(reference), metric="random_effects_odds_ratio",
                value=stats["or_random"], ci_low=stats["ci_random_low"],
                ci_high=stats["ci_random_high"], pi_low=stats["pi_low"],
                pi_high=stats["pi_high"], median_logor=stats["median_logor"],
                sd_logor=stats["sd_logor"], iqr_low=stats["iqr_low"],
                iqr_high=stats["iqr_high"], n_species=stats["n_species"],
                n_genera=stats["n_genera"], n_strata=n_strata, n_codons=n_codons,
                frac_species_positive=stats["frac_species_positive"],
                genus_frac_positive=stats["genus_frac_positive"],
                or_genus_random=stats["or_genus_random"],
                genus_ci_low=stats["genus_ci_low"], genus_ci_high=stats["genus_ci_high"],
                tau2=stats["tau2"], i2=stats["i2"],
                p_value=stats["wilcoxon_p"], sign_test_p=stats["sign_test_p"],
                re_p=stats["re_p"], p_value_cmh_codonlevel=cmh,
                p_min_effect=stats["p_min_effect"],
                exceeds_min_effect=stats["exceeds_min_effect"],
                boot_ci_low=stats["boot_ci_low"], boot_ci_high=stats["boot_ci_high"],
                notes=notes)

# ---------------------------------------------------------------------------
# Hypothesis definitions
# ---------------------------------------------------------------------------

STRUCTURE_CONTRASTS = [
    ("SS3", "H", "C", "rare_structure_helix_vs_coil"),
    ("SS3", "E", "C", "rare_structure_strand_vs_coil"),
    ("SS3", "H", "E", "rare_structure_helix_vs_strand"),
    ("StructLoc", "start", "interior", "rare_structure_start_vs_interior"),
    ("StructLoc", "end", "interior", "rare_structure_end_vs_interior"),
    ("ConfBin", "high", "low", "rare_high_vs_low_confidence"),
    ("DisorderProxy", "low_confidence_coil_proxy", "high_confidence_coil",
     "rare_low_vs_high_confidence_coil_proxy"),
]

ZONE_CONTRASTS = [
    ("RampZone", "ramp", "interior", "rare_ramp_vs_interior"),
    ("RampZone", "tail", "interior", "rare_tail_vs_interior"),
]

CODON_CONTRASTS = [
    ("SS3", "H", "C", "codon_helix_vs_coil"),
    ("SS3", "E", "C", "codon_strand_vs_coil"),
    ("StructLoc", "start", "interior", "codon_start_vs_interior"),
    ("StructLoc", "end", "interior", "codon_end_vs_interior"),
    ("RampZone", "ramp", "interior", "codon_ramp_vs_interior"),
]

# ---------------------------------------------------------------------------
# Codon-specific tier (parallel)
# ---------------------------------------------------------------------------

_CODON_WORKER_DF = None


def _codon_batch_worker(job):
    group, aa, codons, contrasts, min_context, min_species, delta, n_boot, seed, keep_sp = job
    df = _CODON_WORKER_DF
    rng = np.random.default_rng(seed)
    n_units = len(codons) * len(contrasts)
    rows = []; sp_rows = []
    if df is None:
        return rows, sp_rows, n_units
    x_full = df[_eq(df.Group, group) & _eq(df.AminoAcid, aa)]
    if x_full.empty:
        return rows, sp_rows, n_units
    x = x_full.reset_index(drop=True)
    prep = _strata_prep(x, ["Species", "GeneticCode"])
    cmask = {(f, v): _eq(x[f], v) for f, lv, rf, _ in contrasts for v in (lv, rf)}
    for codon in codons:
        x["Target"] = _eq(x.Codon, codon).astype(int)
        for feat, lev, ref, hyp in contrasts:
            m_ = cmask[(feat, lev)] | cmask[(feat, ref)]
            if not m_.any():
                continue
            sp_tables = _strata_from(x, m_, prep, feat, lev, "Target", min_context)
            if not sp_tables:
                continue
            eff = species_effect_frame(dict(sp_tables))
            if len(eff) < min_species:
                continue
            stats = species_level_summary(eff.logor.values, eff.se.values,
                                          eff.Species.values, delta, n_boot, rng)
            tabs = flat_tables(dict(sp_tables))
            rows.append(make_row("codon_specific", hyp, group, stats, cmh_p(tabs),
                                 len(tabs), int(eff.n_codons.sum()), aa=aa, codon=codon,
                                 feature=feat, level=lev, reference=ref,
                                 notes="Species-stratified MH within species; "
                                       "synonymous-family conditional (amino acid fixed)"))
            if keep_sp:
                e = eff.copy()
                e["family"] = "codon_specific"; e["hypothesis"] = hyp
                e["Group"] = group; e["AminoAcid"] = aa; e["Codon"] = codon
                sp_rows.append(e)
    return rows, sp_rows, n_units


def run_codon_specific_tests(df, groups, fams_list, min_context, min_species, workers,
                             delta, n_boot, seed, keep_sp, rows, sp_frames):
    global _CODON_WORKER_DF
    aa_to_codons = defaultdict(list)
    for aa, codon in fams_list:
        aa_to_codons[aa].append(codon)
    jobs = [(g, aa, codons, CODON_CONTRASTS, min_context, min_species, delta,
             n_boot, seed + i, keep_sp)
            for i, (g, (aa, codons)) in enumerate(
                (g, item) for g in groups for item in aa_to_codons.items())]
    if not jobs:
        return
    total_units = sum(len(c) for c in aa_to_codons.values()) * len(CODON_CONTRASTS) * len(groups)
    _CODON_WORKER_DF = df
    try:
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            fut = {ex.submit(_codon_batch_worker, j): j for j in jobs}
            with tqdm(total=len(jobs), desc="[results] codon-specific (Group x AminoAcid)",
                      position=1, leave=False, unit="batch") as major:
                with tqdm(total=total_units, desc="  codon x contrast units",
                          position=2, leave=False, unit="test") as minor:
                    for f in as_completed(fut):
                        r, spr, n_units = f.result()
                        rows.extend(r); sp_frames.extend(spr)
                        minor.update(n_units); major.update(1)
    finally:
        _CODON_WORKER_DF = None

# ---------------------------------------------------------------------------
# Permutation negative control
# ---------------------------------------------------------------------------

def _permute_rarity(df, rng):
    """Shuffle IsRare among the synonymous codons of each
    (Species, GeneticCode, AminoAcid) family. Preserves the number of rare
    codons per family and all structural marginals, so any residual signal is
    an artifact of the design rather than of codon rarity."""
    key = ["Species", "GeneticCode", "AminoAcid", "Codon"]
    lut = df[key + ["IsRare"]].drop_duplicates()
    fam = ["Species", "GeneticCode", "AminoAcid"]
    lut = lut.sort_values(key).reset_index(drop=True)
    vals = lut["IsRare"].to_numpy()
    gid = lut.groupby(fam, observed=True, sort=True).ngroup().to_numpy()
    order = np.argsort(gid, kind="stable")
    bounds = np.flatnonzero(np.diff(gid[order])) + 1
    permv = np.empty_like(vals)
    for idx in np.split(order, bounds):
        permv[idx] = rng.permutation(vals[idx])
    lut = lut.assign(IsRarePerm=permv)
    out = df.merge(lut[key + ["IsRarePerm"]], on=key, how="left")
    out["IsRare"] = out["IsRarePerm"].fillna(out["IsRare"]).astype(int)
    return out.drop(columns=["IsRarePerm"])


def run_permutation_control(df, groups, args, rng, rows):
    if args.n_perm <= 0:
        return
    control_contrasts = [ZONE_CONTRASTS[0], STRUCTURE_CONTRASTS[0]]
    cols = ["Species", "GeneticCode", "Group", "AminoAcid", "Codon", "IsRare",
            "SS3", "RampZone", "Count"]
    sub = df.groupby(cols[:-1], observed=True, as_index=False).Count.sum()
    with tqdm(total=args.n_perm * len(groups) * len(control_contrasts),
              desc="[results] permutation negative control", position=1,
              leave=False, unit="perm") as bar:
        acc = defaultdict(list)
        for rep in range(args.n_perm):
            perm = _permute_rarity(sub, rng)
            for g in groups:
                for feat, lev, ref, hyp in control_contrasts:
                    st = build_species_tables(perm, g, feat, lev, ref,
                                              args.min_stratum_count, use_cache=False)
                    eff = species_effect_frame(st)
                    if len(eff) >= args.min_species:
                        acc[(g, hyp)].append((float(np.median(eff.logor.values)),
                                              float(np.mean(eff.logor.values > 0))))
                    bar.update(1)
        for (g, hyp), vals in acc.items():
            med = np.array([v[0] for v in vals]); fpos = np.array([v[1] for v in vals])
            rows.append(dict(record_type="negative_control", family="negative_control",
                             hypothesis=f"PERMUTED_{hyp}", Group=g, AminoAcid="ALL",
                             Codon="ALL", feature="", level="", reference="",
                             metric="permuted_median_logor",
                             value=float(np.mean(med)),
                             ci_low=float(np.percentile(med, 2.5)),
                             ci_high=float(np.percentile(med, 97.5)),
                             frac_species_positive=float(np.mean(fpos)),
                             n_strata=len(vals),
                             notes="Rarity labels shuffled among synonymous codons within "
                                   "(Species,GeneticCode,AminoAcid). Compare the observed "
                                   "median_logor and frac_species_positive against this null."))

# ---------------------------------------------------------------------------
# Main results assembly
# ---------------------------------------------------------------------------

def make_results(T, qc0, qc1, qc2, args):
    """T = dict of narrow count tables from decode_tables(). Each test family reads
    the one table that carries its dims; the counts are the marginals of the full key."""
    rng = np.random.default_rng(args.seed)
    rows = []; sp_frames = []; warnings = []
    groups = sorted(T["struct"].Group.dropna().unique())
    delta = args.min_effect_logor

    def emit(family, hyp, group, feat, lev, ref, restrict=None, note="", df=None):
        st = build_species_tables(df, group, feat, lev, ref, args.min_stratum_count,
                                  aa_stratified=True, restrict=restrict)
        if not st:
            return
        eff = species_effect_frame(st)
        if len(eff) < args.min_species:
            warnings.append(dict(record_type="analysis_warning", family=family,
                                 hypothesis=hyp, Group=group, metric="n_species",
                                 value=len(eff),
                                 notes=f"Dropped: only {len(eff)} species with a finite "
                                       f"effect estimate (< --min-species={args.min_species})"))
            return
        stats = species_level_summary(eff.logor.values, eff.se.values, eff.Species.values,
                                      delta, args.n_boot, rng)
        tabs = flat_tables(st)
        rows.append(make_row(family, hyp, group, stats, cmh_p(tabs), len(tabs),
                             int(eff.n_codons.sum()), feature=feat, level=lev,
                             reference=ref, notes=note))
        e = eff.copy()
        e["family"] = family; e["hypothesis"] = hyp; e["Group"] = group
        e["AminoAcid"] = "ALL"; e["Codon"] = "ALL"
        sp_frames.append(e)

    base_note = ("Unit of inference = species. Within-species Mantel-Haenszel logOR across "
                 "(GeneticCode x AminoAcid) strata, pooled by DerSimonian-Laird random effects. "
                 "p_value is Wilcoxon signed-rank over per-species logORs.")

    # --- 1. Structure contrasts, whole gene -------------------------------
    for g in tqdm(groups, desc="[results] structure contrasts", position=1,
                  leave=False, unit="grp"):
        for feat, lev, ref, hyp in STRUCTURE_CONTRASTS:
            emit("rare_codon", hyp, g, feat, lev, ref, note=base_note, df=T["struct"])
        # --- 2. Same contrasts restricted to gene interior --------------
        # Deconfounds structure from the 5'/3' ramp: N-termini are coil-rich,
        # so a whole-gene "rare codons avoid helix" result can be a ramp effect
        # wearing a structural disguise.
        for feat, lev, ref, hyp in STRUCTURE_CONTRASTS:
            emit("rare_codon_interior", hyp + "_interior_only", g, feat, lev, ref,
                 restrict=("RampZone", "interior"), df=T["struct"],
                 note=base_note + " Restricted to RampZone==interior to remove ramp/tail confounding.")

    # --- 3. Ramp / tail zones --------------------------------------------
    for g in tqdm(groups, desc="[results] ramp/tail zones", position=1, leave=False, unit="grp"):
        for feat, lev, ref, hyp in ZONE_CONTRASTS:
            emit("ramp", hyp, g, feat, lev, ref, note=base_note, df=T["len"])
        # --- 4. Length-stratified ramp -----------------------------------
        for lb in sorted(T["len"].LenBin.dropna().unique()):
            if lb == "NA":
                continue
            emit("ramp_by_length", f"rare_ramp_vs_interior_{lb}", g,
                 "RampZone", "ramp", "interior", restrict=("LenBin", lb), df=T["len"],
                 note=base_note + f" Restricted to protein length class {lb}; controls for "
                                  "short genes mechanically devoting more of their length to a "
                                  "fixed 50-codon window.")

    # --- 5. Position deciles + 6. fine positional profile -----------------
    for g in tqdm(groups, desc="[results] positional gradients", position=1,
                  leave=False, unit="grp"):
        for dec in range(10):
            if dec == 5:
                continue
            emit("position", f"rare_position_decile_{dec}_vs_5", g,
                 "PositionDecile", dec, 5, note=base_note, df=T["dec"])
        wins = [w for w in sorted(T["pw"].PosWindow.dropna().unique())
                if w not in ("mid", "NA")]
        for w in wins:
            emit("position_profile", f"rare_poswindow_{w}_vs_mid", g,
                 "PosWindow", w, "mid", df=T["pw"],
                 note=base_note + " Absolute-position window vs gene middle; "
                                  "use this family for the per-codon-window OR profile figure.")

    _GROUP_CACHE.clear()
    # --- 7. Codon-specific tier ------------------------------------------
    fams = (T["codon"][["AminoAcid", "Codon"]].astype(str).drop_duplicates()
            .sort_values(["AminoAcid", "Codon"]))
    fams_list = [(r.AminoAcid, r.Codon) for r in fams.itertuples(index=False)]
    run_codon_specific_tests(T["codon"], groups, fams_list, args.min_context_count,
                             args.min_species, args.workers, delta, args.n_boot,
                             args.seed + 977, args.include_codon_species_effects,
                             rows, sp_frames)

    # --- 8. Permutation negative control ---------------------------------
    run_permutation_control(T["codon"], groups, args, rng, rows)

    # --- descriptive + QC -------------------------------------------------
    desc = T["desc"].groupby(["Group", "SS3", "StructLoc", "ConfBin", "DisorderProxy",
                       "RampZone", "LenBin", "IsRare"], observed=True,
                      as_index=False).Count.sum()
    for r in tqdm(desc.itertuples(index=False), total=len(desc),
                  desc="[results] summary rows", position=1, leave=False, unit="row"):
        rows.append(dict(record_type="summary", family="counts",
                         hypothesis="aggregated_codon_count", Group=r.Group,
                         AminoAcid="ALL", Codon="ALL",
                         feature="SS3|StructLoc|ConfBin|DisorderProxy|RampZone|LenBin|IsRare",
                         level=f"{r.SS3}|{r.StructLoc}|{r.ConfBin}|{r.DisorderProxy}|{r.RampZone}|{r.LenBin}|{r.IsRare}",
                         reference="", metric="count", value=int(r.Count), notes=""))
    for phase, qc in [("genetic_code_scan", qc0), ("pass1", qc1), ("pass2", qc2)]:
        for k, v in sorted(qc.items()):
            rows.append(dict(record_type="qc", family=phase, hypothesis=k, Group="ALL",
                             AminoAcid="ALL", Codon="ALL", feature="", level="",
                             reference="", metric="count", value=v, notes=""))
    rows.extend(warnings)

    out = pd.DataFrame(rows)
    for c in RESULT_COLS:
        if c not in out.columns:
            out[c] = np.nan
    out = out[RESULT_COLS + [c for c in out.columns if c not in RESULT_COLS]]

    # FDR is computed on the SPECIES-LEVEL p-value, not the codon-level CMH p.
    is_test = out.record_type.eq("test")
    pv = out.p_value.where(is_test)
    out["q_value_bh_global"] = bh(pv.values)
    out["q_value_bh_within_family"] = (out.assign(_p=pv)
                                          .groupby("family")["_p"]
                                          .transform(lambda s: pd.Series(bh(s.values), index=s.index)))
    out["significant_fdr_0_05_global"] = out.q_value_bh_global < 0.05
    out["significant_fdr_0_05_within_family"] = out.q_value_bh_within_family < 0.05
    # A result is only called "robust" if it is FDR-significant at the species
    # level, exceeds the minimum effect size, points the same way in a clear
    # majority of species, and survives genus collapsing in the same direction.
    out["robust_call"] = (out.significant_fdr_0_05_within_family
                          & out.exceeds_min_effect.fillna(False).astype(bool)
                          & ((out.frac_species_positive > 0.6) | (out.frac_species_positive < 0.4))
                          & (np.sign(np.log(out.or_genus_random.replace(0, np.nan)))
                             == np.sign(np.log(out.value.replace(0, np.nan)))))
    out["direction"] = np.where(out.metric.eq("random_effects_odds_ratio") & out.value.gt(1), "enriched",
                        np.where(out.metric.eq("random_effects_odds_ratio") & out.value.lt(1), "depleted", ""))
    out["analysis_warning"] = (
        "Association, not causation. S4PRED low confidence is not an intrinsic-disorder call. "
        "Group is a broad RefSeq collection category. PRIMARY inference is species-level: use "
        "value (random-effects OR), pi_low/pi_high (prediction interval), frac_species_positive "
        "and p_value (Wilcoxon over species). p_value_cmh_codonlevel is retained for comparison "
        "with the prior codon-level analysis and is NOT a valid significance statement. "
        "Genus collapsing is a coarse phylogenetic control, not a formal comparative-methods model.")

    sp_out = (pd.concat(sp_frames, ignore_index=True)
              if sp_frames else pd.DataFrame(columns=["Species", "logor", "se", "family",
                                                      "hypothesis", "Group", "AminoAcid", "Codon"]))
    if len(sp_out):
        sp_out["odds_ratio"] = np.exp(sp_out.logor)
        sp_out["Genus"] = sp_out.Species.map(lambda s: str(s).split()[0] if s else "")
    return out, sp_out


def annotate_species_effects(species_effects, a, sp_path):
    """Add SpeciesID (majority-vote TaxID per species in the input) and GeneticCode (the species'
    dominant genetic code) to the per-species effects; writes <stem>_annotated.parquet."""
    dom_path = Path(a.workdir) / "dominant_genetic_code_by_species.parquet"
    if not dom_path.exists():
        print(f"no {dom_path}; skipping the annotated species-effects table")
        return
    dom = (pd.read_parquet(dom_path, columns=["Species", "DominantGeneticCode"])
             .rename(columns={"DominantGeneticCode": "GeneticCode"}))

    pf = pq.ParquetFile(a.input)
    nrg = pf.num_row_groups if a.max_row_groups is None else min(a.max_row_groups, pf.num_row_groups)
    counts = defaultdict(lambda: defaultdict(int))   # species -> {taxid: rows}
    for rg in tqdm(range(nrg), desc="Scanning Species/TaxID", position=1, leave=False, unit="rg"):
        df = pf.read_row_group(rg, columns=["Species", "TaxID"]).to_pandas()
        for (sp, taxid), n in df.groupby(["Species", "TaxID"], dropna=False).size().items():
            if sp is not None:
                counts[sp][taxid] += int(n)
    best = [(sp, sorted(tm.items(), key=lambda kv: (-kv[1], str(kv[0])))[0][0])
            for sp, tm in counts.items()]
    n_multi = sum(len(tm) > 1 for tm in counts.values())
    if n_multi:
        print(f"WARNING: {n_multi} species had >1 distinct TaxID; the majority TaxID was kept.")
    taxid_df = pd.DataFrame(best, columns=["Species", "SpeciesID"])

    eff = species_effects.merge(taxid_df, on="Species", how="left").merge(dom, on="Species", how="left")
    for col in ("SpeciesID", "GeneticCode"):
        if eff[col].isna().any():
            print(f"NOTE: {int(eff[col].isna().sum()):,} species-effect rows have no {col}.")
    out_path = str(Path(sp_path).with_suffix("")) + "_annotated.parquet"
    eff.to_parquet(out_path, index=False, engine="pyarrow", compression="zstd")
    print(f"wrote {len(eff):,} rows -> {out_path}")
# ---------------------------------------------------------------------------
# Third-base (GC3) controls
# ---------------------------------------------------------------------------
# These read the saved count tables (T) and reuse the species-level machinery above,
# so every control is computed exactly like the main results.
#   gc3_positional_*        outcome = codon ends in G/C, along the gene (len, dec, pw tables)
#   rare_within_gc3_*       outcome = IsRare; strata GeneticCode x AminoAcid x GC3 class
#   structure_within_gc3_*  structure contrasts under the same matching, plus GC3 by structure

GC3_ZONES = [(f, l, r, h.removeprefix("rare_")) for f, l, r, h in ZONE_CONTRASTS]
STRUCT_GC3 = [c for c in STRUCTURE_CONTRASTS if c[0] in ("SS3", "StructLoc")]
CLASS_SPLIT = [c for c in STRUCT_GC3 if c[0] == "SS3"]


def _ends_gc(codon):
    """1 where the codon's third base is G or C (looked up per category, not per row)."""
    gc = np.array([str(c)[2] in "GC" for c in codon.cat.categories], dtype=np.int8)
    return gc[codon.cat.codes.to_numpy()]


def _sum_counts(df):
    keys = [c for c in df.columns if c != "Count"]
    return df.groupby(keys, observed=True, as_index=False).Count.sum()


def _gc3_outcome(df):
    """Outcome becomes 'codon ends in G/C'; it keeps the name IsRare, which build_species_tables reads."""
    return _sum_counts(df.assign(IsRare=_ends_gc(df.Codon)).drop(columns="Codon"))


def _within_class(df):
    """Fold the third-base class into AminoAcid ('A|GC3') so rare codons are only compared
    with common synonymous codons that end in the same kind of base."""
    gc = _ends_gc(df.Codon).astype(np.int64)
    labels = [f"{a}|{c}" for a in df.AminoAcid.cat.categories for c in ("AT3", "GC3")]
    aa = pd.Categorical.from_codes(df.AminoAcid.cat.codes.to_numpy().astype(np.int64) * 2 + gc, labels)
    cls = pd.Categorical.from_codes(gc, ["AT3", "GC3"])
    return _sum_counts(df.assign(AminoAcid=aa, GC3Class=cls).drop(columns="Codon"))


def _emit_control(df, group, feat, lev, ref, hyp, family, a, rng, restrict=None, note=""):
    st = build_species_tables(df, group, feat, lev, ref, a.min_stratum_count,
                              aa_stratified=True, restrict=restrict)
    if not st:
        return None, None
    eff = species_effect_frame(st)
    if len(eff) < a.min_species:
        return dict(record_type="analysis_warning", family=family, hypothesis=hyp, Group=group,
                    metric="n_species", value=len(eff),
                    notes=f"Dropped: only {len(eff)} species with a finite effect estimate "
                          f"(< --min-species={a.min_species})"), None
    stats = species_level_summary(eff.logor.values, eff.se.values, eff.Species.values,
                                  a.min_effect_logor, a.n_boot, rng)
    tabs = flat_tables(st)
    row = make_row(family, hyp, group, stats, cmh_p(tabs), len(tabs), int(eff.n_codons.sum()),
                   feature=feat, level=lev, reference=ref, notes=note)
    e = eff.copy()
    e["family"] = family; e["hypothesis"] = hyp; e["Group"] = group
    e["AminoAcid"] = "ALL"; e["Codon"] = "ALL"
    return row, e


def _positional_suite(tabs, a, rng, prefix, fam, note, extra=None):
    """Zone, length-bin, decile and fine-window contrasts on the len / dec / pw tables, named like
    the main results (<prefix>ramp_vs_interior, <prefix>poswindow_N0_vs_mid, ...). `extra(g)` may
    yield further (feat, lev, ref, hyp, family, restrict, note) tuples per group."""
    rows, sp_frames = [], []

    def add(df, *args, **kw):
        row, eff = _emit_control(df, *args, a=a, rng=rng, **kw)
        if row is not None:
            rows.append(row)
        if eff is not None:
            sp_frames.append(eff)

    label = prefix.rstrip("_")
    groups = sorted(tabs["len"].Group.dropna().unique())
    for g in tqdm(groups, desc=f"[{label}] ramp/tail zones", position=1, leave=False, unit="grp"):
        for feat, lev, ref, name in GC3_ZONES:
            add(tabs["len"], g, feat, lev, ref, prefix + name, fam["ramp"], note=note)
        for lb in sorted(tabs["len"].LenBin.dropna().unique()):
            if lb == "NA":
                continue
            add(tabs["len"], g, "RampZone", "ramp", "interior", f"{prefix}ramp_vs_interior_{lb}",
                fam["ramp_by_length"], restrict=("LenBin", lb),
                note=note + f" Restricted to protein length class {lb}.")
        if extra is not None:
            for feat, lev, ref, hyp, family, restrict, xnote in extra(g):
                add(tabs["len"], g, feat, lev, ref, hyp, family, restrict=restrict, note=xnote)

    for g in tqdm(groups, desc=f"[{label}] deciles + fine profile", position=1, leave=False, unit="grp"):
        for dec in range(10):
            if dec == 5:
                continue
            add(tabs["dec"], g, "PositionDecile", dec, 5, f"{prefix}position_decile_{dec}_vs_5",
                fam["position"], note=note)
        wins = [w for w in sorted(tabs["pw"].PosWindow.dropna().unique()) if w not in ("mid", "NA")]
        for w in wins:
            add(tabs["pw"], g, "PosWindow", w, "mid", f"{prefix}poswindow_{w}_vs_mid",
                fam["position_profile"], note=note)
    return rows, sp_frames


def _write_control(rows, sp_frames, out_csv, sp_parquet, directions):
    """BH correction, robust calls and direction labels; writes the results CSV and the
    long-format per-species parquet. Returns the results frame."""
    out = pd.DataFrame(rows)
    for c in RESULT_COLS:
        if c not in out.columns:
            out[c] = np.nan
    out = out[RESULT_COLS + [c for c in out.columns if c not in RESULT_COLS]]
    pv = out.p_value.where(out.record_type.eq("test"))
    out["q_value_bh_global"] = bh(pv.values)
    out["q_value_bh_within_family"] = (out.assign(_p=pv).groupby("family")["_p"]
                                       .transform(lambda s: pd.Series(bh(s.values), index=s.index)))
    out["significant_fdr_0_05_global"] = out.q_value_bh_global < 0.05
    out["significant_fdr_0_05_within_family"] = out.q_value_bh_within_family < 0.05
    # main-results rule without the genus check (genus names are not parsed from underscored species names)
    out["robust_call"] = (out.significant_fdr_0_05_within_family
                          & out.exceeds_min_effect.fillna(False).astype(bool)
                          & ((out.frac_species_positive > 0.6) | (out.frac_species_positive < 0.4)))
    is_or = out.metric.eq("random_effects_odds_ratio")
    out["direction"] = np.where(is_or & out.value.gt(1), directions[0],
                                np.where(is_or & out.value.lt(1), directions[1], ""))
    out.to_csv(out_csv, index=False)
    sp = (pd.concat(sp_frames, ignore_index=True) if sp_frames
          else pd.DataFrame(columns=["Species", "logor", "se", "family", "hypothesis", "Group"]))
    if len(sp):
        sp["odds_ratio"] = np.exp(sp.logor)
    sp.to_parquet(sp_parquet, index=False, engine="pyarrow", compression="zstd")
    print(f"\nwrote {len(out):,} rows -> {out_csv}")
    print(f"wrote {len(sp):,} per-species rows -> {sp_parquet}")
    return out


def run_gc3_profile(T, a, outdir):
    rng = np.random.default_rng(a.seed)
    tabs = {k: _gc3_outcome(T[k]) for k in ("len", "dec", "pw")}
    note = ("GC3 CONFOUND CHECK. Outcome variable is IsGC3 (codon 3rd position is G/C), NOT rarity. "
            "Same species-level MH-logOR -> DerSimonian-Laird random-effects machinery as the "
            "rare-codon analysis.")
    fam = {"ramp": "gc3_ramp", "ramp_by_length": "gc3_ramp_by_length",
           "position": "gc3_position", "position_profile": "gc3_position_profile"}
    rows, sp_frames = _positional_suite(tabs, a, rng, "gc3_", fam, note)
    out = _write_control(rows, sp_frames, outdir / "gc3_positional_results.csv",
                         outdir / "gc3_positional_species_effects.parquet",
                         ("gc3_enriched", "gc3_depleted"))
    _GROUP_CACHE.clear()
    rc = out[out.robust_call.fillna(False)]
    if len(rc):
        show = ["family", "hypothesis", "Group", "value", "frac_species_positive", "n_species",
                "q_value_bh_within_family"]
        print("\nRobust GC3 calls:")
        print(rc.sort_values("q_value_bh_within_family")[show].head(40).to_string(index=False))


def run_rare_within_gc3(T, a, outdir, main_result):
    rng = np.random.default_rng(a.seed)
    tabs = {k: _within_class(T[k]) for k in ("len", "dec", "pw")}
    note = ("RARE CODONS WITHIN GC3 CLASS. Outcome is IsRare; MH strata are GeneticCode x AminoAcid x "
            "third-position class (GC3/AT3), so rare codons are compared only with common synonymous "
            "codons of the same third-position class. A positional GC3 gradient cannot produce an "
            "effect here.")
    fam = {"ramp": "ramp", "ramp_by_length": "ramp_by_length",
           "position": "position", "position_profile": "position_profile"}

    def per_class(g):
        for cls in ("GC3", "AT3"):
            for feat, lev, ref, name in GC3_ZONES:
                yield (feat, lev, ref, f"rare_{name}_{cls}_only", "ramp_by_gc3_class", ("GC3Class", cls),
                       note + f" Restricted to {cls}-ending codons only.")

    rows, sp_frames = _positional_suite(tabs, a, rng, "rare_", fam, note, extra=per_class)
    out = _write_control(rows, sp_frames, outdir / "rare_within_gc3_results.csv",
                         outdir / "rare_within_gc3_species_effects.parquet",
                         ("rare_enriched", "rare_depleted"))
    _GROUP_CACHE.clear()

    key = ["rare_ramp_vs_interior", "rare_tail_vs_interior",
           "rare_ramp_vs_interior_GC3_only", "rare_ramp_vs_interior_AT3_only"]
    show = out[out.record_type.eq("test") & out.hypothesis.isin(key)]
    print("\nPooled OR, rare codons within GC3 class:")
    print(show.pivot_table(index="Group", columns="hypothesis", values="value")
              .reindex(columns=key).round(3).to_string())

    sel = ["value", "frac_species_positive"]
    orig = main_result[main_result.record_type.eq("test") & main_result.hypothesis.eq("rare_ramp_vs_interior")]
    new = out[out.record_type.eq("test") & out.hypothesis.eq("rare_ramp_vs_interior")]
    print("\n5' ramp, all synonymous codons vs within GC3 class:")
    print(orig.set_index("Group")[sel].join(new.set_index("Group")[sel], lsuffix="_original",
                                           rsuffix="_within_gc3", how="outer").round(3).to_string())


def run_structure_within_gc3(T, a, outdir):
    rng = np.random.default_rng(a.seed)
    within, gc3 = _within_class(T["codon"]), _gc3_outcome(T["codon"])
    groups = sorted(within.Group.dropna().astype(str).unique())
    rows, sp_frames = [], []

    def emit(df, family, hyp, group, feat, lev, ref, restrict=None, note=""):
        row, eff = _emit_control(df, group, feat, lev, ref, hyp, family, a, rng, restrict=restrict, note=note)
        if eff is not None:
            rows.append(row)
            sp_frames.append(eff)

    note = ("Rare vs common synonymous codons of the same third-position class: MH strata are "
            "GeneticCode x AminoAcid x GC3 class. Unit of inference = species.")
    for g in tqdm(groups, desc="rare codons, within third-position class", position=1, leave=False,
                  unit="grp"):
        for feat, lev, ref, hyp in STRUCT_GC3:
            emit(within, "rare_structure_within_gc3", hyp, g, feat, lev, ref, note=note)
            emit(within, "rare_structure_within_gc3_interior", hyp + "_interior_only", g, feat, lev, ref,
                 restrict=("RampZone", "interior"), note=note + " Gene interior only.")
        for feat, lev, ref, hyp in CLASS_SPLIT:
            for cls in ("GC3", "AT3"):
                emit(within, "rare_structure_by_gc3_class", f"{hyp}_{cls}_only", g, feat, lev, ref,
                     restrict=("GC3Class", cls), note=note + f" {cls}-ending codons only.")
        for feat, lev, ref, hyp in GC3_ZONES:
            emit(within, "ramp_within_gc3", "rare_" + hyp, g, feat, lev, ref, note=note)
    _GROUP_CACHE.clear()

    gnote = "Outcome is GC3 (codon ends in G/C), not rarity. Strata: GeneticCode x AminoAcid."
    for g in tqdm(groups, desc="GC3 by structure", position=1, leave=False, unit="grp"):
        for feat, lev, ref, hyp in STRUCT_GC3:
            emit(gc3, "gc3_structure", hyp.replace("rare_", "gc3_"), g, feat, lev, ref, note=gnote)
    _GROUP_CACHE.clear()

    out = _write_control(rows, sp_frames, outdir / "structure_within_gc3_results.csv",
                         outdir / "structure_within_gc3_results_species_effects.parquet",
                         ("enriched", "depleted"))
    show = out[out.family.isin(["rare_structure_within_gc3", "gc3_structure"])]
    print(show.pivot_table(index="Group", columns="hypothesis", values="value").round(3).to_string())


def run_gc3_controls(T, a, main_result):
    outdir = Path(a.output).parent
    _GROUP_CACHE.clear()
    run_gc3_profile(T, a, outdir)
    run_rare_within_gc3(T, a, outdir, main_result)
    run_structure_within_gc3(T, a, outdir)

# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    a = parse_args(); t = time.time(); wd = Path(a.workdir)
    p1 = wd / "pass1"; p2c = wd / "pass2_compact"; aggdir = wd / "aggregated"
    p1.mkdir(parents=True, exist_ok=True); p2c.mkdir(parents=True, exist_ok=True)
    drop_reassigned = not a.keep_reassigned_codons

    if a.stats_only:
        # Re-run ONLY the statistics from the saved aggregated tables (minutes, not hours).
        if not (aggdir / "COMPLETE").exists():
            raise SystemExit(f"--stats-only needs {aggdir}/COMPLETE; run the full pipeline once first.")
        T = {n: pd.read_parquet(aggdir / f"{n}.parquet") for n in TABLES_DECODED}
        q = json.loads((aggdir / "qc.json").read_text())
        qc0, qc1, qc2 = Counter(q["qc0"]), Counter(q["qc1"]), Counter(q["qc2"])
        nrg = None
        stages = tqdm(total=8, initial=6, desc="Overall pipeline", position=0, leave=True, unit="stage")
        _finish(a, T, qc0, qc1, qc2, nrg, stages, t)
        return

    pf = pq.ParquetFile(a.input)
    missing = set(BASE_COLS) - set(pf.schema_arrow.names)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    nrg = pf.num_row_groups if a.max_row_groups is None else min(a.max_row_groups, pf.num_row_groups)
    rgs = list(range(nrg))
    print(f"rows(metadata)={sum(pf.metadata.row_group(i).num_rows for i in rgs):,}; "
          f"row_groups={nrg}; workers={a.workers}; drop_reassigned_codons={drop_reassigned}")

    stages = tqdm(total=8, desc="Overall pipeline", position=0, leave=True, unit="stage")

    stages.set_description("Overall pipeline: scanning genetic codes per species")
    if not a.keep_non_dominant_genetic_codes:
        code_counts = run_jobs(scan_codes_worker, [(a.input, rg) for rg in rgs], a.workers,
                               desc="Scanning species genetic codes")
        dom_file, gc_diag = determine_dominant_genetic_codes(code_counts, wd)
        qc0 = Counter(gc_diag)
        print(json.dumps({"genetic_code_diagnostics": gc_diag}, indent=2))
    else:
        dom_file = None
        qc0 = Counter(filtering_disabled=1)
    stages.update(1)

    stages.set_description("Overall pipeline: pass 1 (counting codons)")
    jobs = []
    for rg in rgs:
        out = p1 / f"rg_{rg:06d}.parquet"
        if not (a.resume and out.exists()):
            jobs.append((a.input, rg, str(out), dom_file, drop_reassigned))
    qc1 = run_jobs(pass1_worker, jobs, a.workers, desc="Pass 1: counting codons") if jobs \
        else Counter(resumed_row_groups=nrg)
    stages.update(1)

    stages.set_description("Overall pipeline: combining background counts")
    cols = ["Species", "GeneticCode", "Group", "AminoAcid", "Codon"]
    bg = combine_parts([p1 / f"rg_{x:06d}.parquet" for x in rgs], cols, a.workers, wd,
                       desc="Combining pass1 parts")
    bg["FamilyTotal"] = bg.groupby(["Species", "GeneticCode", "AminoAcid"], observed=True).Count.transform("sum")
    bg["FamilySize"] = bg.groupby(["Species", "GeneticCode", "AminoAcid"], observed=True).Codon.transform("nunique")
    bg["RSCU"] = bg.Count * bg.FamilySize / bg.FamilyTotal
    bg["IsRare"] = bg.RSCU < a.rare_rscu
    rarity = wd / "rarity_background.parquet"
    bg.to_parquet(rarity, index=False, engine="pyarrow", compression="zstd")
    stages.update(1)

    # Lookup: one integer per (Species, GeneticCode, AminoAcid, Codon) family member.
    # Last-wins dedupe on the family key, so IsRare is unambiguous.
    lk = bg[bg.FamilyTotal >= a.min_family_count]
    lk = (lk.drop_duplicates(["Species", "GeneticCode", "AminoAcid", "Codon"], keep="last")
            [["Species", "GeneticCode", "AminoAcid", "Codon", "IsRare"]].reset_index(drop=True))
    lk["GeneticCode"] = lk.GeneticCode.astype(int); lk["IsRare"] = lk.IsRare.astype(int)
    lk["fam_id"] = np.arange(len(lk), dtype=np.int64)
    lookup_file = wd / "family_lookup.parquet"
    gvocab = sorted(set(bg.Group.fillna("").astype(str)))
    gvocab_file = wd / "group_vocab.json"
    # A changed lookup invalidates every compact pass-2 part.
    sig = f"{len(lk)}|{int(lk.IsRare.sum())}|{'|'.join(gvocab)}|{a.conf_low}|{a.conf_high}|" \
          f"{a.boundary_width}|{a.ramp_window}|{a.pos_window_size}|{a.pos_window_span}|{a.min_family_count}"
    sig_file = wd / "pass2_compact.signature"
    if p2c.exists() and (not sig_file.exists() or sig_file.read_text() != sig):
        print("pass2 inputs changed since last run -> clearing pass2_compact/")
        shutil.rmtree(p2c); p2c.mkdir(parents=True)
    lk.to_parquet(lookup_file, index=False); gvocab_file.write_text(json.dumps(gvocab))
    sig_file.write_text(sig)
    del bg
    stages.update(1)

    stages.set_description("Overall pipeline: pass 2 (structure-conditioned analysis)")
    jobs = []
    for rg in rgs:
        out = p2c / f"rg_{rg:06d}.npz"
        if not (a.resume and out.exists()):
            jobs.append((a.input, rg, str(out), str(lookup_file), str(gvocab_file),
                         a.conf_low, a.conf_high, a.boundary_width, a.ramp_window, dom_file,
                         drop_reassigned, a.pos_window_size, a.pos_window_span))
    qc2 = run_jobs(pass2_worker, jobs, a.workers, desc="Pass 2: SS-conditioned counts") if jobs \
        else Counter(resumed_row_groups=nrg)
    stages.update(1)

    stages.set_description("Overall pipeline: combining sufficient statistics")
    kc = combine_compact([p2c / f"rg_{x:06d}.npz" for x in rgs], a.workers, wd)
    T = decode_tables(kc, lk, gvocab, a.pos_window_size, a.pos_window_span)
    del kc
    aggdir.mkdir(parents=True, exist_ok=True)
    for name, df in T.items():
        df.to_parquet(aggdir / f"{name}.parquet", index=False, engine="pyarrow", compression="zstd")
        print(f"aggregated table {name}: {len(df):,} rows, "
              f"{df.memory_usage(deep=True).sum() / 1e9:.2f} GB in memory")
    (aggdir / "qc.json").write_text(json.dumps({"qc0": dict(qc0), "qc1": dict(qc1),
                                                "qc2": dict(qc2)}, default=int))
    (aggdir / "COMPLETE").write_text("ok")
    stages.update(1)

    _finish(a, T, qc0, qc1, qc2, nrg, stages, t)


def _finish(a, T, qc0, qc1, qc2, nrg, stages, t):
    stages.set_description("Overall pipeline: computing results/tests")
    result, species_effects = make_results(T, qc0, qc1, qc2, a)
    stages.update(1)

    stages.set_description("Overall pipeline: writing output")
    result.to_csv(a.output, index=False)
    sp_path = a.species_effects_out or (str(Path(a.output).with_suffix("")) + "_species_effects.parquet")
    species_effects.to_parquet(sp_path, index=False, engine="pyarrow", compression="zstd")
    annotate_species_effects(species_effects, a, sp_path)
    meta = {"input": a.input, "output": a.output, "species_effects": sp_path,
            "row_groups": nrg, "workers": a.workers, "parameters": vars(a),
            "elapsed_seconds": round(time.time() - t, 3), "n_output_rows": len(result),
            "n_tests": int(result.record_type.eq("test").sum()),
            "n_species_effect_rows": int(len(species_effects)),
            "genetic_code_diagnostics": dict(qc0)}
    Path(str(a.output) + ".metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    stages.update(1); stages.close()

    print(json.dumps(meta, indent=2, default=str))
    print("\nRobust calls (species-level FDR + minimum effect + direction consistency + genus-stable):")
    rc = result[result.robust_call.fillna(False)]
    show = ["family", "hypothesis", "Group", "value", "pi_low", "pi_high",
            "frac_species_positive", "n_species", "n_genera", "p_value", "q_value_bh_within_family"]
    print(rc.sort_values("q_value_bh_within_family")[show].head(40).to_string(index=False))

    run_gc3_controls(T, a, result)

if __name__ == "__main__":
    main()
