#!/usr/bin/env python3
import os
import re
import gzip
import csv
import time
import json
import socket
import traceback
import urllib.parse
import urllib.request
import zlib
from ftplib import FTP, error_perm, error_temp, error_proto
from collections import defaultdict
from xml.etree import ElementTree as ET
from Bio import SeqIO
from Bio.Data import CodonTable
from typing import Tuple, Set, Optional

# =========================
# Configuration
# =========================
FTP_HOST = "ftp.ncbi.nlm.nih.gov"
BASE_PATH = "/genomes/refseq/"

# Number of download/API attempts before giving up, applied consistently
# across every network call in this script (FTP downloads, FTP cwd/nlst,
# and NCBI E-utilities lookups).
MAX_DOWNLOAD_RETRIES = 5

# Organism groups to process; getcds.sh sets ORGANISM_GROUPS=<group> for each array task
ORGANISM_GROUPS = os.environ.get(
    "ORGANISM_GROUPS",
    "archaea,bacteria,fungi,invertebrate,plant,protozoa,vertebrate_other,vertebrate_mammalian,viral",
).split(",")


# Output CSV is written to <group>/<group>.csv  (subfolder per organism group)
def group_csv_path(group):
    return os.path.join(group, f"{group}.csv")


# Genetic code assumed when neither the taxonomy lookup nor the CDS header resolves one
DEFAULT_TRANSL_TABLE = 1

# Genetic code for plastid/chloroplast sequences (table 11, plant plastid code)
PLASTID_TABLE = 11

# If True, a per-record [transl_table=N] in the CDS header wins over the taxid-derived
# code. Leave False to always trust the taxonomy lookup (what you asked for).
PREFER_HEADER_TRANSL_TABLE = False

# --- NCBI E-utilities (taxid -> genetic code) ---
EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
NCBI_EMAIL = "james.heuschkel@boehringer-ingelheim.com"        # optional but polite; e.g. "you@org.com"
NCBI_API_KEY = os.environ.get("NCBI_API_KEY", "")      # optional; raises rate limit from 3/s to 10/s
EUTILS_SLEEP = 0.33 if not NCBI_API_KEY else 0.11
TAXID_CACHE_FILE = "taxid_genetic_code.json"   # persists across runs

CSV_FIELDS = ["CDS", "Protein", "Species", "ID", "Group", "PathChoice",
              "TaxID", "OrganismName", "Molecule", "GeneticCode"]

# Exceptions that should trigger reconnect
NET_EXC = (
    OSError, EOFError, ConnectionResetError, TimeoutError, socket.timeout,
    error_temp, error_proto
)

# Fix: exceptions that indicate a corrupted/truncated download rather than a
# fatal parsing problem. These should be retried (re-download from scratch)
# instead of permanently skipping the species/protein file after one attempt.
# Note: BadGzipFile / "CRC check failed" is an OSError subclass, so it is
# already caught by NET_EXC above (which reconnects + retries) before ever
# reaching this tuple - that's fine, both paths result in a retry.
CORRUPT_DOWNLOAD_EXC = (zlib.error, EOFError, OSError, UnicodeDecodeError)

# =========================
# Helpers
# =========================
_TRANSL_RE = re.compile(r"\[transl_table=(\d+)\]")
_PROTID_RE = re.compile(r"\[protein_id=([^\]]+)\]")
# CDS/protein FASTA ids look like: lcl|NC_035426.1_cds_YP_009408668.1_1
_ACC_RE = re.compile(r"^lcl\|(.+?)_(?:cds|prot)_")

# Fix #8: numeric-aware assembly directory sort key (accession, version)
# so e.g. version 2 doesn't sort after version 10 as strings would.
_ASSEMBLY_ACC_RE = re.compile(r"^GC[AF]_(\d+)\.(\d+)")


def _assembly_sort_key(name):
    m = _ASSEMBLY_ACC_RE.match(name)
    if not m:
        return (0, 0, name)
    return (int(m.group(1)), int(m.group(2)), name)


# taxid (str) -> {"nuclear": int, "mito": int|None, "name": str}
_TAXID_CODE_CACHE = {}


def load_taxid_cache(path=TAXID_CACHE_FILE):
    """Load the persisted taxid -> genetic code cache, if present."""
    global _TAXID_CODE_CACHE
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                _TAXID_CODE_CACHE = json.load(f)
            print(f"Loaded {len(_TAXID_CODE_CACHE):,} cached taxid genetic codes from {path}")
        except Exception as e:
            print(f"Could not load taxid cache ({e}); starting empty.")
            _TAXID_CODE_CACHE = {}


def save_taxid_cache(path=TAXID_CACHE_FILE):
    """Persist the taxid -> genetic code cache so reruns skip the network."""
    try:
        with open(path, "w") as f:
            json.dump(_TAXID_CODE_CACHE, f)
    except Exception as e:
        print(f"Could not save taxid cache: {e}")


def fetch_genetic_code_for_taxid(taxid, retries=MAX_DOWNLOAD_RETRIES):
    """
    Look up the genetic code for an NCBI taxid via E-utilities efetch.

    Returns {"nuclear": int, "mito": int|None, "name": str}, or None on failure.
    NCBI reports the nuclear/primary code as <GeneticCode><GCId> and the
    mitochondrial code as <MitoGeneticCode><MGCId>.
    """
    taxid = str(taxid).strip()
    if not taxid:
        return None
    if taxid in _TAXID_CODE_CACHE:
        return _TAXID_CODE_CACHE[taxid]

    params = {"db": "taxonomy", "id": taxid, "retmode": "xml"}
    if NCBI_EMAIL:
        params["email"] = NCBI_EMAIL
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY
    url = f"{EUTILS_BASE}?{urllib.parse.urlencode(params)}"

    for attempt in range(retries):
        try:
            time.sleep(EUTILS_SLEEP)
            req = urllib.request.Request(url, headers={"User-Agent": "cds-dataset-making/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                xml = resp.read()
            root = ET.fromstring(xml)
            taxon = root.find("Taxon")
            if taxon is None:
                return None

            gc = taxon.findtext("GeneticCode/GCId")
            mgc = taxon.findtext("MitoGeneticCode/MGCId")
            name = taxon.findtext("ScientificName") or ""

            info = {
                "nuclear": int(gc) if gc and gc.isdigit() else None,
                "mito": int(mgc) if mgc and mgc.isdigit() and int(mgc) != 0 else None,
                "name": name,
            }
            if info["nuclear"] is None:
                return None
            _TAXID_CODE_CACHE[taxid] = info
            return info
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            print(f"  taxid {taxid}: genetic code lookup failed ({e})")
    return None


def get_protein_id(description):
    """Pull [protein_id=...] out of an NCBI CDS/protein header."""
    m = _PROTID_RE.search(description or "")
    return m.group(1).strip() if m else ""


def get_transl_table(description):
    """Pull [transl_table=N] out of an NCBI CDS header; None if absent."""
    m = _TRANSL_RE.search(description or "")
    return int(m.group(1)) if m else None


def record_accession(record):
    """Source sequence accession for a CDS record, e.g. 'NC_035426.1'."""
    m = _ACC_RE.match(record.id)
    return m.group(1) if m else ""


def classify_molecule(mol_map, record):
    """
    'Mitochondrion', 'Plastid', 'Chloroplast', 'Chromosome', ... or ''
    based on the accession -> molecule map from the assembly report.
    """
    return mol_map.get(record_accession(record), "")


def resolve_table_id(taxon_code, record, mol_map):
    """
    Decide which translation table to use for one CDS record.

    Organelle-aware: mitochondrial sequences use the taxon's mitochondrial
    code, plastid sequences use PLASTID_TABLE, everything else uses the
    taxon's nuclear code. Falls back to the header's [transl_table=N] and
    then DEFAULT_TRANSL_TABLE.
    """
    header_tid = get_transl_table(record.description)   # None if absent
    nuclear = taxon_code.get("nuclear") if taxon_code else None
    mito = taxon_code.get("mito") if taxon_code else None
    mtype = classify_molecule(mol_map, record)

    if mtype == "Mitochondrion":
        taxon_tid = mito or nuclear
    elif mtype in ("Plastid", "Chloroplast", "Apicoplast"):
        taxon_tid = PLASTID_TABLE
    else:
        taxon_tid = nuclear

    if PREFER_HEADER_TRANSL_TABLE:
        return header_tid or taxon_tid or DEFAULT_TRANSL_TABLE
    return taxon_tid or header_tid or DEFAULT_TRANSL_TABLE


def get_codon_table(table_id):
    try:
        return CodonTable.unambiguous_dna_by_id[table_id]
    except KeyError:
        return CodonTable.unambiguous_dna_by_id[DEFAULT_TRANSL_TABLE]


def is_valid_cds(seq, table_id=DEFAULT_TRANSL_TABLE):
    """
    Strict CDS validation, aware of the record's resolved translation table:
      - starts with any start codon valid for that table (including
        alternative starts like TTG/CTG where the table defines them) [Fix #9]
      - length divisible by 3
      - ends with a valid stop codon for that table
      - contains only A/T/G/C
      - no internal in-frame stops (for that table)
    """
    s = str(seq).upper()
    t = get_codon_table(table_id)
    # Fix #9: accept every start codon defined by the record's resolved
    # translation table, rather than hard-coding ATG for table 1.
    starts = set(t.start_codons)
    stops = set(t.stop_codons)
    if len(s) % 3 != 0 or len(s) < 6:
        return False
    if s[:3] not in starts:
        return False
    if s[-3:] not in stops:
        return False
    if not all(c in "ATGC" for c in s):
        return False
    for i in range(3, len(s) - 3, 3):
        if s[i:i+3] in stops:
            return False
    return True


def reconnect_ftp():
    print("Reconnecting to FTP server...")
    try:
        ftp = FTP(FTP_HOST, timeout=60)
        ftp.login()
        ftp.set_pasv(True)
        return ftp
    except Exception as e:
        print(f"Failed to reconnect: {e}")
        return None


def ftp_cwd(ftp, path, retries=MAX_DOWNLOAD_RETRIES):
    """Change directory; if connection problem, try to reconnect and retry.
    Returns (success: bool, ftp: FTP)"""
    for attempt in range(retries):
        try:
            ftp.cwd(path)
            return True, ftp
        except error_perm:
            return False, ftp
        except NET_EXC:
            if attempt < retries - 1:
                ftp = reconnect_ftp()
                if not ftp:
                    return False, None
                continue
            return False, ftp
        except Exception:
            return False, ftp


def ftp_nlst(ftp, path=None, retries=MAX_DOWNLOAD_RETRIES):
    """List entries. If `path` is given, cwd() there first (and again after
    any reconnect), so a mid-listing reconnect can't silently list the
    FTP root/login directory instead of the intended one. [Fix #7]"""
    for attempt in range(retries):
        try:
            if path is not None:
                ftp.cwd(path)
            return ftp.nlst(), ftp
        except NET_EXC:
            if attempt < retries - 1:
                ftp = reconnect_ftp()
                if not ftp:
                    return [], None
                continue
            return [], ftp
        except Exception:
            return [], ftp


def ftp_download(ftp, remote_name, local_path, retries=MAX_DOWNLOAD_RETRIES):
    """Binary download with retry-on-network-error/corruption, so this
    matches the retry behavior of the main CDS/translated-CDS downloads
    below instead of giving up after a single attempt."""
    for attempt in range(retries):
        try:
            with open(local_path, "wb") as f:
                resp = ftp.retrbinary("RETR " + remote_name, f.write)
            if not str(resp).startswith("226"):
                raise IOError(f"unexpected FTP transfer response: {resp!r}")
            return True
        except NET_EXC as e:
            print(f"  network error downloading {remote_name} "
                  f"(attempt {attempt+1}/{retries}): {e} -> reconnecting")
            try:
                if os.path.exists(local_path):
                    os.remove(local_path)
            except Exception:
                pass
            if attempt < retries - 1:
                new_ftp = reconnect_ftp()
                if new_ftp:
                    ftp.__dict__.update(new_ftp.__dict__)
                    ftp.sock = new_ftp.sock
                    ftp.file = new_ftp.file
                continue
            return False
        except CORRUPT_DOWNLOAD_EXC as e:
            print(f"  corrupted/truncated {remote_name} "
                  f"(attempt {attempt+1}/{retries}): {e}")
            try:
                if os.path.exists(local_path):
                    os.remove(local_path)
            except Exception:
                pass
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
                continue
            return False
        except Exception as e:
            print(f"  could not download {remote_name}: {e}")
            try:
                if os.path.exists(local_path):
                    os.remove(local_path)
            except Exception:
                pass
            return False
    return False


def parse_assembly_report(local_path):
    """
    Return (taxid, organism_name, {accession: molecule_type}) from an
    *_assembly_report.txt.

    The tab-delimited table below the '#' header block has columns:
      0 Sequence-Name  1 Sequence-Role  2 Assigned-Molecule
      3 Assigned-Molecule-Location/Type  4 GenBank-Accn  5 Relationship
      6 RefSeq-Accn  7 Assembly-Unit  8 Sequence-Length  9 UCSC-style-name
    Column 3 is what flags 'Mitochondrion' / 'Plastid'. Both accession columns
    are keyed so the lookup works for GCA_ and GCF_ assemblies alike.
    """
    taxid, organism = "", ""
    mol = {}
    try:
        with open(local_path, "r", errors="replace") as f:
            for line in f:
                if line.startswith("#"):
                    low = line.lower()
                    if low.startswith("# organism name:"):
                        organism = line.split(":", 1)[1].strip()
                    elif low.startswith("# taxid:"):
                        taxid = line.split(":", 1)[1].strip()
                    continue
                cols = line.rstrip("\n").split("\t")
                if len(cols) >= 7:
                    mtype = cols[3].strip()
                    for acc in (cols[4].strip(), cols[6].strip()):
                        if acc and acc.lower() != "na":
                            mol[acc] = mtype
    except Exception as e:
        print(f"  could not parse assembly report: {e}")
    return taxid, organism, mol


def load_translated_cds(local_path):
    """
    Return a lookup dict from a *_translated_cds.faa.gz.

    NCBI uses '_prot_' in the protein FASTA IDs where the nucleotide file
    uses '_cds_', so the raw IDs never match. Key each protein under both
    its own ID and the '_cds_' form, plus its [protein_id=...] as a fallback.

    Fix (new): this used to swallow ALL exceptions internally (including
    zlib/gzip corruption and UnicodeDecodeError from truncated downloads)
    and just return whatever was parsed so far, printing a warning. That
    made corrupted downloads permanently silent - the caller had no way to
    know parsing failed partway through, and no way to retry. Now
    corruption/parsing errors propagate up so the caller can re-download
    and retry, exactly like the CDS file logic below.
    """
    prots = {}
    with gzip.open(local_path, "rt") as handle:
        for record in SeqIO.parse(handle, "fasta"):
            prot = str(record.seq).upper()
            prots[record.id] = prot
            prots[record.id.replace("_prot_", "_cds_")] = prot
            pid = get_protein_id(record.description)
            if pid:
                prots.setdefault(pid, prot)
    return prots


def lookup_protein(proteins, record):
    """Find the protein for a CDS record, trying ID forms then protein_id."""
    if not proteins:
        return ""
    for key in (record.id,
                record.id.replace("_cds_", "_prot_"),
                get_protein_id(record.description)):
        if key and key in proteins:
            return proteins[key]
    return ""


def base_species_key(org_dir_name):
    parts = org_dir_name.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else org_dir_name


def choose_preferred_organism_for_base(base, candidates):
    # Prefer exact "Genus_species" directory if present, otherwise the one with fewest extra tokens
    if base in candidates:
        return base
    scored = []
    for name in candidates:
        extra = max(0, len(name.split("_")) - 2)
        scored.append((extra, name))
    scored.sort(key=lambda x: (x[0], x[1]))
    return scored[0][1] if scored else None


def choose_assembly_dir(ftp, base_dir, prefer_newest=False):
    # Fix #7: use ftp_nlst's own path-cwd + reconnect-safe cwd instead of a
    # separate ftp_cwd() call that could go stale across a reconnect.
    entries, ftp = ftp_nlst(ftp, path=base_dir)
    if not entries or not ftp:
        return None, ftp
    dirs = [d for d in entries if d and ("/" not in d)]
    # Fix #8: sort assembly directories numerically by accession/version
    # instead of lexicographically, so "newest" is chosen correctly.
    gcf = sorted([d for d in dirs if d.startswith("GCF")],
                 key=_assembly_sort_key, reverse=prefer_newest)
    if gcf:
        return gcf[0], ftp
    dirs_sorted = sorted(dirs, key=_assembly_sort_key, reverse=prefer_newest)
    return (dirs_sorted[0] if dirs_sorted else None), ftp


# ---------- Resume helpers ----------
def strip_species_rows(csv_path, species_to_strip):
    """
    Remove all rows for one species from an existing CSV.

    Used so a possibly-incomplete last species from a prior crashed/killed
    run gets rebuilt from scratch on resume instead of being permanently
    treated as complete. [Fix #2]
    """
    if not species_to_strip or not os.path.exists(csv_path):
        return 0
    tmp_path = csv_path + ".tmp"
    removed = 0
    with open(csv_path, "r", newline="") as infile, \
            open(tmp_path, "w", newline="") as outfile:
        reader = csv.DictReader(infile)
        writer = csv.DictWriter(outfile, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in reader:
            if row.get("Species") == species_to_strip:
                removed += 1
                continue
            writer.writerow(row)
    os.replace(tmp_path, csv_path)
    return removed


def load_resume_state(csv_path: str):
    """
    Returns:
      total_rows (int): number of CDS rows already in CSV (header excluded)
      species_seen (set[str]): set of species names already present in CSV
      last_species (str|None): Species value from the last data row (if any)
      existing_code_counts (defaultdict): GeneticCode -> row count [Fix #5]
      existing_molecule_counts (defaultdict): Molecule -> row count [Fix #5]
    """
    existing_code_counts = defaultdict(int)
    existing_molecule_counts = defaultdict(int)

    if not os.path.exists(csv_path):
        return 0, set(), None, existing_code_counts, existing_molecule_counts

    species_seen = set()
    last_species = None
    total_rows = 0
    with open(csv_path, "r", newline="") as f:
        try:
            reader = csv.DictReader(f)
            for row in reader:
                # Fix #6: count every row, not only ones with a Species value.
                total_rows += 1
                sp = row.get("Species")
                if sp:
                    species_seen.add(sp)
                    last_species = sp
                code = row.get("GeneticCode")
                if code:
                    try:
                        existing_code_counts[int(code)] += 1
                    except ValueError:
                        pass
                existing_molecule_counts[row.get("Molecule") or "unknown"] += 1
        except Exception as e:
            # If the file is truncated but readable up to some point,
            # we'll count what we can and resume.
            print(f"Warning: issue reading existing CSV for resume: {e}. "
                  f"Will resume based on rows parsed so far.")

    return total_rows, species_seen, last_species, existing_code_counts, existing_molecule_counts


def open_writer_append(csv_path: str):
    """Open CSV in append mode; write header only if creating a new file."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    f = open(csv_path, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
    if not file_exists:
        writer.writeheader()
        f.flush()
        os.fsync(f.fileno())
    return f, writer
# ------------------------------------


# =========================
# Main
# =========================
def main():
    # --- taxid -> genetic code cache (persists across runs) ---
    load_taxid_cache()

    # --- Connect FTP ---
    ftp = FTP(FTP_HOST, timeout=60)
    ftp.login()
    ftp.set_pasv(True)

    # Running counters (across all groups)
    total_written = 0
    dropped_duplicates = 0
    species_with_any = set()
    code_counts = defaultdict(int)       # genetic code -> rows written
    molecule_counts = defaultdict(int)   # molecule type -> rows written
    taxid_lookup_failures = 0

    for group in ORGANISM_GROUPS:
        out_csv = group_csv_path(group)
        work_dir = os.path.dirname(out_csv) or "."
        os.makedirs(work_dir, exist_ok=True)

        # --- Resume state from existing CSV for this group ---
        (start_total_written, species_already_in_csv, last_species,
         existing_code_counts, existing_molecule_counts) = load_resume_state(out_csv)

        if start_total_written > 0:
            msg = (f"Resume mode: found {start_total_written:,} existing CDS rows across "
                   f"{len(species_already_in_csv):,} species in {out_csv}.")
            if last_species:
                # Fix #2: the last species in the file may have been mid-write
                # when a prior run crashed. Strip it and let it be reprocessed
                # from scratch rather than skipping it as "done".
                removed = strip_species_rows(out_csv, last_species)
                msg += (f" Removed {removed:,} rows for last species '{last_species}' "
                        f"(may have been incomplete) so it will be reprocessed.")
                (start_total_written, species_already_in_csv, last_species,
                 existing_code_counts, existing_molecule_counts) = load_resume_state(out_csv)
            print(msg)
        else:
            print(f"No existing {out_csv} found; starting fresh.")

        out_file, writer = open_writer_append(out_csv)
        total_written += start_total_written
        species_with_any |= species_already_in_csv
        # Fix #5: fold counts from existing CSV rows into the running tallies
        # so the final summary reflects the whole dataset, not just this run.
        for tid, cnt in existing_code_counts.items():
            code_counts[tid] += cnt
        for mt, cnt in existing_molecule_counts.items():
            molecule_counts[mt] += cnt

        group_path = os.path.join(BASE_PATH, group)
        entries, ftp = ftp_nlst(ftp, path=group_path)
        if not entries or not ftp:
            print(f"Skipping group {group}: cannot access {group_path}")
            out_file.close()
            continue

        organisms = [d for d in sorted(entries) if d and "." not in d and not d.startswith("assembly_")]
        if not organisms:
            print(f"No organism directories found under {group_path}")
            out_file.close()
            continue

        # Map base species -> list of org dirs, then filter out ones already present in CSV
        species_to_dirs = defaultdict(list)
        for org in organisms:
            species_to_dirs[base_species_key(org)].append(org)

        print(f"\nProcessing group: {group}\n base species count: {len(species_to_dirs)}")
        # Only process species not already present in the CSV
        to_process = [(bs, species_to_dirs[bs]) for bs in sorted(species_to_dirs) if bs not in species_already_in_csv]

        if not to_process:
            print("Nothing new to process for this group (all species already in CSV).")
            out_file.close()
            continue

        for base_sp, org_dirs in to_process:
            chosen_org = choose_preferred_organism_for_base(base_sp, org_dirs)
            if not chosen_org:
                continue

            reference_dir = f"{group_path}/{chosen_org}/reference"
            latest_dir = f"{group_path}/{chosen_org}/latest_assembly_versions"
            all_dir = f"{group_path}/{chosen_org}/all_assembly_versions"

            asm_dir = None
            path_choice = None

            asm_dir, ftp = choose_assembly_dir(ftp, reference_dir, prefer_newest=False)
            if asm_dir:
                path_choice = "reference"
                assembly_root = f"{reference_dir}/{asm_dir}"
            else:
                asm_dir, ftp = choose_assembly_dir(ftp, latest_dir, prefer_newest=True)
                if asm_dir:
                    path_choice = "latest_assembly_versions"
                    assembly_root = f"{latest_dir}/{asm_dir}"
                else:
                    asm_dir, ftp = choose_assembly_dir(ftp, all_dir, prefer_newest=True)
                    if asm_dir:
                        path_choice = "all_assembly_versions"
                        assembly_root = f"{all_dir}/{asm_dir}"
                    else:
                        print(f"{chosen_org}: no /reference, /latest_assembly_versions, or /all_assembly_versions; skipping")
                        continue

            entries, ftp = ftp_nlst(ftp, path=assembly_root)
            if not entries or not ftp:
                print(f"{chosen_org}: cannot access {assembly_root}; skipping")
                continue

            cds_files = sorted([f for f in entries if f.endswith("_cds_from_genomic.fna.gz")])
            if not cds_files:
                print(f"{chosen_org}: no CDS file in {path_choice}/{asm_dir}; skipping")
                continue

            # --- assembly report: taxid, organism name, accession -> molecule type ---
            taxid, organism_name, mol_map = "", "", {}
            report_files = [f for f in entries if f.endswith("_assembly_report.txt")]
            if report_files:
                report_local = os.path.join(work_dir, report_files[0])
                ok, ftp = ftp_cwd(ftp, assembly_root)
                if ok and ftp and ftp_download(ftp, report_files[0], report_local):
                    taxid, organism_name, mol_map = parse_assembly_report(report_local)
                    try:
                        os.remove(report_local)
                    except Exception:
                        pass
            n_mito_seqs = sum(1 for v in set(mol_map.items()) if v[1] == "Mitochondrion")
            if n_mito_seqs:
                print(f"{chosen_org}: assembly includes mitochondrial sequence")

            # --- genetic code from the taxid (NCBI taxonomy) ---
            taxon_code = fetch_genetic_code_for_taxid(taxid) if taxid else None
            if taxon_code:
                mito_note = f", mito={taxon_code['mito']}" if taxon_code.get("mito") else ""
                print(f"{chosen_org}: taxid {taxid} -> genetic code {taxon_code['nuclear']}{mito_note}")
            else:
                taxid_lookup_failures += 1
                print(f"{chosen_org}: no genetic code for taxid '{taxid}'; "
                      f"falling back to header/[default={DEFAULT_TRANSL_TABLE}]")

            # --- translated CDS: NCBI's own protein sequences ---
            # Fix (new): this now retries on corrupted/truncated downloads,
            # exactly like the main CDS file loop below. Previously this was
            # a single download + single parse attempt, and any zlib/gzip
            # corruption (or a UnicodeDecodeError from a truncated stream)
            # was silently swallowed inside load_translated_cds(), leaving
            # the Protein column permanently blank for that species with no
            # retry. That was the same underlying bug as the CDS file issue,
            # just on a different code path that the previous fix missed.
            proteins = {}
            faa_files = sorted([f for f in entries if f.endswith("_translated_cds.faa.gz")])
            if faa_files:
                faa_remote = faa_files[0]
                faa_local = os.path.join(work_dir, faa_remote)
                for faa_attempt in range(MAX_DOWNLOAD_RETRIES):
                    try:
                        ok, ftp = ftp_cwd(ftp, assembly_root)
                        if not ok or not ftp:
                            raise ConnectionError("could not cwd to assembly_root before faa download")

                        with open(faa_local, "wb") as f:
                            faa_resp = ftp.retrbinary("RETR " + faa_remote, f.write)

                        # Same integrity check as the CDS download: NCBI's FTP
                        # server replies "226 Transfer complete" on success.
                        if not str(faa_resp).startswith("226"):
                            raise IOError(f"unexpected FTP transfer response: {faa_resp!r}")

                        proteins = load_translated_cds(faa_local)
                        break  # success

                    except NET_EXC as e:
                        print(f"{chosen_org}: network error downloading {faa_remote} "
                              f"(attempt {faa_attempt+1}/{MAX_DOWNLOAD_RETRIES}): {e} -> reconnecting")
                        ftp = reconnect_ftp()
                        if not ftp:
                            break
                        ok, ftp = ftp_cwd(ftp, assembly_root)
                        if not ok or not ftp:
                            break
                        # retry loop continues

                    except (zlib.error, EOFError, UnicodeDecodeError) as e:
                        print(f"{chosen_org}: corrupted/truncated {faa_remote} "
                              f"(attempt {faa_attempt+1}/{MAX_DOWNLOAD_RETRIES}): {e}")
                        if faa_attempt < MAX_DOWNLOAD_RETRIES - 1:
                            time.sleep(1.0 * (faa_attempt + 1))
                            continue  # retry: re-download from scratch
                        else:
                            print(f"{chosen_org}: giving up on {faa_remote} after "
                                  f"{MAX_DOWNLOAD_RETRIES} corrupted attempts; "
                                  f"Protein column will be blank")

                    except Exception as e:
                        print(f"{chosen_org}: could not parse translated CDS "
                              f"({faa_remote}): {e}")
                        break
                    finally:
                        try:
                            if os.path.exists(faa_local):
                                os.remove(faa_local)
                        except Exception:
                            pass
            if not proteins:
                print(f"{chosen_org}: no usable translated_cds.faa.gz; Protein column will be blank")

            unique_written_this_species = 0
            local_file = None

            # Fix #1/#3: a plain per-species set. Correctly checked with
            # `seq in seen_cds_for_species`. Since it's created fresh for
            # each species and this loop body handles exactly one species
            # at a time, there is no need for the old defaultdict(set) plus
            # .pop() pattern - and no risk of dedup leaking across retries
            # or across species.
            seen_cds_for_species = set()

            for cds_file in cds_files:
                local_file = os.path.join(work_dir, cds_file)
                for attempt in range(MAX_DOWNLOAD_RETRIES):
                    try:
                        print(f"{chosen_org}: downloading {cds_file} [{path_choice}] "
                              f"(try {attempt+1}/{MAX_DOWNLOAD_RETRIES})")
                        ok, ftp = ftp_cwd(ftp, assembly_root)
                        if not ok or not ftp:
                            raise ConnectionError("could not cwd to assembly_root before download")

                        with open(local_file, "wb") as f:
                            transfer_resp = ftp.retrbinary("RETR " + cds_file, f.write)

                        # Fix: NCBI's FTP server replies "226 Transfer
                        # complete" on success. If retrbinary() returns
                        # anything else, the connection may have been cut
                        # mid-transfer without raising an exception, silently
                        # leaving a truncated local file. Treat this as a
                        # corrupt/partial download so it gets retried below
                        # instead of being handed to gzip/SeqIO as if it
                        # were complete.
                        if not str(transfer_resp).startswith("226"):
                            raise IOError(
                                f"unexpected FTP transfer response: {transfer_resp!r}"
                            )

                        with gzip.open(local_file, "rt") as handle:
                            for record in SeqIO.parse(handle, "fasta"):
                                seq = str(record.seq).upper()
                                molecule = classify_molecule(mol_map, record)
                                table_id = resolve_table_id(taxon_code, record, mol_map)
                                if not is_valid_cds(seq, table_id):
                                    continue

                                # Deduplicate WITHIN this base species (keep the first, drop later ones)
                                if seq in seen_cds_for_species:
                                    dropped_duplicates += 1
                                    continue

                                seen_cds_for_species.add(seq)
                                writer.writerow({
                                    "CDS": seq,
                                    "Protein": lookup_protein(proteins, record),
                                    "Species": base_sp,  # base species (Genus_species)
                                    "ID": record.id,
                                    "Group": group,
                                    "PathChoice": path_choice,
                                    "TaxID": taxid,
                                    "OrganismName": organism_name,
                                    "Molecule": molecule,
                                    "GeneticCode": table_id
                                })
                                code_counts[table_id] += 1
                                molecule_counts[molecule or "unknown"] += 1
                                unique_written_this_species += 1
                                total_written += 1

                        # Successful parse for this file; move on to next CDS file
                        break

                    except NET_EXC as e:
                        print(f"Network error while processing {chosen_org} ({cds_file}): {e} -> reconnecting")
                        ftp = reconnect_ftp()
                        if not ftp:
                            break
                        ok, ftp = ftp_cwd(ftp, assembly_root)
                        if not ok or not ftp:
                            break
                        # retry loop continues

                    except CORRUPT_DOWNLOAD_EXC as e:
                        # Fix: zlib/gzip decompression errors (e.g. "invalid
                        # distance code", "too many length or distance
                        # symbols") mean the .gz file was truncated or
                        # corrupted in transit, NOT a fatal parsing bug.
                        # Remove the bad file and retry the download instead
                        # of giving up on the whole species after one try.
                        print(f"Corrupted/truncated download for {chosen_org} "
                              f"({cds_file}), attempt {attempt+1}/{MAX_DOWNLOAD_RETRIES}: {e}")
                        try:
                            if os.path.exists(local_file):
                                os.remove(local_file)
                        except Exception:
                            pass
                        if attempt < MAX_DOWNLOAD_RETRIES - 1:
                            time.sleep(1.5 * (attempt + 1))
                            continue  # retry: re-download from scratch
                        else:
                            print(f"Giving up on {cds_file} after {MAX_DOWNLOAD_RETRIES} "
                                  f"corrupted-download attempts")
                            break

                    except Exception as e:
                        print(f"Error processing {chosen_org} ({cds_file}): {e}\n{traceback.format_exc()}")
                        break
                    finally:
                        try:
                            if local_file and os.path.exists(local_file):
                                os.remove(local_file)
                        except Exception:
                            pass

            if unique_written_this_species > 0:
                species_with_any.add(base_sp)
                # Flush to disk at species boundary for safety
                try:
                    out_file.flush()
                    os.fsync(out_file.fileno())
                except Exception:
                    pass

            save_taxid_cache()
            print(f"Total unique CDS ={total_written:,}")
            time.sleep(0.2)

        # Close this group's output file
        try:
            out_file.close()
        except Exception:
            pass

    try:
        ftp.quit()
    except Exception:
        pass

    save_taxid_cache()

    # === STATS: final roll-up ===
    total_species = len(species_with_any)
    print("\n========== SUMMARY ==========")
    print(f"Total CDS written: {total_written:,}")
    print(f"Total species with >=1 CDS: {total_species:,}")
    print(f"Total duplicate CDS dropped (within-species): {dropped_duplicates:,}")
    print(f"Taxid genetic-code lookup failures: {taxid_lookup_failures:,}")
    if code_counts:
        print("Rows by genetic code:")
        for tid in sorted(code_counts):
            # Fix #4: print the actual count for this key, not the whole dict.
            print(f"  table {tid}: {code_counts[tid]:,}")
    if molecule_counts:
        print("Rows by molecule type:")
        for mt in sorted(molecule_counts):
            # Fix #4: print the actual count for this key, not the whole dict.
            print(f"  {mt}: {molecule_counts[mt]:,}")
    for group in ORGANISM_GROUPS:
        print(f"Output: {group_csv_path(group)}")


if __name__ == "__main__":
    main()
