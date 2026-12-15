"""Protein ID mapping between the network (UniProt accessions) and proteomics data (gene symbols).

CPTAC reports proteins by gene symbol (e.g. FASN); the HyperOnco network uses UniProt
accessions (e.g. P49327).

Strategy (robust to UniProt's limits on query length):
  1. ONE request downloads accession + gene names for the whole human proteome
     (query organism_id:9606, a few MB of TSV); we match the network's accessions locally.
  2. Accessions not found there (other species, secondary/merged accessions) are looked up
     one small batch at a time. If UniProt refuses a batch, it is split until the bad
     accession is isolated and skipped; UniProt's own error message is shown.

API: https://rest.uniprot.org/uniprotkb/stream  (TSV, no key required)
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from .http import session

UNIPROT_STREAM = "https://rest.uniprot.org/uniprotkb/stream"
FIELDS = "accession,gene_primary,gene_names"
COLUMNS = ["accession", "gene_primary", "gene_names"]


class UniProtError(RuntimeError):
    pass


def _get_tsv(sess, query: str, timeout: int = 600) -> pd.DataFrame:
    r = sess.get(UNIPROT_STREAM, params={"query": query, "fields": FIELDS, "format": "tsv"}, timeout=timeout)
    if r.status_code >= 400:
        raise UniProtError(f"UniProt HTTP {r.status_code}: {(getattr(r, 'text', '') or '').strip()[:300]}")
    if not r.text.strip():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(io.StringIO(r.text), sep="\t", dtype=str)
    df = df.iloc[:, :3]
    df.columns = COLUMNS
    return df


def _lookup(sess, accs: list[str], quiet: bool, errors: list) -> list[pd.DataFrame]:
    """Small-batch lookup that splits a refused batch until the offending accession is isolated."""
    try:
        df = _get_tsv(sess, " OR ".join(f"accession:{a}" for a in accs), timeout=120)
        if len(accs) == 1 and len(df) == 1 and df.accession.iloc[0] != accs[0]:
            df = df.assign(accession=accs[0])        # secondary (merged) accession: keep the network's ID
        return [df]
    except UniProtError as e:
        if len(accs) == 1:
            errors.append((accs[0], str(e)))
            return []
        mid = len(accs) // 2
        return _lookup(sess, accs[:mid], quiet, errors) + _lookup(sess, accs[mid:], quiet, errors)


def fetch_mapping(accessions: list[str], out_csv: Path, batch: int = 25, sess=None, quiet: bool = False,
                  organism_id: int = 9606) -> pd.DataFrame:
    """Accession -> primary gene name + all gene names for the given accessions (cached in out_csv)."""
    out_csv = Path(out_csv)
    wanted = sorted(set(accessions))
    cached = pd.read_csv(out_csv, dtype=str) if out_csv.exists() else pd.DataFrame(columns=COLUMNS)
    todo = sorted(set(wanted) - set(cached.accession))
    if not todo:
        return cached
    sess = sess or session()
    found = []

    # 1) whole human proteome in one request
    if not quiet:
        print(f"UniProt: downloading gene names for all organism {organism_id} entries (one request, a few MB) …")
    try:
        prot = _get_tsv(sess, f"organism_id:{organism_id}")
        hit = prot[prot.accession.isin(todo)]
        found.append(hit)
        if not quiet:
            print(f"  {len(prot):,} UniProt entries downloaded; {len(hit):,} of {len(todo):,} network accessions matched")
    except UniProtError as e:
        if not quiet:
            print(f"  proteome download refused ({e}); falling back to small batches")
    rest = sorted(set(todo) - set(pd.concat(found).accession if found else []))

    # 2) the remainder, in small batches (single accessions for secondary IDs)
    errors: list = []
    if rest:
        if not quiet:
            print(f"UniProt: looking up the remaining {len(rest):,} accessions in batches of {batch} …")
        for i in range(0, len(rest), batch):
            part = rest[i:i + batch]
            got = pd.concat(_lookup(sess, part, quiet, errors) or [pd.DataFrame(columns=COLUMNS)])
            missing = [a for a in part if a not in set(got.accession)]
            found.append(got)
            for a in missing:                           # merged/secondary accessions come back under a new ID
                if not any(a == x for x, _ in errors):
                    found += _lookup(sess, [a], quiet, errors)
            if not quiet and ((i // batch) % 20 == 0 or i + batch >= len(rest)):
                print(f"  {min(i + batch, len(rest)):,} / {len(rest):,}")
    if errors and not quiet:
        print(f"  {len(errors)} accession(s) refused by UniProt and skipped, e.g. {errors[0][0]}: {errors[0][1][:160]}")

    new = pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=COLUMNS)
    out = pd.concat([cached, new], ignore_index=True)
    out = out[out.accession.isin(wanted)].drop_duplicates("accession")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out


def gene_to_accession(mapping: pd.DataFrame, network_ids: list[str]) -> dict[str, str]:
    """Gene symbol -> network accession. Primary gene names win over synonyms; ambiguous synonyms are dropped."""
    netset = set(network_ids)
    primary, synonym = {}, {}
    for acc, gp, gn in mapping[["accession", "gene_primary", "gene_names"]].fillna("").itertuples(index=False):
        if acc not in netset:
            continue
        if gp:
            primary.setdefault(gp.upper(), acc)
        for g in gn.split():
            synonym.setdefault(g.upper(), set()).add(acc)
    out = dict(primary)
    for g, accs in synonym.items():
        if g not in out and len(accs) == 1:
            out[g] = next(iter(accs))
    return out


def map_columns(df: pd.DataFrame, gene_to_acc: dict[str, str], network_ids: list[str]) -> tuple[pd.DataFrame, dict]:
    """Rename proteomics columns (gene symbols or accessions) to network accessions; average duplicates."""
    netset = set(network_ids)
    cols = {}
    for c in df.columns:
        key = str(c).split(":")[-1].strip()
        acc = key if key in netset else gene_to_acc.get(key.upper())
        if acc:
            cols[c] = acc
    mapped = df[list(cols)].rename(columns=cols)
    mapped = mapped.T.groupby(level=0).mean().T            # several gene columns -> one accession: average
    info = {"input_columns": int(df.shape[1]), "mapped_columns": len(cols), "network_proteins_covered": int(mapped.shape[1]),
            "network_proteins_total": len(netset), "coverage": mapped.shape[1] / max(len(netset), 1)}
    return mapped, info
