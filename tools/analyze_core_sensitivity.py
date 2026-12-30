"""Recompute the existing title analyses using confirmed OpenAlex core records only.

Run from the project root: python -m tools.analyze_core_sensitivity
The verified original corpus is reused; no API requests or main output edits.
"""
import argparse
import json
import logging
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from . import analyze_stats, extract_features, fetch_openalex


def select_core(corpus):
    if "is_xpac" not in corpus:
        raise ValueError("The original corpus has no is_xpac column.")
    flag = corpus["is_xpac"].astype("string").str.strip().str.lower()
    missing = flag.isna() | flag.eq("").fillna(False)
    core = flag.eq("false").fillna(False)
    expansion = flag.eq("true").fillna(False)
    if not (core | expansion | missing).all():
        raise ValueError("Unexpected is_xpac value; refusing to guess corpus membership.")
    audit = pd.DataFrame({
        "year": corpus["year"],
        "all_n": 1,
        "core_n": core.astype(int),
        "expansion_n": expansion.astype(int),
        "unknown_n": missing.astype(int),
    }).groupby("year", as_index=False).sum()
    audit["core_share"] = audit["core_n"] / audit["all_n"]
    audit["expansion_share"] = audit["expansion_n"] / audit["all_n"]
    if (audit["core_n"] == 0).any():
        raise ValueError("One or more years have no confirmed core records.")
    return corpus.loc[core].reset_index(drop=True), audit


def run(corpus, cfg, logger=None):
    """Recompute full statistics for verified core rows, including configured year exclusion."""
    from .output_utils import publish
    logger = logger or logging.getLogger(__name__)
    output = Path(cfg["study"]["output_dir"]) / "sensitivity" / "core_only"
    core, audit = select_core(corpus)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".core_only_", dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        work, markers, names = extract_features.run(core, cfg, logger)
        analyze_stats.run(work, markers, names, cfg, stage, logger)
        audit.to_csv(stage / "corpus_selection_audit.csv", index=False)
        metadata = {
            "selection": "is_xpac == False; explicit true and missing excluded",
            "source_dataset_sha256": fetch_openalex.file_hash(cfg["study"]["data_path"]),
            "all_n": len(corpus), "core_n": len(core),
            "expansion_n": int(audit.expansion_n.sum()), "unknown_n": int(audit.unknown_n.sum()),
            "excluded_years_secondary": cfg["study"].get("sensitivity_exclude_years", []),
            "note": "Same definitions and annual rarefaction rule. Compare changes within each corpus."
        }
        metadata["artifacts_sha256"] = {
            str(f.relative_to(stage)): fetch_openalex.file_hash(f)
            for f in sorted(stage.rglob("*")) if f.is_file()
        }
        fetch_openalex.write_json(stage / "core_sensitivity_manifest.json", metadata)
        publish(stage, output, "core_sensitivity_manifest.json")
    logger.info("Completed core sensitivity: %s", output)
    return metadata

if __name__ == "__main__":
    raise SystemExit("Run python pipeline.py instead.")
