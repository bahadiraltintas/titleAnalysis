"""Prepare a strictly blinded annotation handoff and validate returned files."""
import json
import re
from pathlib import Path

import pandas as pd

from . import build_validation_sample, fetch_openalex

PROMPT = Path(__file__).resolve().parents[1] / "llm_validation" / "annotation_prompt.md"
REQUEST = "llm_validation_request"
RESPONSE = "llm_validation_response"
ANNOTATIONS = "llm_validation_annotations.csv"
MANIFEST = "llm_annotation_manifest.json"


def render_prompt(cfg):
    """Render the configured template definitions in the standalone prompt."""
    prompt = PROMPT.read_text(encoding="utf-8")
    rows = ["| Code | Case-insensitive anchored regex (applied through first literal colon) |",
            "|---|---|"]
    for name, pattern in cfg["features"]["regex_templates"].items():
        if name != "has_colon":
            rows.append(f"| {name} | `{pattern.replace('|', chr(92)+'|')}` |")
    start = "<!-- BEGIN CONFIGURED TEMPLATES -->"
    end = "<!-- END CONFIGURED TEMPLATES -->"
    return prompt.split(start, 1)[0] + start + "\n" + "\n".join(rows) + "\n" + end + prompt.split(end, 1)[1]


def export_request(blind, source, cfg, root):
    root = Path(root)
    dest = root / REQUEST
    dest.mkdir(parents=True, exist_ok=True)
    # Copy only the blind sample; never copy the audit key or weights.
    if list(blind.columns) != build_validation_sample.BLIND_COLUMNS:
        raise ValueError("Unexpected blinded sample schema.")
    if not blind[build_validation_sample.MANUAL_COLUMNS].fillna("").eq("").all().all():
        raise ValueError("Blinded sample unexpectedly contains annotations.")
    source = Path(source)
    sample = dest / "validation_sample.csv"
    prompt = dest / "annotation_prompt.md"
    fetch_openalex.atomic_write(sample, lambda p: p.write_bytes(source.read_bytes()))
    fetch_openalex.atomic_write(prompt, lambda p: p.write_text(render_prompt(cfg), encoding="utf-8"))
    return [sample, prompt]


def validate_labels(labels, blind, cfg):
    """Check format and identity without correcting the annotator’s judgments."""
    if list(labels.columns) != build_validation_sample.BLIND_COLUMNS or len(labels) != len(blind):
        raise ValueError("Annotation CSV schema or row count mismatch.")
    if not labels.validation_id.is_unique or any(
        labels[k].tolist() != blind[k].astype(str).tolist() for k in ("validation_id", "title")
    ):
        raise ValueError("Annotation IDs, titles or row order mismatch.")
    for col, values in (
        ("manual_has_ascii_colon", {"0","1","U"}),
        ("manual_first_colon_is_subtitle_separator", {"0","1","U","NA"}),
        ("manual_opening_ing_verb", {"0","1","U"}),
    ):
        if not labels[col].isin(values).all():
            raise ValueError(f"Invalid or blank categorical label: {col}")
    no_colon = ~blind.title.str.contains(":", regex=False)
    if not labels.loc[no_colon, "manual_first_colon_is_subtitle_separator"].eq("NA").all():
        raise ValueError("Subtitle label must be NA when no literal colon exists.")
    if labels.loc[~no_colon, "manual_first_colon_is_subtitle_separator"].eq("NA").any():
        raise ValueError("Subtitle label cannot be NA for colon-bearing titles.")
    for col in ("manual_pre_colon_text", "manual_post_colon_text"):
        if labels[col].str.strip().eq("").any():
            raise ValueError(f"Missing segment value: {col}; use NA for empty segments.")
        if not labels.loc[no_colon, col].eq("NA").all():
            raise ValueError(f"{col} must be NA for colon-free titles.")
    names = set(cfg["features"]["regex_templates"]) - {"has_colon"}
    for label in labels.manual_template_labels:
        if label in {"NONE","U"}:
            continue
        parts = label.split("|")
        if not parts or len(parts) != len(set(parts)) or not set(parts).issubset(names):
            raise ValueError("Invalid template code or separator.")
    if not labels.loc[no_colon, "manual_template_labels"].eq("NONE").all():
        raise ValueError("Colon-free titles must have template label NONE.")


def load_response(blind, cfg, root):
    """Return (labels, metadata, state); no response gives None, requiring new annotations."""
    root = Path(root)
    path = root / RESPONSE / ANNOTATIONS
    metadata_path = root / RESPONSE / MANIFEST
    if not path.exists() and not metadata_path.exists():
        return None, None, None
    state = {"status": "invalid_annotations", "source": "returned blinded LLM response"}
    try:
        if not path.is_file() or not metadata_path.is_file():
            raise ValueError("Both response files are required.")
        labels = pd.read_csv(path, keep_default_na=False, dtype=str, encoding="utf-8")
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("Annotation manifest must be a JSON object.")
        required = {"status", "input_file", "output_file", "row_count", "provider", "model_id",
                    "annotated_at_utc", "temperature", "top_p", "input_sha256", "prompt_sha256", "notes"}
        if not required.issubset(meta):
            raise ValueError("Annotation manifest is missing required fields.")
        if meta["status"] != "completed":
            raise ValueError("LLM manifest does not declare a completed annotation.")
        if (meta["input_file"] != "validation_sample.csv" or meta["output_file"] != ANNOTATIONS
                or type(meta["row_count"]) is not int or meta["row_count"] != len(blind)):
            raise ValueError("Annotation manifest file names or count mismatch.")
        validate_labels(labels,blind,cfg)
        hash_status = {}
        for field, filename in (("input_sha256","validation_sample.csv"),("prompt_sha256","annotation_prompt.md")):
            value = meta[field]
            if value is None:
                hash_status[field] = "not_reported"
            elif isinstance(value,str) and re.fullmatch(r"[0-9a-f]{64}",value) and value == fetch_openalex.file_hash(root / REQUEST / filename):
                hash_status[field] = "verified"
            else:
                raise ValueError(f"Returned {field} does not match the current request.")
        state = {"status": "completed", "source": ("OpenAI API blinded LLM response (not human gold standard)" if meta.get("transport")=="openai_responses_api" else "returned blinded LLM response (not human gold standard)"),
                 "n": len(labels), "annotations_sha256": fetch_openalex.file_hash(path),
                 "annotation_manifest_sha256": fetch_openalex.file_hash(metadata_path),
                 "reported_metadata": meta, "hash_status": hash_status}
        return labels, meta, state
    except (OSError, ValueError, TypeError, KeyError) as exc:
        state["reason"] = str(exc)
        return None, None, state
