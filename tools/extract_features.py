"""Extract reproducible title-opening and structural features.

The first literal ASCII colon defines the pre/post segments. Colon-free
titles are retained for overall rates; their segment features are missing.
No authorship or AI-use labels are inferred.
"""

import argparse
import logging
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

# Unicode letters/digits, preserving internal hyphens and apostrophes.
TOKEN_RE = re.compile(r"[^\W_]+(?:['-][^\W_]+)*", re.UNICODE)
TOKEN_TRANSLATION = str.maketrans({"’": "'", "‘": "'", "‐": "-", "‑": "-"})
FEATURE_PREFIX = "tpl_"


def normalize_for_tokens(text):
    """Only token-level normalization; raw titles and the ASCII split are preserved."""
    return unicodedata.normalize("NFKC", text).translate(TOKEN_TRANSLATION).casefold()


def tokenize(text):
    if not isinstance(text, str):
        return []
    return TOKEN_RE.findall(normalize_for_tokens(text))


def opening_ngram(tokens, n):
    """Exactly n initial tokens, or missing when the segment is too short."""
    if len(tokens) < n:
        return None
    return " ".join(tokens[:n])


def split_title(title):
    """Return literal colon count and first-colon segments without dropping titles."""
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Titles must be nonempty strings.")
    count = title.count(":")
    if not count:
        return 0, None, None
    left, _, right = title.partition(":")
    return count, left.strip(), right.strip()


def gerund_heuristic(tokens, stopwords, min_length=5):
    """Suffix heuristic, not a part-of-speech classifier."""
    if not tokens:
        return None
    first = tokens[0]
    return int(first.endswith("ing") and len(first) >= min_length and first not in stopwords)


def segment_shape(tokens, stopwords, min_length):
    """Coarse shape: first-token heuristic and token count, capped at ten."""
    if not tokens:
        return None
    head = "GERUND" if gerund_heuristic(tokens, stopwords, min_length) else "WORD"
    return f"{head}_{min(len(tokens), 10)}"


def title_shape(title, stopwords, min_length):
    """Whole-title legacy shape feature, separated by ASCII colons/questions."""
    parts = re.split(r"([:?])", title)
    result = []
    for part in parts:
        if part in (":", "?"):
            result.append(part)
        else:
            shape = segment_shape(tokenize(part), stopwords, min_length)
            if shape is not None:
                result.append(shape)
    return " ".join(result) or None


def validate_features(cfg):
    spec = cfg["features"]
    if spec.get("colon_character") != ":" or spec.get("colon_split") != "first":
        raise ValueError("Study segmentation must use the first literal ASCII colon.")
    if spec.get("primary_segment") != "pre_colon":
        raise ValueError("The primary analysis segment must be pre_colon.")
    openings = spec["opening_ngram_sizes"]
    paired = spec["paired_ngram_sizes"]
    for sizes in (openings, paired):
        if (not isinstance(sizes, list) or not sizes
                or any(type(n) is not int or not 1 <= n <= 20 for n in sizes)
                or len(sizes) != len(set(sizes))):
            raise ValueError("N-gram sizes must be distinct integers from 1 to 20.")
    if not set(paired).issubset(openings):
        raise ValueError("Paired n-gram sizes must be a subset of opening n-gram sizes.")
    markers = []
    for value in spec["lexical_markers"]:
        normalized = tokenize(value)
        if len(normalized) != 1 or not re.fullmatch(r"[a-z][a-z0-9_]*", normalized[0]):
            raise ValueError(f"Marker must be one ASCII lexical token: {value!r}")
        markers.append(normalized[0])
    if len(set(markers)) != len(markers):
        raise ValueError("Duplicate lexical markers after normalization.")
    patterns = spec["regex_templates"]
    if not isinstance(patterns, dict) or patterns.get("has_colon") != ":":
        raise ValueError("regex_templates must include has_colon: ':'.")
    compiled = {}
    for name, pattern in patterns.items():
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError(f"Invalid template name: {name!r}")
        if not isinstance(pattern, str) or not pattern:
            raise ValueError(f"Invalid regex for {name}.")
        try:
            compiled[name] = re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            raise ValueError(f"Invalid regex for {name}: {exc}") from exc
    stop = set()
    for word in spec.get("gerund_stopwords", []):
        stop.update(tokenize(word))
    min_length = spec.get("gerund_min_length", 5)
    if type(min_length) is not int or min_length < 3:
        raise ValueError("gerund_min_length must be an integer of at least three.")
    return sorted(openings), sorted(paired), markers, compiled, stop, min_length


def extract_one(title, openings, paired, markers, templates, stopwords, min_length):
    """Extract independent per-title features; no annual/group statistics."""
    colon_count, left, right = split_title(title)
    has_colon = int(colon_count > 0)
    all_tokens = tokenize(title)
    pre_tokens = tokenize(left) if has_colon else []
    post_tokens = tokenize(right) if has_colon else []
    row = {
        "has_colon": has_colon,
        "colon_count": colon_count,
        "pre_colon_text": left,
        "post_colon_text": right,
        "word_count": len(all_tokens),
        "pre_colon_word_count": len(pre_tokens) if has_colon else None,
        "post_colon_word_count": len(post_tokens) if has_colon else None,
        "colon_valid_pair": int(bool(pre_tokens and post_tokens)),
        "starts_with_gerund": gerund_heuristic(all_tokens, stopwords, min_length),
        "pre_starts_with_gerund": gerund_heuristic(pre_tokens, stopwords, min_length),
        "post_starts_with_gerund": gerund_heuristic(post_tokens, stopwords, min_length),
        "surface_pattern": title_shape(title, stopwords, min_length),
        "pre_surface_pattern": segment_shape(pre_tokens, stopwords, min_length),
        "post_surface_pattern": segment_shape(post_tokens, stopwords, min_length),
    }

    # Literal-colon diagnostics for later quality checks/sensitivity analysis.
    # They are not automatic exclusions and do not modify the corpus.
    if has_colon:
        pos = title.index(":")
        prev_char = title[pos - 1] if pos else ""
        next_char = title[pos + 1] if pos + 1 < len(title) else ""
        row["first_colon_between_digits"] = int(prev_char.isdigit() and next_char.isdigit())
        row["first_colon_url_like"] = int(
            title[pos + 1:pos + 3] == "//"
            and bool(re.search(r"\b(?:https?|ftp)$", title[:pos], re.I)))
        row["first_colon_followed_by_space"] = int(bool(next_char and next_char.isspace()))
    else:
        for name in ("first_colon_between_digits", "first_colon_url_like",
                     "first_colon_followed_by_space"):
            row[name] = None

    for n in openings:
        row[f"title_opening_{n}gram"] = opening_ngram(all_tokens, n)
        row[f"pre_opening_{n}gram"] = opening_ngram(pre_tokens, n)
        row[f"post_opening_{n}gram"] = opening_ngram(post_tokens, n)
        row[f"pre_eligible_{n}gram"] = int(len(pre_tokens) >= n)
        row[f"post_eligible_{n}gram"] = int(len(post_tokens) >= n)
        if n in paired:
            row[f"paired_eligible_{n}gram"] = int(len(pre_tokens) >= n and len(post_tokens) >= n)

    # For prefix/suffix lexical rates, count exact normalized tokens, not substrings.
    # Missing means no colon; 0 means a present segment with zero occurrences.
    all_counts, pre_counts, post_counts = map(Counter, (all_tokens, pre_tokens, post_tokens))
    row["marker_any"] = int(any(all_counts[m] for m in markers))
    row["pre_marker_any"] = int(any(pre_counts[m] for m in markers)) if has_colon else None
    row["post_marker_any"] = int(any(post_counts[m] for m in markers)) if has_colon else None
    for marker in markers:
        row[f"marker_count_{marker}"] = all_counts[marker]
        row[f"pre_marker_count_{marker}"] = pre_counts[marker] if has_colon else None
        row[f"post_marker_count_{marker}"] = post_counts[marker] if has_colon else None

    # Match only against the first prefix plus its literal delimiter.
    # This prevents a phrase later in the suffix from becoming a prefix match.
    prefix_with_colon = left + ":" if has_colon else ""
    template_names = []
    for name, pattern in templates.items():
        matched = has_colon if name == "has_colon" else int(
            bool(has_colon and pattern.search(prefix_with_colon)))
        row[FEATURE_PREFIX + name] = matched
        if name != "has_colon" and matched:
            template_names.append(name)
    row["matched_template_count"] = len(template_names)
    row["matched_templates"] = "|".join(template_names)
    row["has_named_template"] = int(bool(template_names))
    return row


def run(df: pd.DataFrame, cfg: dict, logger: logging.Logger = None):
    """Return enriched rows, lexical marker names, and regex template names.

    Original metadata and input order are retained. No row is removed.
    Diversity, rates, concentration and entropy belong in analyze_stats.py.
    """
    logger = logger or logging.getLogger(__name__)
    if "title" not in df.columns or df.empty:
        raise ValueError("A nonempty corpus with a title column is required.")
    if df["title"].isna().any() or not df["title"].map(
            lambda text: isinstance(text, str) and bool(text.strip())).all():
        raise ValueError("Input corpus contains missing or non-string titles.")
    if df.columns.duplicated().any():
        raise ValueError("Input corpus contains duplicate column names.")

    openings, paired, markers, templates, stopwords, min_length = validate_features(cfg)
    # Chunk intermediate Python dictionaries to bound peak memory for 90,000 titles.
    # The final feature table is still returned as one DataFrame for the pipeline.
    chunks = []
    for start in range(0, len(df), 2000):
        titles = df["title"].iloc[start:start + 2000]
        rows = [extract_one(title, openings, paired, markers, templates, stopwords, min_length)
                for title in titles]
        chunk = pd.DataFrame(rows, index=titles.index)
        overlapping = df.columns.intersection(chunk.columns).tolist()
        if overlapping:
            raise ValueError(f"Input already contains extracted feature columns: {overlapping}")
        # Nullable integer storage distinguishes missing observations from zero.
        int_cols = [
            col for col in chunk.columns
            if (col.startswith(("tpl_", "marker_count_", "pre_marker_count_", "post_marker_count_",
                                "pre_eligible_", "post_eligible_", "paired_eligible_", "first_colon_"))
                or col in {"has_colon", "colon_count", "word_count", "pre_colon_word_count",
                           "post_colon_word_count", "colon_valid_pair", "starts_with_gerund",
                           "pre_starts_with_gerund", "post_starts_with_gerund", "marker_any",
                           "pre_marker_any", "post_marker_any", "matched_template_count",
                           "has_named_template"})
        ]
        chunk = chunk.astype({col: "Int32" for col in int_cols})
        chunks.append(chunk)
    features = pd.concat(chunks, axis=0)
    work = pd.concat([df.copy(), features], axis=1)
    n_colon = int(work["has_colon"].sum())
    n_pair = int(work["colon_valid_pair"].sum())
    logger.info("Extracted %d feature columns for %d titles.", len(features.columns), len(work))
    logger.info("Colon titles: %d; colon-free titles: %d; token-bearing pairs: %d.",
                n_colon, len(work) - n_colon, n_pair)
    for n in paired:
        logger.info("Paired opening %d-gram eligible titles: %d.", n,
                    int(work[f"paired_eligible_{n}gram"].sum()))
    return work, markers, list(templates)


def main():
    import yaml
    if __package__:
        from . import fetch_openalex
    else:
        import fetch_openalex

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    logger = logging.getLogger(__name__)
    with open(args.config, encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    try:
        corpus = fetch_openalex.run(cfg, mode="reuse", logger=logger)
        work, _, _ = run(corpus, cfg, logger)
        dest = args.out or str(Path(cfg["study"]["output_dir"]) / "titles_featured.csv.gz")
        fetch_openalex.save_dataset(work, dest, logger)
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
