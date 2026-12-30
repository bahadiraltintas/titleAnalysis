"""Collect an annual seeded random sample of English scholarly article titles.

No title search, AI keyword filter, citation sorting, or colon restriction.
The saved pages and corpus manifest are the reproducible research record.
"""

import argparse
import hashlib
import json
import logging
import math
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

BASE_URL = "https://api.openalex.org/works"
SELECT_FIELDS = ("id,title,display_name,publication_year,publication_date,"
                 "language,type,doi,primary_topic,topics,is_xpac")
CLASSIFICATION_COLUMNS = ("domain_id", "domain_name", "field_id", "field_name",
                          "subfield_id", "subfield_name", "topic_id", "topic_name",
                          "topic_score", "topics_json")
RETRY_CODES = {408, 429, 500, 502, 503, 504}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def normalize_title(raw_title):
    return re.sub(r"\s+", " ", raw_title.strip()) if isinstance(raw_title, str) else ""


def fingerprint(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    os.close(fd)
    try:
        writer(Path(temp))
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def write_json(path, value):
    atomic_write(path, lambda p: p.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_dataset(path, logger):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, keep_default_na=False)
    logger.info("Read %d records from %s", len(df), path)
    return df


def save_dataset(df, path, logger):
    path = Path(path)
    if path.suffix == ".parquet":
        atomic_write(path, lambda p: df.to_parquet(p, index=False))
    elif path.name.endswith(".csv.gz"):
        atomic_write(path, lambda p: df.to_csv(
            p, index=False, compression={"method": "gzip", "mtime": 0}))
    elif path.suffix == ".csv":
        atomic_write(path, lambda p: df.to_csv(p, index=False))
    else:
        raise ValueError("Dataset path must end in .csv, .csv.gz or .parquet")
    logger.info("Saved %d records to %s", len(df), path)


def _classification_pair(value):
    if not isinstance(value, dict):
        return "", ""
    return str(value.get("id") or ""), normalize_title(value.get("display_name"))


def extract_classification(item, field_column="field_name"):
    """Preserve the primary topic hierarchy and additional topic assignments.

    Primary classification is used for mutually exclusive disciplinary groups.
    Additional topics are retained for explicitly defined interdisciplinary analyses.
    Missing metadata stays empty instead of being inferred from title keywords.
    """
    primary = item.get("primary_topic")
    if not isinstance(primary, dict):
        primary = {}
    result = {}
    for level in ("domain", "field", "subfield", "topic"):
        value = primary if level == "topic" else primary.get(level)
        ident, name = _classification_pair(value)
        result[level + "_id"] = ident
        result[field_column if level == "field" else level + "_name"] = name
    score = primary.get("score")
    result["topic_score"] = score if isinstance(score, (int, float)) and not isinstance(score, bool) else None
    topics = item.get("topics")
    if not isinstance(topics, list):
        topics = []
    result["topics_json"] = json.dumps(
        [topic for topic in topics if isinstance(topic, dict)],
        ensure_ascii=False, separators=(",", ":"))
    return result


def classification_columns(field_column="field_name"):
    return [field_column if col == "field_name" else col for col in CLASSIFICATION_COLUMNS]


def extract_field_metadata(item, field_mode="primary"):
    """Compatibility helper for the primary field name and identifier."""
    if field_mode != "primary":
        raise ValueError("This study uses primary OpenAlex field assignment.")
    classification = extract_classification(item)
    return classification["field_name"], classification["field_id"]


def validate_config(cfg):
    study = cfg["study"]
    oa = cfg["openalex"]
    if study["groups"] != ["all_en"]:
        raise ValueError("The study requires exactly one all_en cohort.")
    years = study["years"]
    if not years or any(type(y) is not int for y in years) or len(set(years)) != len(years):
        raise ValueError("study.years must contain distinct integer years.")
    if oa.get("sampling_method") != "seeded_random":
        raise ValueError("sampling_method must be seeded_random.")
    if oa.get("queries") != {"all_en": {"language": "en", "type": "article"}}:
        raise ValueError("Only the language and article-type filters are allowed.")
    if oa.get("field_ids") or study.get("field_filter"):
        raise ValueError("Do not restrict fields when collecting the general corpus.")
    if oa.get("field_mode") != "primary":
        raise ValueError("field_mode must be primary.")
    if oa.get("deduplicate_by") != "id" or oa.get("require_nonempty_title") is not True:
        raise ValueError("Use OpenAlex ID deduplication and require nonempty titles.")
    if oa.get("base_url", BASE_URL).rstrip("/") != BASE_URL:
        raise ValueError("Only the official HTTPS works endpoint is permitted.")
    n = oa["target_per_year"]["all_en"]
    per_page = oa["per_page"]
    seed = oa["sampling_seed"]
    if type(n) is not int or not 1 <= n <= 10000:
        raise ValueError("target_per_year must be an integer in [1, 10000].")
    if type(per_page) is not int or not 1 <= per_page <= 100:
        raise ValueError("per_page must be an integer in [1, 100].")
    if type(seed) is not int or not 0 <= seed <= 2147483647:
        raise ValueError("sampling_seed must be a nonnegative 32-bit integer.")
    if int(oa["max_retries"]) < 1 or float(oa["sleep_sec"]) < 0:
        raise ValueError("Invalid retry or request delay settings.")
    corpus = oa.get("corpus", "all")
    if corpus not in ("all", "core", "expansion"):
        raise ValueError("Unsupported OpenAlex corpus selection.")
    field_col = study.get("field_column", "field_name")
    if not isinstance(field_col, str) or not field_col or field_col in {
        "id", "group", "year", "title", "title_raw", "field_id", "doi",
        "language", "type", "publication_date", "is_xpac",
        *(col for col in CLASSIFICATION_COLUMNS if col != "field_name")
    }:
        raise ValueError("Invalid field_column.")
    return sorted(years), n


def request_spec(cfg, year, target_n):
    oa = cfg["openalex"]
    page_size = min(oa["per_page"], target_n)
    # Prevent a final page from crossing OpenAlex's 10,000-record paging limit.
    while math.ceil(target_n / page_size) * page_size > 10000:
        page_size -= 1
    return {"endpoint": BASE_URL,
            "filter": f"type:article,language:en,publication_year:{year}",
            "corpus": oa.get("corpus", "all"),
            "sample": target_n, "seed": oa["sampling_seed"],
            "per_page": page_size, "select": SELECT_FIELDS}


def retry_delay(exc, attempt, base_delay):
    delay = max(1.0, base_delay) * (2 ** (attempt - 1))
    if isinstance(exc, HTTPError):
        value = exc.headers.get("Retry-After", "") if exc.headers else ""
        if value.isdigit():
            delay = max(delay, int(value))
    return min(delay, 120)


def request_page(spec, page, cfg, logger):
    oa = cfg["openalex"]
    env = oa.get("api_key_env") or "OPENALEX_API_KEY"
    key = os.environ.get(env, "").strip() or str(oa.get("api_key") or "").strip()
    if not key:
        raise RuntimeError(f"Set the {env} environment variable before downloading.")
    params = {k: v for k, v in spec.items() if k != "endpoint"}
    params.update(page=page, api_key=key)
    if oa.get("mailto"):
        params["mailto"] = oa["mailto"]
    req = Request(spec["endpoint"] + "?" + urlencode(params),
                  headers={"User-Agent": "scholarly-title-analysis"})
    for attempt in range(1, int(oa["max_retries"]) + 1):
        try:
            with urlopen(req, timeout=45) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
                raise RuntimeError("Unexpected OpenAlex response: results array missing.")
            if (payload.get("meta") or {}).get("timed_out"):
                raise RuntimeError("OpenAlex reported an incomplete timed-out query.")
            meta = payload.get("meta") or {}
            return {"results": payload["results"],
                    "meta": {key: meta[key] for key in ("count", "page", "per_page", "cost_usd") if key in meta}}
        except (HTTPError, URLError, TimeoutError) as exc:
            code = exc.code if isinstance(exc, HTTPError) else None
            if code == 429 and isinstance(exc, HTTPError):
                # Budget exhaustion should be resumed later, not retried continuously.
                try:
                    body = exc.read(8192).decode("utf-8", errors="replace").lower()
                except Exception:
                    body = ""
                if "daily_budget" in body or "credits exhausted" in body:
                    raise RuntimeError("OpenAlex daily budget exhausted; resume later.") from None
            if code is not None and code not in RETRY_CODES:
                raise RuntimeError(f"OpenAlex HTTP {code}; check credentials and query.") from None
            if attempt == int(oa["max_retries"]):
                raise RuntimeError(f"OpenAlex request failed on page {page}. Resume later.") from None
            delay = retry_delay(exc, attempt, float(oa["sleep_sec"]))
            logger.warning("Request failed (HTTP %s); retrying page %d in %.1f s.",
                           code or "network", page, delay)
            time.sleep(delay)


def checkpoint_dir(cfg, year, spec):
    target = Path(cfg["study"]["data_path"])
    stem = target.name.removesuffix(".gz").removesuffix(".csv").removesuffix(".parquet")
    return target.parent / "checkpoints" / stem / str(year) / fingerprint(spec)[:20]


def load_or_fetch_page(spec, page, path, cfg, logger, force_overwrite=False):
    if path.exists() and not force_overwrite:
        entry = read_json(path)
        if (entry.get("query_fingerprint") != fingerprint(spec)
                or entry.get("page") != page
                or entry.get("payload_sha256") != fingerprint(entry.get("payload"))
                or not isinstance(entry.get("payload", {}).get("results"), list)):
            raise ValueError(f"Checkpoint integrity check failed: {path}")
        return entry
    payload = request_page(spec, page, cfg, logger)
    entry = {"query_fingerprint": fingerprint(spec), "page": page,
             "retrieved_at_utc": utc_now(), "payload_sha256": fingerprint(payload),
             "payload": payload}
    write_json(path, entry)
    time.sleep(float(cfg["openalex"]["sleep_sec"]))
    return entry


def records_from_pages(pages, cfg, year, target_n, logger):
    field_col = cfg["study"].get("field_column", "field_name")
    counts = {"sampled_raw": 0, "missing_id": 0, "empty_title": 0,
              "duplicate_id": 0, "missing_domain": 0, "missing_field": 0,
              "missing_subfield": 0, "missing_topic": 0, "expansion_records": 0}
    seen = set()
    rows = []
    for item in (item for page in pages for item in page["payload"]["results"]):
        if counts["sampled_raw"] >= target_n:
            raise ValueError("API returned more records than requested in the sample.")
        counts["sampled_raw"] += 1
        if not isinstance(item, dict):
            raise ValueError("Unexpected work record in response.")
        if item.get("publication_year") != year or item.get("language") != "en" or item.get("type") != "article":
            raise ValueError(f"OpenAlex returned a work outside the requested {year} article population.")
        work_id = item.get("id")
        if not isinstance(work_id, str) or not re.fullmatch(r"https://openalex\.org/W\d+", work_id):
            counts["missing_id"] += 1
            continue
        if work_id in seen:
            counts["duplicate_id"] += 1
            continue
        seen.add(work_id)
        raw_title = item.get("title") or item.get("display_name")
        title = normalize_title(raw_title)
        if not title:
            counts["empty_title"] += 1
            continue
        classification = extract_classification(item, field_col)
        for level in ("domain", "field", "subfield", "topic"):
            name_col = field_col if level == "field" else level + "_name"
            counts["missing_" + level] += int(not (
                classification[level + "_id"] and classification[name_col]))
        counts["expansion_records"] += int(item.get("is_xpac") is True)
        rows.append({
            "id": work_id, "group": "all_en", "year": year, "title": title,
            "title_raw": raw_title, **classification,
            "doi": item.get("doi") or "", "language": "en", "type": "article",
            "publication_date": item.get("publication_date") or "",
            "is_xpac": item.get("is_xpac") if isinstance(item.get("is_xpac"), bool) else None,
        })
    counts["retained"] = len(rows)
    if not rows:
        raise ValueError(f"No usable articles in year {year}.")
    if counts["duplicate_id"]:
        logger.warning("Year %d: %d repeated work IDs; possible sample drift. No replacement draws.",
                       year, counts["duplicate_id"])
    if len(rows) < target_n:
        logger.warning("Year %d: retained %d of %d requested articles.", year, len(rows), target_n)
    return rows, counts


def collect_year(cfg, year, target_n, logger, force_overwrite=False):
    spec = request_spec(cfg, year, target_n)
    root = checkpoint_dir(cfg, year, spec)
    pages = []
    limit = math.ceil(target_n / spec["per_page"])
    for page in range(1, limit + 1):
        path = root / f"page_{page:03d}.json"
        entry = load_or_fetch_page(spec, page, path, cfg, logger, force_overwrite)
        result = entry["payload"]["results"]
        if len(result) > min(spec["per_page"], target_n - (page-1)*spec["per_page"]):
            raise ValueError("OpenAlex page contains more results than requested.")
        pages.append(entry)
        logger.info("%d: page %d/%d, %d records.", year, page, limit, len(result))
        if len(result) < spec["per_page"]:
            break
    rows, counts = records_from_pages(pages, cfg, year, target_n, logger)
    audit = {"year": year, "target": target_n, "query": spec, **counts,
             "pages": len(pages), "first_retrieved_at_utc": pages[0]["retrieved_at_utc"],
             "last_retrieved_at_utc": pages[-1]["retrieved_at_utc"],
             "checkpoint_directory": str(root)}
    write_json(root / "sample_audit.json", audit)
    return rows, audit


def fetch_openalex_cohort(group, year, target_n, cfg, logger):
    """Compatibility wrapper for the orchestrator's former cohort helper."""
    if group != "all_en":
        raise ValueError("Only the all_en cohort is allowed.")
    return collect_year(cfg, year, target_n, logger)[0]


def validate_dataset(df, cfg, logger):
    years, target = validate_config(cfg)
    field_col = cfg["study"].get("field_column", "field_name")
    required = {"id", "group", "year", "title", "language", "type",
                *classification_columns(field_col)}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing dataset columns: {sorted(required - set(df.columns))}")
    df = df.copy()
    y = pd.to_numeric(df["year"], errors="coerce")
    if not (y.notna() & (y % 1 == 0) & y.isin(years)).all():
        raise ValueError("Dataset contains invalid or out-of-scope years.")
    df["year"] = y.astype(int)
    if df.empty or set(df["year"]) != set(years):
        raise ValueError("One or more configured years contain no articles.")
    if not df["group"].eq("all_en").all() or not df["language"].eq("en").all() or not df["type"].eq("article").all():
        raise ValueError("Dataset is not the specified English article sample.")
    if not df["id"].astype(str).str.fullmatch(r"https://openalex\.org/W\d+").all():
        raise ValueError("Dataset contains invalid OpenAlex IDs.")
    if not df["title"].fillna("").astype(str).str.strip().ne("").all():
        raise ValueError("Dataset contains empty titles.")
    if df["id"].duplicated().any():
        raise ValueError("Repeated work IDs across annual samples; investigate sample drift.")
    if df.groupby("year").size().gt(target).any():
        raise ValueError("One or more annual samples exceed the configured target.")
    return df.sort_values(["year", "id"], kind="stable").reset_index(drop=True)


def manifest_path(path):
    return Path(str(path) + ".manifest.json")


def corpus_spec(cfg):
    years, n = validate_config(cfg)
    return {"queries": [request_spec(cfg, year, n) for year in years],
            "field_column": cfg["study"].get("field_column", "field_name"),
            "classification_columns": classification_columns(cfg["study"].get("field_column", "field_name"))}


def write_field_lookup(df, cfg, logger):
    path = cfg["study"].get("field_lookup_path")
    if path:
        field_col = cfg["study"].get("field_column", "field_name")
        save_dataset(df[["id", *classification_columns(field_col)]], path, logger)


def reuse_corpus(cfg, logger):
    path = Path(cfg["study"]["data_path"])
    meta = manifest_path(path)
    if not path.is_file() or not meta.is_file():
        raise FileNotFoundError("A completed corpus and manifest are required for reuse.")
    m = read_json(meta)
    if m.get("request_fingerprint") != fingerprint(corpus_spec(cfg)):
        raise ValueError("Existing sample does not match the current study configuration.")
    if m.get("dataset_sha256") != file_hash(path):
        raise ValueError("Saved corpus checksum mismatch.")
    df = validate_dataset(read_dataset(path, logger), cfg, logger)
    expected = {str(x["year"]): x["retained"] for x in m["annual_audit"]}
    actual = {str(k): int(v) for k, v in df.groupby("year").size().items()}
    if actual != expected:
        raise ValueError("Saved sample counts do not match the annual audit.")
    write_field_lookup(df, cfg, logger)
    return df


def run(cfg, mode="auto", force_overwrite=False, logger=None):
    """Entry point used by pipeline.py; auto/reuse never silently use an old sample."""
    logger = logger or logging.getLogger(__name__)
    years, n = validate_config(cfg)
    if mode not in {"auto", "reuse", "fetch"}:
        raise ValueError("mode must be auto, reuse or fetch.")
    if mode == "reuse" and force_overwrite:
        raise ValueError("force_overwrite cannot be used in reuse mode.")
    path = Path(cfg["study"]["data_path"])
    if mode == "reuse" or (mode == "auto" and path.exists() and not force_overwrite):
        return reuse_corpus(cfg, logger)
    if force_overwrite:
        # Clear all selected checkpoint pages before fetching; a failed forced
        # run must not resume by combining new pages with old sample pages.
        for year in years:
            root = checkpoint_dir(cfg, year, request_spec(cfg, year, n))
            if root.exists():
                for old in root.glob("page_*.json"):
                    old.unlink()
                (root / "sample_audit.json").unlink(missing_ok=True)
    all_rows, audits = [], []
    for year in years:
        rows, audit = collect_year(cfg, year, n, logger, force_overwrite)
        all_rows.extend(rows)
        audits.append(audit)
    df = validate_dataset(pd.DataFrame(all_rows), cfg, logger)
    save_dataset(df, path, logger)
    write_field_lookup(df, cfg, logger)
    write_json(manifest_path(path), {
        "created_at_utc": utc_now(),
        "request_fingerprint": fingerprint(corpus_spec(cfg)),
        "dataset_sha256": file_hash(path),
        "sampling_method": "seeded_random",
        "target_total": len(years) * n, "retained_total": len(df),
        "annual_audit": audits,
        "note": "Seeded live API sampling is not a frozen snapshot; retain downloaded pages and corpus.",
    })
    logger.info("Corpus complete: %d retained / %d target.", len(df), n * len(years))
    return df


def main():
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=("auto", "reuse", "fetch"), default="auto")
    parser.add_argument("--force-overwrite", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    try:
        run(cfg, args.mode, args.force_overwrite)
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
