"""Create a blinded stratified manual validation sample for title features.

The object of validation is title structure, not whether AI wrote the title.
Sample without replacement within mutually exclusive strata; retain inclusion
probabilities for later weighted assessment. No manual labels are fabricated.
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

MANUAL_COLUMNS = [
    "manual_has_ascii_colon",
    "manual_first_colon_is_subtitle_separator",
    "manual_pre_colon_text",
    "manual_post_colon_text",
    "manual_template_labels",
    "manual_opening_ing_verb",
    "manual_notes",
]
BLIND_COLUMNS = ["validation_id", "title", *MANUAL_COLUMNS]


def _seed(seed, *parts):
    text = "|".join(map(str, (seed, *parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")


def _binary(series, name, nullable=False):
    raw = series.astype("string").fillna("").str.strip()
    values = pd.to_numeric(raw.replace("", np.nan), errors="coerce")
    invalid = (~values.isin([0, 1])) & (~values.isna() if nullable else True)
    # Reject malformed non-empty strings instead of classifying them as missing.
    invalid |= raw.ne("") & values.isna()
    if invalid.any():
        raise ValueError(f"Invalid binary indicator: {name}")
    return values.astype("Int64")


def validate_input(work, cfg, per_stratum=None, seed=None):
    settings = cfg["validation"]
    if settings.get("blind") is not True:
        raise ValueError("Validation exports must remain blind.")
    size = settings["per_stratum"] if per_stratum is None else per_stratum
    seed = settings["seed"] if seed is None else seed
    if type(size) is not int or size < 1:
        raise ValueError("per_stratum must be a positive integer.")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    cut = cfg["study"]["intervention_year"]
    names = [n for n in cfg["features"]["regex_templates"] if n != "has_colon"]
    required = {"id", "group", "year", "title", "has_colon", "tpl_has_colon",
                "starts_with_gerund", "colon_valid_pair", "first_colon_between_digits",
                "first_colon_url_like", *["tpl_"+n for n in names]}
    missing = required-set(work.columns)
    if missing:
        raise ValueError(f"Missing extracted features: {sorted(missing)}")
    if work.empty or work.columns.duplicated().any():
        raise ValueError("A nonempty feature table with unique columns is required.")
    if set(work["group"])!={"all_en"}:
        raise ValueError("Unexpected study cohort.")
    ids = work["id"].fillna("").astype(str).str.strip()
    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Nonempty unique work IDs are required.")
    if not work["title"].map(lambda t:isinstance(t,str) and bool(t.strip())).all():
        raise ValueError("Nonempty titles are required.")
    years = pd.to_numeric(work["year"],errors="coerce")
    if not years.isin(cfg["study"]["years"]).all():
        raise ValueError("Invalid publication year.")
    if not names:
        raise ValueError("Named template definitions are required.")
    return size,seed,int(cut),sorted(names)


def prepare_strata(work,cfg,per_stratum=None,seed=None):
    size,seed,cut,names=validate_input(work,cfg,per_stratum,seed)
    # Sorting by work identity makes the sampled IDs independent of input row order.
    data=work.copy()
    data["id"]=data["id"].astype(str).str.strip()
    data=data.sort_values("id",kind="stable").reset_index(drop=True)
    data["year"]=pd.to_numeric(data["year"]).astype(int)
    data["period"]=np.where(data["year"]>=cut,"post","pre")
    colon=_binary(data["has_colon"],"has_colon")
    if not _binary(data["tpl_has_colon"],"tpl_has_colon").eq(colon).all():
        raise ValueError("Inconsistent automatic colon indicators.")
    template_cols=["tpl_"+n for n in names]
    for col in template_cols:
        data[col]=_binary(data[col],col)
        if (data[col]>colon).any():
            raise ValueError("A named template cannot occur without a colon.")
    template_hits=data[template_cols].to_numpy(dtype=np.int64)
    classifications=[]
    for has_colon,hits in zip(colon,template_hits):
        matching=[name for name,h in zip(names,hits) if h]
        if matching:
            value="named:"+"+".join(matching)
        else:
            value="colon_only" if has_colon else "no_colon"
        classifications.append(value)
    data["template_stratum"]=classifications
    gerund=_binary(data["starts_with_gerund"],"starts_with_gerund",nullable=True)
    data["gerund_stratum"]=gerund.map({0:"non_ing_heuristic",1:"ing_heuristic"}).fillna("unclassified")
    pair=_binary(data["colon_valid_pair"],"colon_valid_pair")
    numeric=_binary(data["first_colon_between_digits"],"first_colon_between_digits",nullable=True)
    url=_binary(data["first_colon_url_like"],"first_colon_url_like",nullable=True)
    if (colon.eq(1)&(numeric.isna()|url.isna())).any():
        raise ValueError("Colon-bearing titles must have diagnostic indicators.")
    data["colon_diagnostic_stratum"]=np.where(
        colon.eq(0),"no_colon",
        np.where(pair.eq(0)|numeric.fillna(0).eq(1)|url.fillna(0).eq(1),
                 "edge_case","ordinary"))
    # Exclusive strata even for overlapping regexes. Fields are retained for audit
    # rather than forcing field quotas that would greatly enlarge this sample.
    data["stratum"]=(data["group"].astype(str)+"|"+data["period"]+"|"+
                     data["template_stratum"]+"|"+data["gerund_stratum"]+
                     "|"+data["colon_diagnostic_stratum"])
    return data,size,seed,cut,names


def build_stratified_sample(work,cfg,per_stratum=None,seed=None):
    """Return blinded sample, confidential audit key, and strata allocation table."""
    data,size,seed,cut,names=prepare_strata(work,cfg,per_stratum,seed)
    parts,summaries=[],[]
    for stratum,group in data.groupby("stratum",sort=True):
        population_n=len(group)
        sample_n=min(size,population_n)
        rng=np.random.default_rng(_seed(seed,"stratum",stratum))
        positions=np.sort(rng.choice(population_n,size=sample_n,replace=False))
        chosen=group.iloc[positions].copy()
        chosen["stratum_population_n"]=population_n
        chosen["stratum_sample_n"]=sample_n
        chosen["inclusion_probability"]=sample_n/population_n
        chosen["sampling_weight"]=population_n/sample_n
        parts.append(chosen)
        first=group.iloc[0]
        summaries.append({"stratum":stratum,"group":first["group"],"period":first["period"],
                          "template_stratum":first["template_stratum"],
                          "gerund_stratum":first["gerund_stratum"],
                          "colon_diagnostic_stratum":first["colon_diagnostic_stratum"],
                          "population_n":population_n,"sample_n":sample_n,
                          "inclusion_probability":sample_n/population_n,
                          "sampling_weight":population_n/sample_n})
    selected=pd.concat(parts,ignore_index=True)
    rng=np.random.default_rng(_seed(seed,"blind_order"))
    selected=selected.iloc[rng.permutation(len(selected))].reset_index(drop=True)
    selected.insert(0,"validation_id",[f"V{i+1:06d}" for i in range(len(selected))])
    # Public/blind file intentionally excludes source ID, year, field and prediction.
    blind=selected[["validation_id","title"]].copy()
    for column in MANUAL_COLUMNS:
        blind[column]=""
    # The key is confidential to the research team, not provided to annotators.
    audit_columns=["validation_id","id","group","year","period","stratum",
                   "template_stratum","gerund_stratum","colon_diagnostic_stratum",
                   "stratum_population_n","stratum_sample_n","inclusion_probability","sampling_weight",
                   "has_colon","tpl_has_colon","colon_count","pre_colon_text","post_colon_text",
                   "colon_valid_pair","first_colon_between_digits","first_colon_url_like",
                   "first_colon_followed_by_space","starts_with_gerund","matched_templates",
                   "has_named_template"]
    field_col=cfg["study"].get("field_column","field_name")
    audit_columns += ["domain_id","domain_name","field_id",field_col,"subfield_id",
                      "subfield_name","topic_id","topic_name",*["tpl_"+name for name in names]]
    # Preserve order and avoid duplicate selection if a configured field name repeats.
    audit_columns=list(dict.fromkeys(c for c in audit_columns if c in selected.columns))
    audit=selected[audit_columns].copy()
    audit.insert(2,"title_sha256",selected["title"].map(
        lambda t:hashlib.sha256(t.encode("utf-8")).hexdigest()))
    summary=pd.DataFrame(summaries)
    if len(blind)!=len(audit) or audit["id"].duplicated().any():
        raise RuntimeError("Sample integrity failure.")
    if summary["population_n"].sum()!=len(data) or summary["sample_n"].sum()!=len(blind):
        raise RuntimeError("Stratum counts do not partition the corpus.")
    if not np.isclose(audit["sampling_weight"].sum(),len(data)):
        raise RuntimeError("Sampling weights do not recover population size.")
    return blind,audit,summary


def annotation_codebook(cfg):
    names=[name for name in cfg["features"]["regex_templates"] if name!="has_colon"]
    instructions=[
        "# Manual validation codebook",
        "",
        "## Purpose",
        "Validate literal colon segmentation, rhetorical opening-template coding and an opening -ing verb heuristic. "
        "Do not infer whether AI was used or attempt to identify authors or articles.",
        "",
        "## Blinding and workflow",
        "Annotators receive only the blinded CSV and this codebook. Do not receive the audit key, "
        "sampling summary, automated results, dates, fields or work IDs. Do not search for titles online. "
        "A title can itself mention a year or discipline; perfect blinding is therefore impossible. "
        "If two raters are available, they independently complete copies of the same CSV before reconciliation. "
        "Do not change validation_id or title. Import title and manual text columns as text, with formula interpretation disabled. "
        "Blank means not yet annotated; U means uncertain and NA means not applicable. If a literal segment equals U or NA, explain in manual_notes.",
        "",
        "## Column definitions",
        "",
        "| Column | Allowed entries | Coding rule |",
        "|---|---|---|",
        "| manual_has_ascii_colon | 1 / 0 / U | 1 if the literal ASCII colon (:) occurs anywhere; fullwidth punctuation is not ASCII. |",
        "| manual_first_colon_is_subtitle_separator | 1 / 0 / U / NA | 1 if the first literal colon separates a rhetorical title opening from a subtitle; 0 for ratios, URLs, chemical or other non-subtitle notation; NA if no ASCII colon. |",
        "| manual_pre_colon_text | text / NA / U | Copy the text before the first ASCII colon, trimming surrounding whitespace. Use NA if no colon or if the segment is empty; use U only when uncertain. |",
        "| manual_post_colon_text | text / NA / U | Copy everything after the first ASCII colon, including any later colons, trimming surrounding whitespace. NA if no colon or empty segment. |",
        "| manual_template_labels | one or more codes separated by a pipe (\\|), NONE, or U | Match the opening of the text before the first literal colon against the definitions below. NONE if no named template matches or no literal colon is present; label all matches, not only one. |",
        "| manual_opening_ing_verb | 1 / 0 / U | 1 if the title opens with an English -ing verb form used verbally or as a participial/gerund expression (including Using); 0 for other openings, including nonverbal nouns ending in -ing. |",
        "| manual_notes | free text | Explain ambiguous coding, unusual punctuation, and relevant disagreements. |",
        "",
        "## Named template definitions",
        "Match words case-insensitively at the beginning of the pre-colon text. A word must be complete, not part of a longer word. "
        "For this structural coding the literal colon must exist, independently of whether it is a genuine subtitle separator. "
        "If multiple named templates apply, record their codes separated by a literal pipe.",
        "",
        "| Code | Opening rule |",
        "|---|---|",
    ]
    for n in names:
        if n=="from_to_colon":
            label="Starts with From and contains the standalone word to before the first colon."
        elif n=="towards_colon":
            label="Starts with Toward or Towards."
        else:
            label="Starts with "+n.removesuffix("_colon").replace("_"," ")+"."
        instructions.append(f"| `{n}` | {label} |")
    instructions.extend(["","## Evaluation after annotation",
        "Decode only after independent annotation is complete. Compare the literal colon and named template labels "
        "against automatic flags. The subtitle-separator judgment is a separate construct and can support sensitivity analysis. "
        "The opening -ing verb judgment validates only a suffix-based heuristic; it is not AI detection. "
        "Report agreement and uncertainty. For corpus-representative performance estimates, use the audit key's "
        "sampling_weight and account for stratification; raw accuracy in this deliberately enriched sample is not a prevalence estimate. "
        "Do not silently treat unannotated, U or NA values as negative labels.",""])
    return "\n".join(instructions)


def run(work,cfg,out_csv=None,logger=None,per_stratum=None,seed=None):
    logger=logger or logging.getLogger(__name__)
    if __package__:
        from . import fetch_openalex
    else:
        import fetch_openalex
    size,actual_seed,cut,names=validate_input(work,cfg,per_stratum,seed)
    blind,audit,summary=build_stratified_sample(work,cfg,size,actual_seed)
    out=Path(out_csv or Path(cfg["study"]["output_dir"])/"validation_sample.csv")
    if out.suffix.lower()!=".csv":
        raise ValueError("The blinded annotation sample must be an ordinary CSV file.")
    audit_path=out.with_name(out.stem+"_audit_key.csv.gz")
    summary_path=out.with_name("validation_sampling_summary.csv")
    codebook=out.with_name("validation_codebook.md")
    manifest=out.with_name("validation_sampling_manifest.json")
    fetch_openalex.save_dataset(blind,out,logger)
    fetch_openalex.save_dataset(audit,audit_path,logger)
    fetch_openalex.save_dataset(summary,summary_path,logger)
    fetch_openalex.atomic_write(codebook,lambda p:p.write_text(annotation_codebook(cfg),encoding="utf-8"))
    fetch_openalex.write_json(manifest,{
        "created_at_utc":fetch_openalex.utc_now(),"seed":actual_seed,"per_stratum":size,
        "reference_cutoff":cut,"population_n":len(work),"sample_n":len(blind),
        "strata_n":len(summary),"named_templates":names,
        "sampling_design":"Simple random sample without replacement within mutually exclusive cohort/period/template/ing/colon-diagnostic strata.",
        "blinding":"Share only the blind CSV and annotation codebook with annotators. Titles may themselves disclose time or subject.",
        "blind_file":out.name,"blind_sha256":fetch_openalex.file_hash(out),
        "confidential_key":audit_path.name,"key_sha256":fetch_openalex.file_hash(audit_path),
        "sampling_summary":summary_path.name,"codebook":codebook.name,
    })
    logger.info("Blind validation sample: %d/%d titles across %d strata.",len(blind),len(work),len(summary))
    logger.info("Keep the audit key and allocation table separate from the annotators.")
    return blind,audit,summary


def main():
    import yaml
    if __package__:
        from . import fetch_openalex,extract_features
    else:
        import fetch_openalex
        import extract_features
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="config.yaml")
    parser.add_argument("--features-path",default=None,help="Optional explicitly provided extracted feature table.")
    parser.add_argument("--out-csv",default=None)
    parser.add_argument("--per-stratum",type=int,default=None)
    parser.add_argument("--seed",type=int,default=None)
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(levelname)s | %(message)s")
    logger=logging.getLogger(__name__)
    with open(args.config,encoding="utf-8") as stream:cfg=yaml.safe_load(stream)
    try:
        if args.features_path:
            work=fetch_openalex.read_dataset(args.features_path,logger)
        else:
            corpus=fetch_openalex.run(cfg,mode="reuse",logger=logger)
            work,_,_=extract_features.run(corpus,cfg,logger)
        run(work,cfg,args.out_csv,logger,args.per_stratum,args.seed)
    except (ValueError,OSError,RuntimeError) as exc:
        raise SystemExit(str(exc)) from None


if __name__=="__main__":
    main()
