"""Title-level uncertainty and composition sensitivity; no causal/time-series tests.

Run from project root: python -m tools.analyze_inference
Reuses the original verified corpus, writes separate outputs/inference.
"""
import argparse
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import analyze_stats, extract_features, fetch_openalex


def collision(counts):
    """Unbiased under iid sampling: probability two independent openings agree."""
    c = np.asarray(counts, dtype=float)
    n = c.sum(axis=-1)
    return np.divide((c * (c - 1)).sum(axis=-1), n * (n - 1),
                     out=np.full_like(n, np.nan, dtype=float), where=n >= 2)


def collision_draws(values, B, rng):
    _, c = np.unique(np.asarray(values, dtype=str), return_counts=True)
    n = int(c.sum())
    if n < 2:
        return np.nan, np.full(B, np.nan), 0
    point = float(collision(c))
    # Count bootstrap, batched to avoid a B x vocabulary memory spike.
    draws = np.concatenate([collision(rng.multinomial(n, c / n, size=min(128, B-i)))
                            for i in range(0, B, 128)])
    return point, draws, int((c * (c-1)).sum() // 2)


def pair_draws(left, right, B, rng):
    n = len(left)
    if n < 2:
        return np.nan, np.nan, np.full(B, np.nan), np.full(B, np.nan)
    l, _ = pd.factorize(np.asarray(left))
    r, _ = pd.factorize(np.asarray(right))
    counts_l = np.bincount(l)
    counts_r = np.bincount(r)
    # Resample the same title indices for both sides of the colon.
    ldraw = np.empty(B); rdraw = np.empty(B)
    for i in range(B):
        ix = rng.integers(0, n, size=n)
        ldraw[i] = collision(np.bincount(l[ix]))
        rdraw[i] = collision(np.bincount(r[ix]))
    return float(collision(counts_l)), float(collision(counts_r)), ldraw, rdraw


def rate_draws(values, B, rng):
    v = np.asarray(values, dtype=int)
    n = len(v)
    if not n:
        return np.nan, np.full(B, np.nan), 0
    successes = int(v.sum())
    return successes / n, rng.binomial(n, successes/n, size=B) / n, successes


def interval(point, draws, sparse=False):
    # Centering removes the bootstrap's first-order offset (not a guarantee of coverage).
    # Nonparametric bootstrap of sparse observed support can be unreliable.
    if sparse or not np.isfinite(draws).all() or np.ptp(draws) < 1e-15:
        return np.nan, np.nan
    delta = draws - draws.mean()
    lo, hi = np.quantile(delta, [.025, .975])
    return float(point-hi), float(point-lo)


def annual_series(work, cfg, B, seed, label):
    """Output annual points and aligned bootstrap arrays for each endpoint."""
    series = {}
    audit = []
    years = sorted(work.year.unique())
    names = [n for n in cfg["features"]["regex_templates"] if n != "has_colon"]
    # Treat missing domain as a category, not as an exclusion.
    dom = work.domain_id.fillna("").astype(str).str.strip().replace("", "unknown")
    work = work.assign(_domain=dom)
    # Field standardization: merge sparse fields by sample counts (not outcomes).
    # Unknown remains explicit when present; other sparse fields form one category.
    if "field_id" in work:
        field = work.field_id.fillna("").astype(str).str.strip().replace("", "unknown")
        counts = pd.crosstab(field,work.year).reindex(columns=years,fill_value=0)
        stable = set(counts.index[counts.min(axis=1)>=int(cfg["analysis"]["min_field_year_n"])])
        field = field.where(field.isin(stable | {"unknown"}),"other_sparse_fields")
        work = work.assign(_field=field)
    else:
        work = work.assign(_field="unknown")
    baseline = work[work.year < cfg["study"]["intervention_year"]]
    weights = baseline._domain.value_counts(normalize=True).to_dict()
    field_weights = baseline._field.value_counts(normalize=True).to_dict()
    eligible_weights = {}
    for k in [1,2]:
        eligible = baseline[baseline[f"pre_eligible_{k}gram"].eq(1)]
        eligible_weights[k] = eligible._domain.value_counts(normalize=True).to_dict()

    def RNG(*parts):
        return np.random.default_rng(analyze_stats._seed(seed,label,*parts))

    def add(endpoint, year, point, draws, n, count, sparse, scale="probability"):
        series.setdefault(endpoint, {})[int(year)] = (point, draws, sparse)
        lo, hi = interval(point,draws,sparse)
        audit.append(dict(corpus=label,endpoint=endpoint,year=int(year),n=int(n),
                          events_or_equal_pairs=count,point=point,ci_low=lo,ci_high=hi,
                          sparse=bool(sparse),scale=scale))

    for year in years:
        part = work[work.year==year]
        colon = part[part.has_colon.eq(1)]
        # This diagnostic screen is narrower than semantic subtitle classification.
        good = (part.colon_valid_pair.eq(1) & part.first_colon_between_digits.fillna(0).eq(0)
                & part.first_colon_url_like.fillna(0).eq(0))
        for name, v in [("colon_rate",part.has_colon),
                        ("diagnostic_screened_colon_rate",good.astype(int)),
                        ("named_template_rate_all",part.has_named_template)]:
            p,b,c=rate_draws(v,B,RNG(year,name))
            add(name,year,p,b,len(v),c,min(c,len(v)-c)<5)
        for name in names:
            for denominator, cells in [("all",part),("colon",colon)]:
                endpoint=f"{name}_rate_{denominator}"
                p,b,c=rate_draws(cells["tpl_"+name],B,RNG(year,endpoint))
                add(endpoint,year,p,b,len(cells),c,min(c,len(cells)-c)<5)
        # Baseline domain mix for rates, including the unknown domain.
        p=0.; b=np.zeros(B); sparse=False
        for domain,w in weights.items():
            v=part.loc[part._domain.eq(domain),"has_colon"]
            q,d,c=rate_draws(v,B,RNG(year,"domain_rate",domain))
            p+=w*q; b+=w*d; sparse |= len(v)==0
            # Conditional domain sample sizes are held fixed. Small/zero event
            # cells may weaken precision; mark truly degenerate weighted results.
        add("colon_rate_domain_standardized",year,p,b,len(part),np.nan,sparse)

        p=0.; b=np.zeros(B); sparse=False
        for field,w in field_weights.items():
            v=part.loc[part._field.eq(field),"has_colon"]
            q,d,c=rate_draws(v,B,RNG(year,"field_rate",field))
            p+=w*q; b+=w*d; sparse |= len(v)==0
        add("colon_rate_field_standardized",year,p,b,len(part),np.nan,sparse)

        for k in [1,2,3,4]:
            col=f"pre_opening_{k}gram"
            for name, mask in [(f"pre_{k}gram_collision",part[f"pre_eligible_{k}gram"].eq(1)),
                               (f"screened_pre_{k}gram_collision",good & part[f"pre_eligible_{k}gram"].eq(1))]:
                v=part.loc[mask,col].astype(str)
                p,b,c=collision_draws(v,B,RNG(year,name))
                add(name,year,p,b,len(v),c,c<5)
            if k in [1,2,3]:
                paired=part[part[f"paired_eligible_{k}gram"].eq(1)]
                p,q,b,d=pair_draws(paired[col].astype(str),paired[f"post_opening_{k}gram"].astype(str),
                                   B,RNG(year,"paired",k))
                add(f"paired_pre_{k}gram_collision",year,p,b,len(paired),np.nan,not np.isfinite(p) or p==0)
                add(f"paired_post_{k}gram_collision",year,q,d,len(paired),np.nan,not np.isfinite(q) or q==0)
                add(f"paired_pre_minus_post_{k}gram_collision",year,p-q,b-d,len(paired),np.nan,
                    not np.isfinite(p+q) or min(p,q)==0)
            if k in [1,2]:
                # Weighted mean within-domain collision, not pooled/marginal collision.
                p=0.; b=np.zeros(B); sparse=False
                for domain,w in eligible_weights[k].items():
                    v=part.loc[part._domain.eq(domain)&part[f"pre_eligible_{k}gram"].eq(1),col].astype(str)
                    q,d,c=collision_draws(v,B,RNG(year,"within_domain",k,domain))
                    p+=w*q; b+=w*d; sparse |= len(v)<2
                add(f"pre_{k}gram_within_domain_collision_standardized",year,p,b,
                    int(part[f"pre_eligible_{k}gram"].sum()),np.nan,sparse)
    weight_rows=[dict(corpus=label,endpoint="colon_rate",domain=k,weight=v) for k,v in weights.items()]
    weight_rows += [dict(corpus=label,endpoint="colon_rate_field_standardized",domain=k,weight=v) for k,v in field_weights.items()]
    weight_rows += [dict(corpus=label,endpoint=f"pre_{k}gram_collision",domain=d,weight=w)
                    for k,dct in eligible_weights.items() for d,w in dct.items()]
    return series,audit,weight_rows


def period_results(series, cut, corpus, exclude):
    rows=[]
    for name, values in series.items():
        pre=[v for y,v in sorted(values.items()) if y<cut and y not in exclude]
        post=[v for y,v in sorted(values.items()) if y>=cut and y not in exclude]
        if not pre or not post:
            continue
        a=float(np.mean([r[0] for r in pre])); b=float(np.mean([r[0] for r in post]))
        draws=np.mean([r[1] for r in post],axis=0)-np.mean([r[1] for r in pre],axis=0)
        sparse=any(r[2] for r in pre+post)
        lo,hi=interval(b-a,draws,sparse)
        rows.append(dict(corpus=corpus,sensitivity_excluded=bool(exclude), excluded_years=";".join(map(str,exclude)),endpoint=name,
                         pre_years=len(pre),post_years=len(post),pre_mean=a,post_mean=b,
                         change=b-a,ci_low=lo,ci_high=hi,sparse_or_unavailable=sparse,
                         interval_excludes_zero=(bool(lo>0 or hi<0) if np.isfinite(lo+hi) else None)))
    return rows


def known_domain_sensitivity(work,cfg):
    """Descriptive baseline-weighted collision across known, estimable core domains."""
    years=sorted(work.year.unique())
    cut=cfg["study"]["intervention_year"]
    domain=work.domain_id.fillna("").astype(str).str.strip()
    work=work.assign(_known_domain=domain)
    output=[]
    for k in (1,2):
        selected=work[work[f"pre_eligible_{k}gram"].eq(1)&work._known_domain.ne("")]
        counts=pd.crosstab(selected._known_domain,selected.year).reindex(columns=years,fill_value=0)
        stable=set(counts.index[counts.min(axis=1)>=2])
        selected=selected[selected._known_domain.isin(stable)]
        baseline=selected[selected.year<cut]._known_domain.value_counts(normalize=True)
        if baseline.empty: continue
        annual={}
        for year in years:
            part=selected[selected.year.eq(year)]
            annual[year]=sum(float(w)*float(collision(part.loc[part._known_domain.eq(d),f"pre_opening_{k}gram"].value_counts().to_numpy())) for d,w in baseline.items())
        pre=[v for y,v in annual.items() if y<cut];post=[v for y,v in annual.items() if y>=cut]
        if not pre or not post:continue
        a,b=float(np.mean(pre)),float(np.mean(post))
        output.append(dict(ngram_size=k,pre_mean=a,post_mean=b,change=b-a,relative_change=(b/a-1 if a else np.nan),
                           included_domains=len(baseline),excluded_years=";".join(map(str,cfg["study"].get("sensitivity_exclude_years",[])))))
    return pd.DataFrame(output,columns=["ngram_size","pre_mean","post_mean","change","relative_change","included_domains","excluded_years"])


def run(corpus, work, markers, names, cfg, logger=None):
    """Run the original bootstrap/standardization on the in-memory verified sample."""
    from .output_utils import publish
    logger = logger or logging.getLogger(__name__)
    root=Path(cfg["study"]["output_dir"])
    out=root/"inference"
    B=cfg.get("inference",{}).get("replicates",2000)
    seed=cfg.get("inference",{}).get("seed",42)
    exclude=cfg["study"].get("sensitivity_exclude_years",[])
    if B<200: raise ValueError("Use at least 200 bootstrap replicates.")
    if not corpus["id"].equals(work["id"]): raise ValueError("Feature/corpus identity mismatch.")
    flag=corpus.is_xpac.astype("string").str.strip().str.lower()
    if not (flag.isin(["true","false",""]) | flag.isna()).all():
        raise ValueError("Unexpected is_xpac flag.")
    work=analyze_stats.validate_inputs(work,markers,names,cfg)
    annual=[]; contrasts=[]; weights=[]
    for label, subset in [("all_records",work),("core_only",work.loc[flag.eq("false").fillna(False)])]:
        if set(subset.year)!=set(work.year):raise ValueError("Missing core year.")
        logger.info("Inference for %s: %d titles",label,len(subset))
        s,a,w=annual_series(subset,cfg,B,seed,label)
        annual.extend(a); weights.extend(w)
        contrasts.extend(period_results(s,cfg["study"]["intervention_year"],label,[]))
        if exclude: contrasts.extend(period_results(s,cfg["study"]["intervention_year"],label,exclude))
    with tempfile.TemporaryDirectory(prefix=".inference_",dir=root) as tmp:
        dest=Path(tmp)/"result";dest.mkdir()
        pd.DataFrame(annual).to_csv(dest/"annual_inference.csv",index=False)
        pd.DataFrame(contrasts).to_csv(dest/"period_contrasts.csv",index=False)
        pd.DataFrame(weights).to_csv(dest/"standardization_weights.csv",index=False)
        core_known=work.loc[flag.eq("false").fillna(False)&~work.year.isin(exclude)]
        known_domain_sensitivity(core_known,cfg).to_csv(dest/"known_domain_collision.csv",index=False)
        meta=dict(source_dataset_sha256=fetch_openalex.file_hash(cfg["study"]["data_path"]),
                  sample_n=len(work),core_n=int(flag.eq("false").sum()),replicates=B,seed=seed,
                  cutoff=cfg["study"]["intervention_year"],years=sorted(map(int,work.year.unique())),
                  methods={
                      "collision":"Sum c(c-1)/[n(n-1)]; probability two independent eligible titles share the first k words; positive change means greater concentration.",
                      "period":"Equal weight per year in each period, not pooled titles. Fixed observed years; not a time-series or causality test.",
                      "interval":"Centered basic resampling intervals, 95% nominal, conditional on observed annual sample sizes and empirical support. Binomial/multinomial bootstrap; paired title resampling. No intervals for sparse/degenerate endpoints. Does not include database coverage, cross-title clustering, unseen vocabulary, year-to-year process variation or multiple-testing correction.",
                      "standardization":"Fixed pre-cutoff primary-domain and field weights including unknown classifications. Fields with fewer than the configured minimum yearly titles in any year are pooled into other_sparse_fields (unknown stays separate); within-domain collision is a weighted mean within domains, not marginal collision. Weights held fixed.",
                      "screen":"Exclude colon with empty token side, digit:digit or URL-like first colon from eligible openings; keep all articles in rate denominator. Not a semantic subtitle classifier.",
                      "shannon":"Original rarefied Shannon remains descriptive; no naive bootstrap CI for high-cardinality Shannon. Collision is a complementary inferential endpoint.",
                      "interpretation":"Exploratory post-analysis sensitivity; report effect estimates and conditional intervals, do not interpret as independent hypothesis confirmations or AI authorship."})
        meta["artifacts_sha256"]={f.name:fetch_openalex.file_hash(f) for f in sorted(dest.glob("*.csv"))}
        (dest/"inference_manifest.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
        publish(dest,out,"inference_manifest.json")
    logger.info("Inference completed: %s",out)
    return meta


if __name__=="__main__":
    raise SystemExit("Run python pipeline.py instead.")
