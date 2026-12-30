"""Annual scholarly-title homogenization statistics and exploratory ITS.

Primary unit: eligible opening n-grams before the first literal colon.
All-title rates and conditional colon-title rates have separate denominators.
No statistical output is interpreted as evidence of AI authorship or causation.
"""

import argparse
import hashlib
import json
import logging
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ("shannon_entropy_bits", "hhi", "unique_ngram_share", "top_10_share")
SCOPE = ["group", "level", "category_id", "category_name"]


def shannon_entropy(counts):
    return diversity_metrics(list(counts.values()))["shannon_entropy_bits"]


def diversity_metrics(counts):
    """Plug-in diversity/concentration estimates over all positive counts."""
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 1 or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Counts must be finite, nonnegative and one-dimensional.")
    counts = counts[counts > 0]
    total = counts.sum()
    if total == 0:
        return dict.fromkeys(METRICS, np.nan)
    p = counts / total
    return dict(zip(METRICS, (
        float(-np.sum(p * np.log2(p))), float(np.dot(p, p)),
        float(len(counts) / total), float(np.sort(p)[-10:].sum())
    )))


def _seed(base, *parts):
    data = "|".join(map(str, (base, *parts))).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little")


def _texts(series):
    return series.fillna("").astype(str).str.strip()


def _counts(series):
    return pd.to_numeric(series, errors="coerce")


def _valid_strings(series):
    s = _texts(series)
    return s[s.ne("")].tolist()


def _encoded(values):
    if not values:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    codes, categories = pd.factorize(np.asarray(values, dtype=object), sort=True)
    return codes, np.bincount(codes, minlength=len(categories))


def _mean_sd(samples):
    arr = np.array(samples, dtype=float)
    return arr.mean(axis=0), arr.std(axis=0, ddof=0)


def rarefy(values, n, repeats, rng):
    """Equal-size random subsampling without replacement; SD is resampling spread."""
    _, counts = _encoded(values)
    if n < 1 or n > int(counts.sum()) or repeats < 1:
        raise ValueError("Invalid rarefaction size or repetitions.")
    if n == counts.sum():
        raw = np.array(list(diversity_metrics(counts).values()))
        return raw, np.zeros(len(METRICS))
    samples = []
    for _ in range(repeats):
        subcounts = rng.multivariate_hypergeometric(counts, n)
        samples.append(list(diversity_metrics(subcounts).values()))
    return _mean_sd(samples)


def paired_rarefy(left, right, n, repeats, rng):
    """Use identical sampled title indices on both sides of the colon."""
    if len(left) != len(right) or not 1 <= n <= len(left) or repeats < 1:
        raise ValueError("Invalid paired rarefaction input.")
    lc, lcounts = _encoded(left)
    rc, rcounts = _encoded(right)
    if n == len(left):
        l = np.array(list(diversity_metrics(lcounts).values()))
        r = np.array(list(diversity_metrics(rcounts).values()))
        return np.stack([l, r, l-r]), np.zeros((3, len(METRICS)))
    samples = []
    for _ in range(repeats):
        indices = rng.choice(len(left), n, replace=False)
        l = np.array(list(diversity_metrics(np.bincount(lc[indices])).values()))
        r = np.array(list(diversity_metrics(np.bincount(rc[indices])).values()))
        samples.append([l, r, l-r])
    return _mean_sd(samples)


def _scope(group, level, ident, name):
    return dict(zip(SCOPE, [group, level, ident, name]))


def scopes(work, cfg):
    """Yield overall and mutually exclusive primary domain/field/subfield scopes."""
    for group, data in work.groupby("group", sort=True):
        yield _scope(group, "overall", "all", "All articles"), data
        if not cfg["study"].get("enable_field_breakdown", False):
            continue
        for level in ("domain", "field", "subfield"):
            ident_col = level + "_id"
            name_col = cfg["study"].get("field_column", "field_name") if level == "field" else level + "_name"
            if ident_col not in data or name_col not in data:
                continue
            ids, names = _texts(data[ident_col]), _texts(data[name_col])
            mask = ids.ne("") & names.ne("")
            for ident, part in data.loc[mask].groupby(ids[mask], sort=True):
                name = _texts(part[name_col]).mode().iloc[0]
                yield _scope(group, level, ident, name), part


def _eligible(scope, data, eligible_n, cfg):
    if scope["level"] == "overall":
        return eligible_n >= 2
    return (len(data) >= int(cfg["breakpoints"]["min_field_total_n"])
            and eligible_n >= int(cfg["analysis"]["min_field_year_n"]))


def _write(rows, path, columns=None):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows, columns=columns)
    if df.empty and columns is not None:
        df = pd.DataFrame(columns=columns)
    df.to_csv(path, index=False)
    return df


def _fraction(a, b):
    return a / b if b else np.nan


def _rate_count(data, column):
    return int(_counts(data[column]).fillna(0).sum())


def annual_metrics(scope, data, names, cfg):
    """Annual colon use, conditional template use, counts and secondary features."""
    yearly, rates = [], []
    for year, part in data.groupby("year", sort=True):
        n = len(part)
        colon = part[_counts(part["has_colon"]).eq(1)]
        nc = len(colon)
        shapes = Counter(_valid_strings(part["surface_pattern"]))
        eligible = _eligible(scope, data, n, cfg)
        row = {**scope, "year": int(year), "n": n, "n_colon": nc,
               "n_colon_valid_pair": _rate_count(part, "colon_valid_pair"),
               "eligible_for_models": int(eligible), "colon_rate": nc / n,
               "surface_entropy_bits": shannon_entropy(shapes),
               "gerund_rate": _counts(part["starts_with_gerund"]).mean(),
               "marker_any_rate": _counts(part["marker_any"]).mean(),
               "mean_words": _counts(part["word_count"]).mean()}
        for name in names:
            col = "tpl_" + name
            count = _rate_count(part, col)
            row[col] = count/n
            row[col + "_count"] = count
            row[col + "_conditional"] = _fraction(count, nc)
            for denom, size in (("all_titles", n), ("colon_titles", nc)):
                if denom == "colon_titles" and name == "has_colon":
                    continue
                rates.append({**scope, "year": int(year), "template": name,
                              "denominator": denom, "count": count, "n": size,
                              "rate_per_1k": 1000*_fraction(count, size)})
        yearly.append(row)
    return yearly, rates


def opening_diversity(scope, data, cfg):
    """Yearly raw and equal-size estimates for independent pre-colon openings."""
    rows = []
    settings = cfg["analysis"]["rarefaction"]
    for k in cfg["features"]["opening_ngram_sizes"]:
        column = f"pre_opening_{k}gram"
        values = {int(y): _valid_strings(g[column]) for y, g in data.groupby("year", sort=True)}
        eligible = {y: len(v) for y, v in values.items() if _eligible(scope, data, len(v), cfg)}
        size = min(eligible.values()) if len(eligible) >= 2 and settings["enabled"] else None
        for year, v in values.items():
            raw = diversity_metrics(list(Counter(v).values()))
            row = {**scope, "year": year, "segment": "pre_colon", "ngram_size": k,
                   "eligible_n": len(v), "eligible_for_models": int(year in eligible),
                   "rarefaction_n": size if year in eligible else None, **raw}
            if size and year in eligible:
                rng = np.random.default_rng(_seed(settings["seed"], *scope.values(), "pre", k, year))
                mean, sd = rarefy(v, size, settings["replicates"], rng)
                for i, metric in enumerate(METRICS):
                    row["rarefied_" + metric], row["rarefied_" + metric + "_sd"] = mean[i], sd[i]
            else:
                for metric in METRICS:
                    row["rarefied_" + metric] = row["rarefied_" + metric + "_sd"] = np.nan
            rows.append(row)
    return rows


def paired_diversity(scope, data, cfg):
    """Compare identical eligible title pairs and paired rarefied differences."""
    rows = []
    if not cfg["analysis"].get("paired_pre_post_comparison", True):
        return rows
    settings = cfg["analysis"]["rarefaction"]
    for k in cfg["features"]["paired_ngram_sizes"]:
        values = {}
        for year, part in data.groupby("year", sort=True):
            left, right = _texts(part[f"pre_opening_{k}gram"]), _texts(part[f"post_opening_{k}gram"])
            mask = left.ne("") & right.ne("") & _counts(part[f"paired_eligible_{k}gram"]).eq(1)
            values[int(year)] = (left[mask].tolist(), right[mask].tolist())
        eligible = {y: len(pair[0]) for y, pair in values.items() if _eligible(scope, data, len(pair[0]), cfg)}
        size = min(eligible.values()) if len(eligible) >= 2 and settings["enabled"] else None
        for year, (left, right) in values.items():
            l = np.array(list(diversity_metrics(list(Counter(left).values())).values()))
            r = np.array(list(diversity_metrics(list(Counter(right).values())).values()))
            row = {**scope, "year": year, "ngram_size": k, "paired_n": len(left),
                   "eligible_for_models": int(year in eligible),
                   "rarefaction_n": size if year in eligible else None}
            for key, arr in zip(("pre_", "post_", "pre_minus_post_"), (l, r, l-r)):
                row.update({key + m: arr[i] for i, m in enumerate(METRICS)})
            if size and year in eligible:
                rng = np.random.default_rng(_seed(settings["seed"], *scope.values(), "paired", k, year))
                mean, sd = paired_rarefy(left, right, size, settings["replicates"], rng)
            else:
                mean = sd = np.full((3, len(METRICS)), np.nan)
            for j, key in enumerate(("pre_", "post_", "pre_minus_post_")):
                for i, m in enumerate(METRICS):
                    row["rarefied_" + key + m] = mean[j, i]
                    row["rarefied_" + key + m + "_sd"] = sd[j, i]
            rows.append(row)
    return rows


def opening_frequency(scope, data, cfg):
    """Data-driven discovery: reporting threshold only, no diversity filtering."""
    rows = []
    threshold = int(cfg["analysis"]["min_ngram_total_count"])
    for k in cfg["features"]["opening_ngram_sizes"]:
        col = f"pre_opening_{k}gram"
        global_counts = Counter(_valid_strings(data[col]))
        keep = sorted(word for word, count in global_counts.items() if count >= threshold)
        for year, part in data.groupby("year", sort=True):
            v = _valid_strings(part[col])
            colon_n = _rate_count(part, "has_colon")
            counts = Counter(v)
            for word in keep:
                rows.append({**scope, "year": int(year), "ngram_size": k, "opening": word,
                             "count": counts[word], "eligible_n": len(v), "colon_n": colon_n, "all_n": len(part),
                             "total_count": global_counts[word],
                             "rate_per_1k_eligible": 1000*_fraction(counts[word], len(v)),
                             "rate_per_1k_colon": 1000*_fraction(counts[word], colon_n),
                             "rate_per_1k_all": 1000*counts[word]/len(part)})
    return rows


def marker_annual(scope, data, markers):
    """Lexical marker token and title-prevalence counts with explicit denominators."""
    rows = []
    for year,part in data.groupby("year",sort=True):
        for segment,prefix,total_col in (("title","","word_count"),
                ("pre_colon","pre_","pre_colon_word_count"),("post_colon","post_","post_colon_word_count")):
            lengths = _counts(part[total_col])
            valid = lengths.notna() & lengths.gt(0)
            size = int(valid.sum())
            total = int(lengths.fillna(0).sum())
            for marker in markers:
                values = _counts(part[prefix+"marker_count_"+marker])
                count = int(values.fillna(0).sum())
                title_count = int((values.gt(0) & valid).sum())
                rows.append({**scope,"year":int(year),"segment":segment,"marker":marker,
                             "token_count":count,"token_n":total,"title_count":title_count,
                             "title_n":size,"rate_per_1k_tokens":1000*_fraction(count,total),
                             "rate_per_1k_titles":1000*_fraction(title_count,size)})
    return rows


def _log_odds(count_pre, n_pre, count_post, n_post):
    """Haldane–Anscombe correction: log post odds minus log pre odds."""
    if not n_pre or not n_post:
        return np.nan
    if not (0 <= count_pre <= n_pre and 0 <= count_post <= n_post):
        raise ValueError("Success count is outside its denominator.")
    if (count_pre == count_post == 0) or (count_pre == n_pre and count_post == n_post):
        return np.nan  # No observed variation between either period.
    return (math.log((count_post + .5)/(n_post-count_post + .5))
            - math.log((count_pre + .5)/(n_pre-count_pre + .5)))


def period_comparisons(scope, data, markers, names, cut):
    """Prespecified cut; log-odds for templates and exact lexical token counts."""
    pre = data[data["year"] < cut]
    post = data[data["year"] >= cut]
    template_rows, marker_rows = [], []
    for denom in ("all_titles", "colon_titles"):
        a, b = pre, post
        if denom == "colon_titles":
            a = a[_counts(a["has_colon"]).eq(1)]
            b = b[_counts(b["has_colon"]).eq(1)]
        for name in names:
            if denom == "colon_titles" and name == "has_colon":
                continue
            ca, cb = _rate_count(a, "tpl_"+name), _rate_count(b, "tpl_"+name)
            template_rows.append({**scope, "template": name, "denominator": denom,
                                  "cut_year": cut, "pre_n": len(a), "post_n": len(b),
                                  "pre_count": ca, "post_count": cb,
                                  "pre_per_1k": 1000*_fraction(ca, len(a)),
                                  "post_per_1k": 1000*_fraction(cb, len(b)),
                                  "log_odds_ratio": _log_odds(ca, len(a), cb, len(b))})
    for segment, p, total_col in (("title", "", "word_count"),
                                  ("pre_colon", "pre_", "pre_colon_word_count"),
                                  ("post_colon", "post_", "post_colon_word_count")):
        na, nb = _rate_count(pre, total_col), _rate_count(post, total_col)
        for marker in markers:
            ca = _rate_count(pre, p+"marker_count_"+marker)
            cb = _rate_count(post, p+"marker_count_"+marker)
            marker_rows.append({**scope, "segment": segment, "marker": marker, "cut_year": cut,
                                "pre_tokens": na, "post_tokens": nb,
                                "pre_count": ca, "post_count": cb,
                                "pre_per_1k_tokens": 1000*_fraction(ca, na),
                                "post_per_1k_tokens": 1000*_fraction(cb, nb),
                                "log_odds_ratio": _log_odds(ca, na, cb, nb)})
    return marker_rows, template_rows


def fit_its_ols(years, values, cut_year, cfg):
    """Unweighted segmented annual OLS; descriptive estimates, not causal tests."""
    x, y = np.asarray(years, float), np.asarray(values, float)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    bp = cfg["breakpoints"]
    n = len(x)
    if (n < max(5, int(bp["min_total_years"])) or len(set(x)) != n
            or sum(x < cut_year) < int(bp["min_pre"])
            or sum(x >= cut_year) < int(bp["min_post"])
            or np.all(y == y[0])):
        return None
    time = x - cut_year
    post = (x >= cut_year).astype(float)
    design = np.column_stack([np.ones(n), time, post, np.maximum(time, 0)])
    if np.linalg.matrix_rank(design) != 4:
        return None
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ beta
    sse = float(residual @ residual)
    sst = float(((y-y.mean())**2).sum())
    dof = n-4
    se = np.sqrt(np.maximum(np.diag((sse/dof)*np.linalg.pinv(design.T@design)),0))
    return {"cut_year": int(cut_year), "n_years": n, "n_pre_years": int(sum(x<cut_year)),
            "n_post_years": int(sum(x>=cut_year)), "residual_df": dof,
            "pre_slope": float(beta[1]), "level_jump": float(beta[2]),
            "slope_change": float(beta[3]), "post_slope": float(beta[1]+beta[3]),
            "level_jump_se_ols": float(se[2]), "slope_change_se_ols": float(se[3]),
            "sse": sse, "bic": n*math.log(max(sse/n, np.finfo(float).tiny))+4*math.log(n),
            "r2": 1-sse/sst if sst else np.nan}


def model_series(yearly, diversity, paired, cfg, names):
    """Keep each outcome on the same eligible annual scale across candidate cuts."""
    groups = yearly.groupby(SCOPE, sort=True)
    for keys, part in groups:
        p = part[part["eligible_for_models"].eq(1)]
        scope = dict(zip(SCOPE, keys))
        cols = ["colon_rate", *["tpl_"+n for n in names if n != "has_colon"],
                *["tpl_"+n+"_conditional" for n in names if n != "has_colon"]]
        for col in cols:
            q = p
            if col.endswith("_conditional") and scope["level"] != "overall":
                q = p[p["n_colon"] >= cfg["analysis"]["min_field_year_n"]]
            yield scope, col, q["year"], q[col]
    if not diversity.empty:
        for keys, part in diversity.groupby(SCOPE+["ngram_size"], sort=True):
            p = part[part["eligible_for_models"].eq(1)]
            prefix = "rarefied_" if cfg["analysis"]["rarefaction"]["enabled"] else ""
            for metric in METRICS:
                yield dict(zip(SCOPE,keys[:-1])), f"pre_{keys[-1]}gram_{prefix}{metric}", p["year"], p[prefix+metric]
    if not paired.empty:
        for keys, part in paired.groupby(SCOPE+["ngram_size"], sort=True):
            p = part[part["eligible_for_models"].eq(1)]
            prefix = "rarefied_" if cfg["analysis"]["rarefaction"]["enabled"] else ""
            for metric in METRICS:
                yield dict(zip(SCOPE,keys[:-1])), f"paired_{keys[-1]}gram_pre_minus_post_{prefix}{metric}", p["year"], p[prefix+"pre_minus_post_"+metric]


def run_models(yearly, diversity, paired, cfg, names):
    fixed, scans, best = [], [], []
    criterion = cfg["breakpoints"]["selection_criterion"]
    if criterion not in ("sse", "bic", "r2"):
        raise ValueError("Invalid breakpoint selection criterion.")
    for scope, outcome, years, values in model_series(yearly, diversity, paired, cfg, names):
        trace = {**scope, "outcome": outcome}
        cuts = [(cfg["study"]["intervention_year"], "fixed")] + [
            (y, "placebo_exploratory") for y in cfg["study"]["placebo_years"]]
        for cut, kind in cuts:
            fit = fit_its_ols(years, values, cut, cfg)
            if fit:
                fixed.append({**trace, "cut_type": kind, **fit})
        candidates = []
        for cut in sorted(set(years)):
            fit = fit_its_ols(years, values, cut, cfg)
            if fit:
                candidates.append({**trace, **fit})
        if not candidates:
            continue
        scores = np.array([c[criterion] for c in candidates])
        optimal = np.max(scores) if criterion == "r2" else np.min(scores)
        ties = np.isclose(scores, optimal, rtol=1e-8, atol=1e-12)
        # Preserve ties rather than implying a unique estimated breakpoint.
        for candidate, tied in zip(candidates, ties):
            candidate["criterion"] = criterion
            candidate["is_best_selected"] = int(tied)
            scans.append(candidate)
            if tied:
                best.append({**candidate, "tied_best_count": int(sum(ties))})
    return fixed, scans, best


def classification_coverage(work, cfg):
    rows = []
    for (group,year),part in work.groupby(["group","year"],sort=True):
        for level in ("domain","field","subfield","topic"):
            name = cfg["study"].get("field_column","field_name") if level=="field" else level+"_name"
            ident = level+"_id"
            known = int((_texts(part[ident]).ne("") & _texts(part[name]).ne("")).sum()) if ident in part and name in part else 0
            rows.append({"group":group,"year":int(year),"level":level,"n":len(part),
                         "known_n":known,"missing_n":len(part)-known,"known_rate":known/len(part)})
    return rows


def validate_inputs(work, markers, names, cfg):
    if work.empty or work["id"].duplicated().any():
        raise ValueError("Input must contain nonempty, unique work IDs.")
    if set(work["group"]) != {"all_en"}:
        raise ValueError("Unexpected cohort in the feature table.")
    years = _counts(work["year"])
    if years.isna().any() or not years.isin(cfg["study"]["years"]).all():
        raise ValueError("Invalid publication year.")
    colon = _counts(work["has_colon"])
    if not colon.isin([0,1]).all():
        raise ValueError("Invalid has_colon indicator.")
    if set(names) != set(cfg["features"]["regex_templates"]) or set(markers) != set(cfg["features"]["lexical_markers"]):
        raise ValueError("Feature definitions differ from the study configuration.")
    for name in names:
        v = _counts(work["tpl_"+name])
        if not v.isin([0,1]).all() or (v > colon).any():
            raise ValueError(f"Invalid template indicator: {name}")
    if not _counts(work["tpl_has_colon"]).eq(colon).all():
        raise ValueError("Inconsistent colon indicators.")
    for k in cfg["features"]["opening_ngram_sizes"]:
        pre = _texts(work[f"pre_opening_{k}gram"]).ne("")
        post = _texts(work[f"post_opening_{k}gram"]).ne("")
        if (pre & colon.eq(0)).any() or (post & colon.eq(0)).any():
            raise ValueError("Colon-free titles have artificial pre/post openings.")
        if not _counts(work[f"pre_eligible_{k}gram"]).eq(pre.astype(int)).all() or not _counts(work[f"post_eligible_{k}gram"]).eq(post.astype(int)).all():
            raise ValueError("Opening eligibility indicators are inconsistent.")
        if k in cfg["features"]["paired_ngram_sizes"] and not _counts(work[f"paired_eligible_{k}gram"]).eq((pre & post).astype(int)).all():
            raise ValueError("Paired opening eligibility is inconsistent.")
    for marker in markers:
        for prefix, denom in (("", "word_count"),("pre_","pre_colon_word_count"),("post_","post_colon_word_count")):
            count, total = _counts(work[prefix+"marker_count_"+marker]), _counts(work[denom])
            if (count.fillna(0) < 0).any() or (count.fillna(0) > total.fillna(0)).any() or not count.isna().eq(total.isna()).all():
                raise ValueError("Invalid lexical marker count or denominator.")
    if set(cfg["analysis"]["diversity_metrics"]) != set(METRICS):
        raise ValueError("Unexpected diversity metric specification.")
    if set(cfg["analysis"]["rate_denominators"]) != {"all_titles","colon_titles"}:
        raise ValueError("Both predefined rate denominators are required.")
    settings = cfg["analysis"]["rarefaction"]
    if settings["sample_size_rule"] != "minimum_eligible_cell" or int(settings["replicates"]) < 1:
        raise ValueError("Invalid rarefaction configuration.")
    if cfg["analysis"]["primary_cutoff"] != "fixed":
        raise ValueError("Primary log-odds cutoff must remain fixed.")
    return work.assign(year=years.astype(int))


def analyze(work, markers, names, cfg, out_dir, logger):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    annual, rates, div, pair, openings, marker, template, marker_year = ([] for _ in range(8))
    for scope, data in scopes(work,cfg):
        y, r = annual_metrics(scope,data,names,cfg)
        annual.extend(y); rates.extend(r)
        div.extend(opening_diversity(scope,data,cfg))
        pair.extend(paired_diversity(scope,data,cfg))
        openings.extend(opening_frequency(scope,data,cfg))
        marker_year.extend(marker_annual(scope,data,markers))
        m,t = period_comparisons(scope,data,markers,names,int(cfg["study"]["intervention_year"]))
        marker.extend(m); template.extend(t)
    yearly = pd.DataFrame(annual)
    diversity = pd.DataFrame(div)
    paired = pd.DataFrame(pair)
    marker_df,template_df = pd.DataFrame(marker),pd.DataFrame(template)
    _write(yearly[yearly.level=="overall"],out/"yearly_metrics.csv")
    _write(yearly[yearly.level!="overall"],out/"field_yearly_metrics.csv")
    _write(rates,out/"template_yearly_rates.csv")
    _write(diversity,out/"opening_diversity.csv")
    _write(paired,out/"paired_opening_diversity.csv", list(paired.columns) if len(paired.columns) else SCOPE+["year","ngram_size","paired_n"])
    _write(openings,out/"opening_frequency.csv", SCOPE+["year","ngram_size","opening","count","eligible_n","colon_n","all_n","total_count","rate_per_1k_eligible","rate_per_1k_colon","rate_per_1k_all"])
    _write(marker_year,out/"marker_yearly_rates.csv")
    _write(marker_df,out/"marker_log_odds.csv")
    _write(template_df,out/"template_log_odds.csv")
    _write(classification_coverage(work,cfg),out/"classification_coverage.csv")
    fixed, scans, best = run_models(yearly,diversity,paired,cfg,names)
    fit_columns = SCOPE+["outcome","cut_year","n_years","n_pre_years","n_post_years","residual_df",
                         "pre_slope","level_jump","slope_change","post_slope","level_jump_se_ols",
                         "slope_change_se_ols","sse","bic","r2"]
    _write(fixed,out/"its_results.csv",fit_columns+["cut_type"])
    _write(scans,out/"auto_breakpoints.csv",fit_columns+["criterion","is_best_selected"])
    _write(best,out/"auto_breakpoints_summary.csv",fit_columns+["criterion","is_best_selected","tied_best_count"])
    # Do not store API credentials. This is an analysis-only reproducibility record.
    metadata = {
        "years": sorted(map(int, work["year"].unique())),
        "n_titles": len(work),
        "primary_segment": "pre_colon",
        "primary_cutoff": int(cfg["study"]["intervention_year"]),
        "placebo_years": cfg["study"]["placebo_years"],
        "feature_settings": cfg["features"],
        "analysis_settings": cfg["analysis"],
        "breakpoint_settings": cfg["breakpoints"],
        "interpretation": {
            "rarefaction": "SD describes repeated subsamples, not a confidence interval.",
            "paired_difference": "Pre-colon minus post-colon, with the same title rows.",
            "log_odds": "Natural log of smoothed post/pre odds; no variation is missing.",
            "its": "Unweighted annual segmented OLS; conventional SE, no autocorrelation correction.",
            "breakpoints": "Exploratory; tied best candidates are retained, no causal inference.",
            "field_groups": "Primary classification, with missing metadata retained overall."
        }
    }
    (out/"analysis_manifest.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    logger.info("Statistics saved in %s (%d annual scope rows, %d fixed/placebo models).",out,len(yearly),len(fixed))
    return (yearly[yearly.level=="overall"].reset_index(drop=True),
            marker_df[marker_df.level=="overall"].reset_index(drop=True),
            template_df[template_df.level=="overall"].reset_index(drop=True))


def run(work, all_markers, regex_names, cfg, out_dir, logger=None):
    logger = logger or logging.getLogger(__name__)
    work = validate_inputs(work,all_markers,regex_names,cfg)
    result = analyze(work,all_markers,regex_names,cfg,out_dir,logger)
    excluded = cfg["study"].get("sensitivity_exclude_years",[])
    if excluded:
        subset = work[~work["year"].isin(excluded)]
        if subset.empty:
            raise ValueError("Sensitivity analysis would remove all titles.")
        dest = Path(out_dir)/"sensitivity"/("exclude_"+"_".join(map(str,sorted(excluded))))
        analyze(subset,all_markers,regex_names,cfg,dest,logger)
    return result


def main():
    import yaml
    if __package__:
        from . import fetch_openalex, extract_features
    else:
        import fetch_openalex
        import extract_features
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="config.yaml")
    parser.add_argument("--out-dir",default=None)
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(levelname)s | %(message)s")
    logger=logging.getLogger(__name__)
    with open(args.config,encoding="utf-8") as stream:
        cfg=yaml.safe_load(stream)
    try:
        corpus=fetch_openalex.run(cfg,mode="reuse",logger=logger)
        work,markers,names=extract_features.run(corpus,cfg,logger)
        run(work,markers,names,cfg,args.out_dir or cfg["study"]["output_dir"],logger)
    except (ValueError,OSError,RuntimeError) as exc:
        raise SystemExit(str(exc)) from None


if __name__=="__main__":
    main()
