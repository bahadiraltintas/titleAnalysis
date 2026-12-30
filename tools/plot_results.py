"""Publication figures for pre-colon scholarly-title homogenization.

Read the saved statistical tables; no new hypothesis tests or AI labels.
PNG and vector PDF figures have fixed filenames and explicit denominators.
"""

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

COLORS = ["#176B87", "#D55E00", "#009E73", "#704C9F", "#B08300", "#566573"]
CUTOFF_COLOR = "#8F4545"
PRE_COLOR = "#176B87"
POST_COLOR = "#D55E00"
METRICS = [("shannon_entropy_bits", "Shannon entropy (bits)"),
           ("hhi", "HHI concentration"),
           ("unique_ngram_share", "Unique opening share"),
           ("top_10_share", "Top-10 share")]


def resolve_figures_dir(cfg=None, out_dir=None):
    cfg = cfg or {}
    study = cfg.get("study", {})
    return Path(out_dir or study.get("figures_dir") or cfg.get("plotting", {}).get("figures_dir")
                or Path(study.get("output_dir", "outputs"))/"figures")


def _style():
    return {"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
            "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
            "axes.grid": False, "legend.frameon": False, "savefig.facecolor": "white",
            "pdf.fonttype": 42, "ps.fonttype": 42, "figure.facecolor": "white"}


def _read(root, name, columns=(), required=False):
    path = Path(root)/name
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Run analyze_stats.py first; missing {path}.")
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        df = pd.DataFrame()
    missing = set(columns)-set(df.columns)
    if missing and (required or not df.empty):
        raise ValueError(f"{name} missing required columns: {sorted(missing)}")
    return df


def _overall(df):
    return df[df["level"].eq("overall")].copy() if not df.empty and "level" in df else df.copy()


def _numeric(df, col):
    return pd.to_numeric(df[col], errors="coerce")


def _finite(df, col):
    return df.loc[np.isfinite(_numeric(df,col))].copy() if col in df else df.iloc[:0].copy()


def _title(name):
    names = {"from_to_colon":"From … to …", "a_new_paradigm_colon":"A new paradigm",
             "a_comprehensive_colon":"A comprehensive", "has_colon":"Any colon"}
    return names.get(name,name.removesuffix("_colon").replace("_"," ").capitalize())


def _year_axis(ax, years, cut):
    years = sorted(set(map(int,years)))
    if not years:
        return
    ax.set_xticks(years)
    if len(years) > 7:
        ax.tick_params(axis="x", labelrotation=35)
    ax.set_xlim(years[0]-.3, years[-1]+.3 if len(years)>1 else years[0]+.3)
    if years[0] < cut <= years[-1]:
        ax.axvline(cut-.5,color=CUTOFF_COLOR,linestyle="--",linewidth=1.15,zorder=1)
    ax.set_xlabel("Publication year")
    ax.grid(axis="y",alpha=.22,linewidth=.6)


def _series(ax, frame, value, label=None, color=PRE_COLOR, marker="o"):
    if value not in frame:
        return False
    frame=frame.sort_values("year")
    values=_numeric(frame,value)
    if not np.isfinite(values).any():
        return False
    ax.plot(frame["year"],values,marker=marker,markersize=4,linewidth=1.7,color=color,label=label)
    return True


def _shared_legend(fig, axes, ncols=4):
    items={}
    for ax in axes:
        handles,labels=ax.get_legend_handles_labels()
        items.update(zip(labels,handles))
    if items:
        try:
            fig.legend(items.values(),items.keys(),loc="outside lower center",ncol=ncols,fontsize=9)
        except ValueError:  # Matplotlib versions without constrained outside legends
            fig.legend(items.values(),items.keys(),loc="lower center",
                       bbox_to_anchor=(.5,-.035),ncol=ncols,fontsize=9)


def _percentage(ax):
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_ylim(bottom=0)


def _no_data(ax, text="Insufficient eligible observations"):
    ax.text(.5,.5,text,ha="center",va="center",transform=ax.transAxes,color="#656565",wrap=True)
    ax.set_axis_off()


def _atomic_save(fig, path, dpi):
    path=Path(path)
    fd,tmp=tempfile.mkstemp(prefix="."+path.stem+".",suffix=path.suffix,dir=path.parent)
    os.close(fd)
    try:
        fig.savefig(tmp,dpi=dpi,bbox_inches="tight",pad_inches=.13)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class Writer:
    def __init__(self, root, dpi, logger):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.dpi=int(dpi);self.logger=logger;self.files=[];self.skipped=[]
        if self.dpi<50:
            raise ValueError("plotting.dpi must be at least 50.")

    def save(self, fig, name, caption):
        try:
            for ext in ("png","pdf"):
                path=self.root/(name+"."+ext)
                _atomic_save(fig,path,self.dpi)
                self.files.append({"file":path.name,"caption":caption})
            self.logger.info("Saved %s (.png, .pdf).",name)
        finally:
            plt.close(fig)

    def skip(self,name,reason,fig=None):
        if fig is not None: plt.close(fig)
        self.skipped.append({"figure":name,"reason":reason})
        self.logger.warning("Skipping %s: %s.",name,reason)

    def finish(self):
        manifest=self.root/"figure_manifest.json"
        # Previously generated but now unavailable figures are stale; remove
        # only exact paths recorded by this module's prior manifest.
        old=[]
        if manifest.is_file():
            try:
                old=json.loads(manifest.read_text(encoding="utf-8")).get("files",[])
            except (OSError,ValueError):
                self.logger.warning("Old figure manifest unreadable; no stale files removed.")
        current={x["file"] for x in self.files}
        for entry in old:
            name=entry.get("file","")
            if name not in current and Path(name).name==name and name.startswith("fig_") and Path(name).suffix in (".png",".pdf"):
                (self.root/name).unlink(missing_ok=True)
        value={"files":self.files,"skipped":self.skipped}
        manifest.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
        return value


def colon_trend(w,yearly,cut):
    fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
    if not _series(ax,yearly,"colon_rate"):
        return w.skip("fig_colon_trend","no annual colon rates",fig)
    ax.set_title("Share of scholarly titles containing a colon")
    ax.set_ylabel("Titles with a colon (%)")
    _percentage(ax);_year_axis(ax,yearly.year,cut)
    w.save(fig,"fig_colon_trend","Share of all eligible titles containing at least one literal colon. Dashed line: fixed reference cutoff.")


def overview(w,annual,div,cut,rarefied):
    prefix="rarefied_" if rarefied else ""
    d=div[div["ngram_size"].eq(1)] if not div.empty else div
    fig,axes=plt.subplots(2,2,figsize=(11,7.2),layout="constrained")
    panels=[(annual,"colon_rate","Colon use","All titles (%)",True),
            (d,prefix+"shannon_entropy_bits","Pre-colon opening diversity","Shannon entropy (bits)",False),
            (d,prefix+"hhi","Pre-colon concentration","HHI",False),
            (d,prefix+"top_10_share","Dominant pre-colon openings","Top-10 share (%)",True)]
    present=0
    for ax,(data,col,title,label,pct) in zip(axes.flat,panels):
        if data.empty or not _series(ax,data,col):
            _no_data(ax);continue
        present+=1;ax.set_title(title);ax.set_ylabel(label);_year_axis(ax,data.year,cut)
        if pct:_percentage(ax)
        else:ax.set_ylim(bottom=0)
    if not present:return w.skip("fig_trends","no annual metrics",fig)
    fig.suptitle("Scholarly-title homogenization: colon use and opening unigrams",fontsize=13)
    w.save(fig,"fig_trends",f"All-title colon rate and {'equal-sample-size' if rarefied else 'raw'} diversity/concentration of eligible pre-colon unigrams.")


def opening_diversity(w,div,cut,rarefied):
    name="fig_opening_diversity" if rarefied else "fig_opening_diversity_raw"
    fig,axes=plt.subplots(2,2,figsize=(11,7.4),layout="constrained")
    prefix="rarefied_" if rarefied else ""
    present=0
    for ax,(metric,label) in zip(axes.flat,METRICS):
        ok=False
        if not div.empty:
            for i,(k,g) in enumerate(div.groupby("ngram_size",sort=True)):
                if _series(ax,g,prefix+metric,f"{k}-gram",COLORS[i%len(COLORS)]):ok=True
        if not ok:_no_data(ax);continue
        present+=1;ax.set_ylabel(label);ax.set_title(label);_year_axis(ax,div.year,cut)
        ax.set_ylim(bottom=0)
        if metric.endswith("share"):_percentage(ax)
    if not present:return w.skip(name,"no eligible diversity estimates",fig)
    _shared_legend(fig,axes.flat)
    fig.suptitle(("Equal-sample-size" if rarefied else "Raw")+" pre-colon opening diversity",fontsize=13)
    w.save(fig,name,("Rarefied to equal eligible sample size within each n-gram length." if rarefied else
                     "Raw diversity measures; differences in eligible sample size may affect estimates."))


def paired(w,df,cut,rarefied):
    name="fig_paired_diversity"
    if df.empty or "ngram_size" not in df:return w.skip(name,"no paired opening estimates")
    sizes=sorted(df.ngram_size.unique())
    fig,axes=plt.subplots(2,len(sizes),figsize=(max(7,4*len(sizes)),7),squeeze=False,sharey="row",layout="constrained")
    prefix="rarefied_" if rarefied else ""
    present=0
    for j,k in enumerate(sizes):
        g=df[df.ngram_size.eq(k)]
        for row,(metric,label) in enumerate(METRICS[:2]):
            ax=axes[row,j]
            pre=_series(ax,g,prefix+"pre_"+metric,"Before colon",PRE_COLOR)
            post=_series(ax,g,prefix+"post_"+metric,"After colon",POST_COLOR,"s")
            if not(pre or post):_no_data(ax);continue
            present+=1;ax.set_title(f"{k}-gram · {label}");ax.set_ylabel(label)
            _year_axis(ax,g.year,cut);ax.set_ylim(bottom=0)
    if not present:return w.skip(name,"no finite paired diversity values",fig)
    _shared_legend(fig,axes.flat,ncols=2)
    fig.suptitle("Matched before- and after-colon openings",fontsize=13)
    w.save(fig,name,"Both segments use the same eligible articles; equal-size subsampling uses identical article indices on both sides when enabled.")


def beyond(w,rates,cut):
    name="fig_beyond_trend"
    if rates.empty:return w.skip(name,"no template rates")
    data=rates[rates.template.eq("beyond_colon")]
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.4),sharey=True,layout="constrained")
    present=0
    for ax,denom,title in zip(axes,("all_titles","colon_titles"),("All eligible titles","Titles containing a colon")):
        g=data[data.denominator.eq(denom)]
        if not _series(ax,g,"rate_per_1k"):_no_data(ax);continue
        present+=1;ax.set_title(title);ax.set_ylabel("Beyond … : per 1,000 titles")
        _year_axis(ax,g.year,cut);ax.set_ylim(bottom=0)
    if not present:return w.skip(name,"Beyond template unavailable",fig)
    fig.suptitle("Annual use of the opening template “Beyond … :”",fontsize=13)
    w.save(fig,name,"Same Beyond-template numerator; two different denominators, shown independently.")


def templates(w,df,cut):
    if df.empty:return w.skip("fig_templates","no period template estimates")
    df=df[~df.template.eq("has_colon")]
    if df.empty:return w.skip("fig_templates","no named templates")
    order=(df[df.denominator.eq("all_titles")].sort_values(["post_per_1k","template"],na_position="first").template.tolist())
    if not order:return w.skip("fig_templates","all-title estimates missing")
    fig,axes=plt.subplots(1,2,figsize=(12,max(5,0.34*len(order)+1.5)),sharey=True,sharex=True,layout="constrained")
    for ax,denom,title in zip(axes,("all_titles","colon_titles"),("Per 1,000 all titles","Per 1,000 colon titles")):
        g=df[df.denominator.eq(denom)].set_index("template").reindex(order)
        y=np.arange(len(order))
        ax.barh(y-.19,_numeric(g,"pre_per_1k"),height=.35,color=PRE_COLOR,label=f"Before {cut}")
        ax.barh(y+.19,_numeric(g,"post_per_1k"),height=.35,color=POST_COLOR,label=f"{cut} onward")
        ax.set_yticks(y,[_title(x) for x in order]);ax.set_title(title);ax.set_xlabel("Rate per 1,000")
        ax.grid(axis="x",alpha=.2);ax.legend(fontsize=8)
    fig.suptitle("Prespecified title templates: before and after the reference cutoff",fontsize=13)
    w.save(fig,"fig_templates","Period rates based on the fixed reference year, not on data-selected breakpoints.")


def template_odds(w,df,cut):
    name="fig_template_log_odds"
    if df.empty:return w.skip(name,"no template log-odds")
    df=_finite(df[~df.template.eq("has_colon")],"log_odds_ratio")
    if df.empty:return w.skip(name,"no finite template log-odds")
    order=df.groupby("template").log_odds_ratio.mean().sort_values().index.tolist()
    fig,axes=plt.subplots(1,2,figsize=(12,max(5,.35*len(order)+1.4)),sharey=True,sharex=True,layout="constrained")
    for ax,denom,title in zip(axes,("all_titles","colon_titles"),("All-title denominator","Colon-title denominator")):
        vals=_numeric(df[df.denominator.eq(denom)].set_index("template").reindex(order),"log_odds_ratio")
        y=np.arange(len(order));ax.barh(y,vals,color=[POST_COLOR if x>0 else PRE_COLOR for x in vals])
        ax.axvline(0,color="#555",linewidth=.9);ax.set_yticks(y,[_title(x) for x in order])
        for yi,value in zip(y,vals):
            if not np.isfinite(value):ax.annotate("NA",(0,yi),xytext=(4,0),textcoords="offset points",va="center",fontsize=8,color="#777")
        ax.set_xlabel("Log odds ratio (post / pre)");ax.set_title(title);ax.grid(axis="x",alpha=.2)
    fig.suptitle(f"Change in template odds at the fixed {cut} cutoff",fontsize=13)
    w.save(fig,name,"Natural-log smoothed period odds ratios; positive values indicate higher post-period odds. Missing values are not zero.")


def markers(w,df,cut,limit):
    name="fig_top_markers"
    if df.empty:return w.skip(name,"no lexical marker comparisons")
    df=_finite(df[df.segment.eq("pre_colon")],"log_odds_ratio")
    if df.empty:return w.skip(name,"no pre-colon marker with finite odds")
    df=df.assign(magnitude=df.log_odds_ratio.abs()).sort_values(["magnitude","marker"],ascending=[False,True]).head(limit)
    df=df.sort_values("log_odds_ratio")
    fig,ax=plt.subplots(figsize=(8,max(4,.35*len(df)+1.5)),layout="constrained")
    ax.barh(df.marker,df.log_odds_ratio,color=[POST_COLOR if x>0 else PRE_COLOR for x in df.log_odds_ratio])
    ax.axvline(0,color="#555",linewidth=.9);ax.grid(axis="x",alpha=.2)
    ax.set_xlabel("Token log odds ratio (post / pre)")
    ax.set_title(f"Pre-colon lexical markers: largest changes at {cut}")
    w.save(fig,name,"Selected by absolute descriptive change in pre-colon token odds; not a classifier of AI authorship.")


def _heatmap(ax,pivot,cut,cmap="viridis",center=None):
    arr=pivot.to_numpy(dtype=float)
    masked=np.ma.masked_invalid(arr)
    color=plt.get_cmap(cmap).copy();color.set_bad("#dddddd")
    if center is not None:
        finite=arr[np.isfinite(arr)]
        scale=max(float(np.max(np.abs(finite-center))),1e-6) if len(finite) else 1
        image=ax.imshow(masked,aspect="auto",cmap=color,vmin=center-scale,vmax=center+scale,interpolation="nearest")
    else:
        image=ax.imshow(masked,aspect="auto",cmap=color,vmin=0,interpolation="nearest")
    ax.set_xticks(range(len(pivot.columns)),[str(x) for x in pivot.columns],rotation=35,ha="right")
    ax.set_yticks(range(len(pivot.index)),[str(x) for x in pivot.index],fontsize=9)
    ax.set_xlabel("Publication year")
    before=sum(int(y)<cut for y in pivot.columns)
    if 0<before<len(pivot.columns):ax.axvline(before-.5,color="white",linewidth=1.5,linestyle="--")
    return image


def discovered(w,df,cut,limit):
    if df.empty:
        return w.skip("fig_opening_frequency","no openings passed the reporting threshold")
    for k,part in df.groupby("ngram_size",sort=True):
        name=f"fig_opening_{int(k)}gram"
        order=(part.groupby("opening").total_count.max().sort_values(ascending=False,kind="stable").head(limit).index.tolist())
        if not order:
            w.skip(name,"no opening passed the reporting threshold");continue
        pivot=part[part.opening.isin(order)].pivot(index="opening",columns="year",values="rate_per_1k_eligible").reindex(order)
        if not np.isfinite(pivot.to_numpy(dtype=float)).any():
            w.skip(name,"no finite annual opening rates");continue
        fig,ax=plt.subplots(figsize=(max(9,6+min(6,max(map(len,order))*.09)),max(4,.34*len(order)+1.7)),layout="constrained")
        im=_heatmap(ax,pivot,cut,"Blues")
        fig.colorbar(im,ax=ax,label="Per 1,000 eligible pre-colon openings",shrink=.85)
        ax.set_title(f"Most frequent pre-colon opening {int(k)}-grams")
        w.save(fig,name,"Data-driven openings ranked by total count over the study period; missing cells shown in gray.")


def field_heatmaps(w,yearly,div,cut,rarefied,limit=12):
    if yearly.empty:return w.skip("fig_field_colon_trends","no disciplinary data")
    for level in ("domain","field","subfield"):
        data=yearly[yearly.level.eq(level)].copy()
        if data.empty:continue
        eligible=data[data.eligible_for_models.eq(1)]
        order=eligible.groupby("category_id").n.sum().sort_values(ascending=False).head(limit).index.tolist()
        if not order:
            w.skip(f"fig_{level}_colon_trends","no sufficiently large annual cells");continue
        labels=data.groupby("category_id").category_name.first().to_dict()
        # Labels use both category name and ID only if duplicate display names exist.
        repeated=pd.Series(list(labels.values())).value_counts()
        labels={i:(f"{n} ({str(i).split('/')[-1]})" if repeated[n]>1 else n) for i,n in labels.items()}
        years=sorted(data.year.unique())
        pivot=eligible[eligible.category_id.isin(order)].pivot(index="category_id",columns="year",values="colon_rate").reindex(index=order,columns=years)
        pivot.index=[labels[i] for i in pivot.index]
        fig,ax=plt.subplots(figsize=(10,max(4,.38*len(order)+1.6)),layout="constrained")
        im=_heatmap(ax,pivot*100,cut,"Blues");fig.colorbar(im,ax=ax,label="Titles with a colon (%)",shrink=.8)
        ax.set_title(f"Colon usage by primary {level} (largest eligible groups)")
        w.save(fig,f"fig_{level}_colon_trends","Only annual cells passing the configured sample threshold are colored; gray means unavailable.")
        if div.empty:continue
        value=("rarefied_" if rarefied else "")+"shannon_entropy_bits"
        subset=div[(div.level.eq(level))&(div.ngram_size.eq(1))&(div.category_id.isin(order))&(div.eligible_for_models.eq(1))]
        subset=_finite(subset,value)
        if subset.empty:
            w.skip(f"fig_{level}_prefix_entropy_change","no comparable unigram entropy estimates");continue
        subset=subset.sort_values("year").copy()
        subset["change"]=subset[value]-subset.groupby("category_id")[value].transform("first")
        subset["baseline"]=subset.groupby("category_id").year.transform("min")
        baseline=subset.groupby("category_id").baseline.first().to_dict()
        valid_order=[i for i in order if i in baseline]
        pivot=subset.pivot(index="category_id",columns="year",values="change").reindex(index=valid_order,columns=years)
        pivot.index=[f"{labels[i]} ({int(baseline[i])})" for i in pivot.index]
        fig,ax=plt.subplots(figsize=(10,max(4,.38*len(valid_order)+1.6)),layout="constrained")
        im=_heatmap(ax,pivot,cut,"RdBu_r",center=0);fig.colorbar(im,ax=ax,label="Change in entropy (bits)",shrink=.8)
        ax.set_title(f"Within-{level} pre-colon unigram entropy change")
        w.save(fig,f"fig_{level}_prefix_entropy_change","Each category is referenced to its own first eligible year (shown in label). Equalized sample sizes, if enabled, can differ between categories; do not compare absolute entropy across categories.")


def breakpoint_scan(w,df,cut,rarefied):
    name="fig_breakpoint_scan"
    if df.empty:return w.skip(name,"no feasible exploratory breakpoints")
    prefix="rarefied_" if rarefied else ""
    chosen=[("colon_rate","Colon usage"),("tpl_beyond_colon","Beyond … : (all titles)"),
            (f"pre_1gram_{prefix}shannon_entropy_bits","Pre-colon unigram entropy")]
    fig,axes=plt.subplots(1,3,figsize=(12,4.1),layout="constrained")
    present=0
    for ax,(outcome,label) in zip(axes,chosen):
        g=df[df.outcome.eq(outcome)].sort_values("cut_year")
        if g.empty:_no_data(ax);continue
        criterion=str(g.criterion.iloc[0]);g=_finite(g,criterion)
        if g.empty:_no_data(ax);continue
        present+=1;ax.plot(g.cut_year,g[criterion],marker="o",color=PRE_COLOR)
        best=g[g.is_best_selected.eq(1)]
        ax.scatter(best.cut_year,best[criterion],color=POST_COLOR,s=37,zorder=3,label="Best candidate(s)")
        if g.cut_year.min()<=cut<=g.cut_year.max():
            ax.axvline(cut,color=CUTOFF_COLOR,linestyle="--",linewidth=1,label="Fixed cutoff")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.set_xlabel("Candidate cutoff year")
        ax.set_ylabel(criterion.upper());ax.set_title(label);ax.grid(alpha=.2);ax.legend(fontsize=7)
    if not present:return w.skip(name,"selected outcomes have no feasible scans",fig)
    fig.suptitle("Exploratory breakpoint scan (separate from the fixed reference analysis)",fontsize=12)
    w.save(fig,name,"Data-dependent candidate ranking is exploratory. No significance or causal inference is implied.")


def coverage(w,df,cut):
    name="fig_classification_coverage"
    if df.empty:return w.skip(name,"no classification coverage table")
    fig,ax=plt.subplots(figsize=(8,4.4),layout="constrained");present=0
    for i,(level,g) in enumerate(df.groupby("level",sort=True)):
        present+=int(_series(ax,g,"known_rate",level.capitalize(),COLORS[i%len(COLORS)]))
    if not present:return w.skip(name,"no coverage estimates",fig)
    ax.set_ylim(0,1.03);_percentage(ax);_year_axis(ax,df.year,cut);ax.legend()
    ax.set_ylabel("Titles with known classification")
    ax.set_title("Annual classification metadata coverage")
    w.save(fig,name,"Missing discipline information is included in overall analysis and reported separately.")


def generate_set(stats_dir,figures_dir,cfg,logger=None):
    logger=logger or logging.getLogger(__name__)
    cut=int(cfg["study"]["intervention_year"])
    settings=cfg["plotting"];rarefied=bool(cfg["analysis"]["rarefaction"]["enabled"])
    annual=_read(stats_dir,"yearly_metrics.csv",["year","colon_rate","n","level"],True)
    if annual.empty:raise ValueError("Annual metrics table is empty.")
    annual=_overall(annual)
    if annual.empty or annual.year.duplicated().any():raise ValueError("Expected one overall annual row per year.")
    div=_read(stats_dir,"opening_diversity.csv",["level","year","ngram_size"],True)
    pair=_read(stats_dir,"paired_opening_diversity.csv",["level","year","ngram_size"])
    rates=_read(stats_dir,"template_yearly_rates.csv",["level","year","template","denominator","rate_per_1k"],True)
    tpl=_read(stats_dir,"template_log_odds.csv",["level","template","denominator","pre_per_1k","post_per_1k","log_odds_ratio","cut_year"],True)
    mrk=_read(stats_dir,"marker_log_odds.csv",["level","segment","marker","log_odds_ratio","cut_year"],True)
    frequency=_read(stats_dir,"opening_frequency.csv",["level","year","ngram_size","opening","total_count","rate_per_1k_eligible"])
    fields=_read(stats_dir,"field_yearly_metrics.csv",["level","category_id","category_name","year","n","colon_rate","eligible_for_models"])
    scans=_read(stats_dir,"auto_breakpoints.csv",["level","outcome","criterion","cut_year","is_best_selected"])
    cov=_read(stats_dir,"classification_coverage.csv",["year","level","known_rate"])
    for table in (tpl,mrk):
        if not table.empty and not _numeric(table,"cut_year").eq(cut).all():
            raise ValueError("Period comparisons do not use the configured fixed cutoff. Re-run statistics.")
    w=Writer(figures_dir,settings["dpi"],logger)
    with plt.rc_context(_style()):
        if settings.get("save_colon_trend",True):colon_trend(w,annual,cut)
        overview(w,annual,_overall(div),cut,rarefied)
        opening_diversity(w,_overall(div),cut,rarefied)
        if rarefied:opening_diversity(w,_overall(div),cut,False)
        paired(w,_overall(pair),cut,rarefied)
        beyond(w,_overall(rates),cut)
        templates(w,_overall(tpl),cut)
        template_odds(w,_overall(tpl),cut)
        markers(w,_overall(mrk),cut,int(settings.get("top_markers_limit",15)))
        discovered(w,_overall(frequency),cut,int(settings.get("top_openings_limit",15)))
        field_heatmaps(w,fields,div,cut,rarefied)
        breakpoint_scan(w,_overall(scans),cut,rarefied)
        coverage(w,cov,cut)
    return w.finish()


def run(yearly_df=None,marker_df=None,template_df=None,cut_year=None,out_dir=None,logger=None,
        cfg=None,stats_dir=None):
    """Pipeline entry point. Tables on disk are authoritative for all figures."""
    if cfg is None:
        import yaml
        with open("config.yaml",encoding="utf-8") as stream:cfg=yaml.safe_load(stream)
    logger=logger or logging.getLogger(__name__)
    if cut_year is not None and int(cut_year)!=int(cfg["study"]["intervention_year"]):
        raise ValueError("Figure cutoff differs from the prespecified study cutoff.")
    stats=Path(stats_dir or cfg["study"]["output_dir"])
    dest=resolve_figures_dir(cfg,out_dir)
    main=generate_set(stats,dest,cfg,logger)
    omitted=cfg["study"].get("sensitivity_exclude_years",[])
    if omitted:
        label="exclude_"+"_".join(map(str,sorted(omitted)))
        sensitivity=stats/"sensitivity"/label
        if not sensitivity.is_dir():
            raise FileNotFoundError(f"Required sensitivity analysis is missing: {sensitivity}")
        generate_set(sensitivity,dest/"sensitivity"/label,cfg,logger)
    return main


def main():
    import yaml
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="config.yaml")
    parser.add_argument("--stats-dir",default=None)
    parser.add_argument("--figures-dir",default=None)
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(levelname)s | %(message)s")
    with open(args.config,encoding="utf-8") as stream:cfg=yaml.safe_load(stream)
    try:
        run(cfg=cfg,stats_dir=args.stats_dir,out_dir=args.figures_dir)
    except (ValueError,OSError,RuntimeError) as exc:
        raise SystemExit(str(exc)) from None


if __name__=="__main__":
    main()
