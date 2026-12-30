"""Run the full scholarly-title homogenization research pipeline.

The configuration defines one annual random cohort of English articles.
The pipeline does not infer or classify AI authorship.
"""

import argparse
import copy
import importlib.metadata
import logging
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from tools import (analyze_stats, build_validation_sample, extract_features,
                   fetch_openalex, plot_results, analyze_core_sensitivity, analyze_inference, evaluate_validation, contextual_analysis, manuscript_figures, llm_handoff, openai_annotation)

STAGES = ("configuration", "fetch", "features", "statistics", "core_sensitivity", "inference", "figures", "validation", "context")
STATS_FILES = (
    "yearly_metrics.csv", "field_yearly_metrics.csv", "template_yearly_rates.csv",
    "opening_diversity.csv", "paired_opening_diversity.csv", "opening_frequency.csv",
    "marker_yearly_rates.csv", "marker_log_odds.csv", "template_log_odds.csv",
    "classification_coverage.csv", "its_results.csv", "auto_breakpoints.csv",
    "auto_breakpoints_summary.csv", "analysis_manifest.json",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def build_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="config.yaml")
    parser.add_argument("--mode",choices=["auto","reuse","fetch"],default="auto")
    parser.add_argument("--force-overwrite",action="store_true",
                        help="Clear matching sampling checkpoints and re-fetch; cannot be used with reuse.")
    parser.add_argument("--data-path",default=None)
    parser.add_argument("--output-dir",default=None)
    parser.add_argument("--figures-dir",default=None)
    parser.add_argument("--log-file",default=None)
    parser.add_argument("--fetch-only",action="store_true",help="Collect or verify the raw corpus, then stop.")
    parser.add_argument("--skip-plots",action="store_true")
    validation=parser.add_mutually_exclusive_group()
    validation.add_argument("--build-validation",action="store_true")
    validation.add_argument("--skip-validation",action="store_true")
    llm=parser.add_mutually_exclusive_group()
    llm.add_argument("--llm-api",action="store_true",help="Enable paid OpenAI annotation if no valid response exists.")
    llm.add_argument("--no-llm-api",action="store_true",help="Disable paid LLM annotation even when enabled in configuration.")
    parser.add_argument("--validation-per-stratum",type=int,default=None)
    parser.add_argument("--validation-seed",type=int,default=None)
    parser.add_argument("--validation-out",default=None)
    parser.add_argument("--overwrite-validation",action="store_true",
                        help="Explicitly allow replacement of an already annotated validation CSV.")
    parser.add_argument("--dry-run",action="store_true",help="Validate configuration and print the plan without API calls or file writes.")
    return parser


def _absolute(path,base):
    p=Path(path).expanduser()
    return str((p if p.is_absolute() else Path(base)/p).resolve())


def load_config(path,args=None):
    path=Path(path).expanduser().resolve()
    with path.open(encoding="utf-8") as stream:
        cfg=yaml.safe_load(stream)
    if not isinstance(cfg,dict) or not isinstance(cfg.get("study"),dict):
        raise ValueError("Invalid research configuration.")
    cfg=copy.deepcopy(cfg)
    cfg["_config_source"]=str(path)
    study=cfg["study"];base=path.parent
    for key in ("data_path","output_dir","field_lookup_path","figures_dir"):
        if study.get(key):
            study[key]=_absolute(study[key],base)
    for section, keys in (("context",("source_dir",)),):
        for key in keys:
            if cfg.get(section,{}).get(key): cfg[section][key]=_absolute(cfg[section][key],base)
    study.setdefault("output_dir",_absolute("outputs",base))
    if args is not None:
        if args.data_path:
            study["data_path"]=_absolute(args.data_path,Path.cwd())
            p=Path(study["data_path"])
            stem=p.name.removesuffix(".gz").removesuffix(".csv").removesuffix(".parquet")
            if study.get("field_lookup_path"):
                study["field_lookup_path"]=str(p.parent/(stem+"_field_lookup.csv.gz"))
        if args.output_dir:
            study["output_dir"]=_absolute(args.output_dir,Path.cwd())
            study["figures_dir"]=str(Path(study["output_dir"])/"figures")
        if args.figures_dir:
            study["figures_dir"]=_absolute(args.figures_dir,Path.cwd())
        if args.build_validation:cfg["validation"]["enabled"]=True
        if args.skip_validation:cfg["validation"]["enabled"]=False
        if args.llm_api:cfg["validation"].setdefault("openai",{})["enabled"]=True
        if args.no_llm_api:cfg["validation"].setdefault("openai",{})["enabled"]=False
        if args.llm_api and args.skip_validation:
            raise ValueError("--llm-api cannot be combined with --skip-validation.")
        if args.validation_per_stratum is not None:cfg["validation"]["per_stratum"]=args.validation_per_stratum
        if args.validation_seed is not None:cfg["validation"]["seed"]=args.validation_seed
    study.setdefault("figures_dir",str(Path(study["output_dir"])/"figures"))
    return cfg


def validate_config(cfg):
    openai_annotation.settings(cfg)
    years,target=fetch_openalex.validate_config(cfg)
    extract_features.validate_features(cfg)
    study=cfg["study"];analysis=cfg["analysis"];bp=cfg["breakpoints"];val=cfg["validation"];plot=cfg["plotting"]
    if study["intervention_year"] not in years:
        raise ValueError("The fixed cutoff must be in the study years.")
    if not set(study.get("placebo_years",[])).issubset(years):
        raise ValueError("Placebo years must be in the study years.")
    if not set(study.get("sensitivity_exclude_years",[])).issubset(years):
        raise ValueError("Sensitivity years must belong to the study.")
    if set(study.get("sensitivity_exclude_years",[]))==set(years):
        raise ValueError("Sensitivity analysis cannot remove all years.")
    if analysis["primary_cutoff"]!="fixed":
        raise ValueError("Primary cutoff must be prespecified.")
    if set(analysis["diversity_metrics"])!=set(analyze_stats.METRICS) or set(analysis["rate_denominators"])!={"all_titles","colon_titles"}:
        raise ValueError("Invalid diversity metrics or rate denominators.")
    rare=analysis["rarefaction"]
    if rare["sample_size_rule"]!="minimum_eligible_cell":
        raise ValueError("Only equal eligible sample-size rarefaction is supported.")
    for value in (rare["replicates"],analysis["min_field_year_n"],analysis["min_ngram_total_count"],
                  bp["min_field_total_n"],val["per_stratum"],plot["top_markers_limit"],plot["top_openings_limit"]):
        if type(value) is not int or value<1:
            raise ValueError("Sampling, reporting and plotting thresholds must be positive integers.")
    for value in (rare["seed"],val["seed"]):
        if type(value) is not int or value<0:
            raise ValueError("Seeds must be nonnegative integers.")
    if bp["min_pre"]<2 or bp["min_post"]<2 or bp["min_total_years"]<5 or bp["selection_criterion"] not in ("sse","bic","r2"):
        raise ValueError("Invalid segmented-model constraints.")
    if val["blind"] is not True:
        raise ValueError("Manual validation must be blinded.")
    if int(plot["dpi"])<50:
        raise ValueError("Plotting DPI must be at least 50.")
    inference=cfg.get("inference",{})
    if type(inference.get("replicates",2000)) is not int or inference.get("replicates",2000)<200:
        raise ValueError("At least 200 bootstrap replicates required.")
    if type(inference.get("seed",42)) is not int or inference.get("seed",42)<0:
        raise ValueError("Invalid inference seed.")
    return years,target


def _safe_config(cfg):
    result=copy.deepcopy(cfg)
    result["openalex"]["api_key"]=""
    result["openalex"]["mailto"]=""
    result.pop("_config_source",None)
    return result


def _runtime():
    packages={}
    for name in ("numpy","pandas","matplotlib","PyYAML","Pillow"):
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]="not installed"
    return {"python":platform.python_version(),"packages":packages}


def _safe_error(exc,cfg):
    text=f"{type(exc).__name__}: {exc}"
    oa=cfg.get("openalex",{})
    for secret in (oa.get("api_key"),os.environ.get(oa.get("api_key_env") or "OPENALEX_API_KEY"),oa.get("mailto"),os.environ.get("OPENAI_API_KEY")):
        if secret:text=text.replace(str(secret),"[redacted]")
    return text


def setup_logger(path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    logger=logging.getLogger("title_analysis.pipeline")
    logger.setLevel(logging.INFO);logger.propagate=False
    for handler in list(logger.handlers):
        logger.removeHandler(handler);handler.close()
    fmt=logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")
    console=logging.StreamHandler(sys.stdout);console.setFormatter(fmt)
    file=logging.FileHandler(path,mode="a",encoding="utf-8");file.setFormatter(fmt)
    logger.addHandler(console);logger.addHandler(file)
    return logger


def _validation_path(cfg,path=None):
    return Path(path or Path(cfg["study"]["output_dir"])/"validation_sample.csv").resolve()


def _protect_annotations(path,overwrite=False):
    if path.suffix.lower()!=".csv":
        raise ValueError("Validation output must be a .csv file.")
    if not path.exists() or overwrite:return
    old=pd.read_csv(path,keep_default_na=False,dtype=str)
    if not set(build_validation_sample.BLIND_COLUMNS).issubset(old.columns):
        raise ValueError(f"Existing validation destination is not a recognized blind sample: {path}. Use a different --validation-out.")
    manual=[c for c in old.columns if c.startswith("manual_")]
    if any(old[c].astype(str).str.strip().ne("").any() for c in manual):
        raise ValueError(f"Annotated validation file already exists: {path}. Preserve it with --skip-validation or use --validation-out for a new file; overwrite only with --overwrite-validation.")


def _check_path_conflicts(cfg,validation_path,log_path):
    study=cfg["study"];out=Path(study["output_dir"])
    dirs=[out,Path(study["figures_dir"])]
    for d in dirs:
        if d.exists() and not d.is_dir():raise ValueError(f"Output directory is a file: {d}")
    # Protect input data, configuration snapshots, analysis files and annotation artifacts.
    paths=[Path(study["data_path"]),fetch_openalex.manifest_path(study["data_path"]),
           out/"titles_featured.csv.gz",out/"pipeline_manifest.json",out/"run_config.yaml",Path(log_path)]
    if study.get("field_lookup_path"):paths.append(Path(study["field_lookup_path"]))
    if cfg.get("_config_source"):paths.append(Path(cfg["_config_source"]))
    paths.extend(out/name for name in STATS_FILES)
    if cfg["validation"]["enabled"]:
        paths.extend([validation_path,validation_path.with_name(validation_path.stem+"_audit_key.csv.gz"),
                      validation_path.with_name("validation_sampling_summary.csv"),
                      validation_path.with_name("validation_codebook.md"),
                      validation_path.with_name("validation_sampling_manifest.json")])
    resolved=[p.resolve() for p in paths]
    if len(resolved)!=len(set(resolved)) or any(p in resolved for p in map(Path.resolve,dirs)):
        raise ValueError("Input/output paths collide. Use distinct file and directory destinations.")


def plan(cfg,mode="auto",fetch_only=False,skip_plots=False,validation_out=None):
    years,target=validate_config(cfg)
    return {"study":cfg["study"]["name"],"years":years,"cohort":"all_en",
            "target_per_year":target,"target_total":target*len(years),
            "sampling":"seeded_random","seed":cfg["openalex"]["sampling_seed"],
            "fixed_cutoff":cfg["study"]["intervention_year"],"mode":mode,
            "fetch_only":bool(fetch_only),"stages":list(STAGES),"bootstrap_replicates":cfg.get("inference",{}).get("replicates",2000),"figures":not(fetch_only or skip_plots),
            "validation":bool(cfg["validation"]["enabled"] and not fetch_only),
            "llm_api_enabled":bool(openai_annotation.settings(cfg)["enabled"] and cfg["validation"]["enabled"] and not fetch_only),
            "llm_api_model":openai_annotation.settings(cfg)["model"],
            "llm_api_max_requests":openai_annotation.settings(cfg)["max_requests"],
            "corpus_path":cfg["study"]["data_path"],"output_dir":cfg["study"]["output_dir"],
            "figures_dir":cfg["study"]["figures_dir"],
            "validation_out":str(_validation_path(cfg,validation_out))}


def _artifact(path):
    path=Path(path)
    if not path.is_file() or path.stat().st_size==0:
        raise RuntimeError(f"Required output missing or empty: {path}")
    return {"path":str(path.resolve()),"size_bytes":path.stat().st_size,
            "sha256":fetch_openalex.file_hash(path)}


def _stats_artifacts(out_dir,cfg,expected_n=None):
    out=Path(out_dir)
    paths=[out/name for name in STATS_FILES]
    if expected_n is not None:
        annual=pd.read_csv(out/"yearly_metrics.csv")
        if int(annual["n"].sum())!=expected_n:
            raise RuntimeError("Annual statistics do not account for all retained titles.")
    omit=cfg["study"].get("sensitivity_exclude_years",[])
    if omit:
        folder=out/"sensitivity"/("exclude_"+"_".join(map(str,sorted(omit))))
        paths.extend(folder/name for name in STATS_FILES)
        sensitivity=pd.read_csv(folder/"yearly_metrics.csv")
        if set(sensitivity.year).intersection(omit):
            raise RuntimeError("Sensitivity results contain an excluded year.")
    return [_artifact(p) for p in paths]


def _figure_artifacts(figures_dir,cfg):
    roots=[Path(figures_dir)]
    omit=cfg["study"].get("sensitivity_exclude_years",[])
    if omit:
        roots.append(roots[0]/"sensitivity"/("exclude_"+"_".join(map(str,sorted(omit)))))
    artifacts=[]
    for root in roots:
        manifest=root/"figure_manifest.json"
        data=fetch_openalex.read_json(manifest)
        files=[x["file"] for x in data["files"]]
        if "fig_trends.png" not in files or "fig_trends.pdf" not in files:
            raise RuntimeError("Figure overview was not produced.")
        if cfg["plotting"].get("save_colon_trend",True) and "fig_colon_trend.png" not in files:
            raise RuntimeError("Requested colon trend was not produced.")
        if len(files)!=len(set(files)) or any(Path(n).name!=n for n in files):
            raise RuntimeError("Invalid figure manifest.")
        artifacts.extend([_artifact(manifest),*[_artifact(root/n) for n in files]])
    return artifacts


def execute(cfg,mode="auto",force_overwrite=False,fetch_only=False,skip_plots=False,
            validation_out=None,log_file=None,overwrite_validation=False,logger=None):
    """Execute stages in order, recording success/failure and artifact checksums."""
    validate_config(cfg)
    if mode not in {"auto","reuse","fetch"} or (mode=="reuse" and force_overwrite):
        raise ValueError("Invalid fetch mode or force-overwrite combination.")
    out=Path(cfg["study"]["output_dir"])
    validation_path=_validation_path(cfg,validation_out)
    log_path=Path(log_file or out/"pipeline.log")
    _check_path_conflicts(cfg,validation_path,log_path)
    if not fetch_only and cfg["validation"]["enabled"]:
        _protect_annotations(validation_path,overwrite_validation)
    out.mkdir(parents=True,exist_ok=True)
    owns_logger=logger is None
    logger=logger or setup_logger(log_path)
    manifest_path=out/"pipeline_manifest.json"
    manifest={"study":cfg["study"]["name"],"started_at_utc":utc_now(),"status":"running",
              "run_type":"fetch_only" if fetch_only else "analysis",
              "plan":plan(cfg,mode,fetch_only,skip_plots,validation_path),
              "runtime":_runtime(),"stages":{name:{"status":"pending"} for name in STAGES},
              "artifacts":[],"notes":["No AI authorship inference; configured cutoff is descriptive."]}
    active=None;timer=time.monotonic()

    def checkpoint():fetch_openalex.write_json(manifest_path,manifest)
    def begin(stage):
        nonlocal active
        active=stage
        manifest["stages"][stage]={"status":"running","started_at_utc":utc_now()}
        checkpoint();logger.info("Stage %d/%d: %s",STAGES.index(stage)+1,len(STAGES),stage)
        return time.monotonic()
    def end(stage,start,artifacts=()):
        nonlocal active
        manifest["stages"][stage].update(status="completed",elapsed_seconds=round(time.monotonic()-start,3))
        manifest["artifacts"].extend({"stage":stage,**a} for a in artifacts)
        active=None;checkpoint()
    def skip(stage,reason):
        manifest["stages"][stage]={"status":"skipped","reason":reason}
        logger.info("Skipping %s: %s",stage,reason);checkpoint()

    try:
        checkpoint()
        t=begin("configuration")
        cfg_path=out/"run_config.yaml"
        fetch_openalex.atomic_write(cfg_path,lambda p:p.write_text(yaml.safe_dump(_safe_config(cfg),sort_keys=False),encoding="utf-8"))
        end("configuration",t,[_artifact(cfg_path)])
        t=begin("fetch")
        corpus=fetch_openalex.run(cfg,mode,force_overwrite,logger)
        target=Path(cfg["study"]["data_path"])
        fetched=[_artifact(target),_artifact(fetch_openalex.manifest_path(target))]
        if cfg["study"].get("field_lookup_path"):fetched.append(_artifact(cfg["study"]["field_lookup_path"]))
        manifest["retained_titles"]=len(corpus)
        manifest["annual_counts"]={str(k):int(v) for k,v in corpus.groupby("year").size().items()}
        end("fetch",t,fetched)
        if fetch_only:
            for name in STAGES[2:]:skip(name,"fetch-only requested")
        else:
            t=begin("features")
            work,markers,names=extract_features.run(corpus,cfg,logger)
            if len(work)!=len(corpus) or not work["id"].equals(corpus["id"]):
                raise RuntimeError("Feature extraction changed the corpus membership or order.")
            feature_path=out/"titles_featured.csv.gz"
            fetch_openalex.save_dataset(work,feature_path,logger)
            manifest["feature_columns"]=len(work.columns)-len(corpus.columns)
            end("features",t,[_artifact(feature_path)])
            t=begin("statistics")
            analyze_stats.run(work,markers,names,cfg,out,logger)
            end("statistics",t,_stats_artifacts(out,cfg,len(work)))
            t=begin("core_sensitivity")
            core_meta=analyze_core_sensitivity.run(corpus,cfg,logger)
            core_root=out/"sensitivity"/"core_only"
            end("core_sensitivity",t,_stats_artifacts(core_root,cfg,core_meta["core_n"])+
                [_artifact(core_root/"corpus_selection_audit.csv"),_artifact(core_root/"core_sensitivity_manifest.json")])
            t=begin("inference")
            analyze_inference.run(corpus,work,markers,names,cfg,logger)
            end("inference",t,[_artifact(p) for p in sorted((out/"inference").iterdir()) if p.is_file()])
            if skip_plots:skip("figures","skip-plots requested")
            else:
                t=begin("figures")
                plot_results.run(cfg=cfg,stats_dir=out,out_dir=cfg["study"]["figures_dir"],logger=logger)
                core_fig=Path(cfg["study"]["figures_dir"])/"core_only"
                plot_results.run(cfg=cfg,stats_dir=core_root,out_dir=core_fig,logger=logger)
                paper_fig=manuscript_figures.run(cfg,out,logger)
                end("figures",t,_figure_artifacts(cfg["study"]["figures_dir"],cfg)+_figure_artifacts(core_fig,cfg)+
                    [_artifact(p) for p in sorted(paper_fig.iterdir()) if p.is_file()])
            if cfg["validation"]["enabled"]:
                t=begin("validation")
                # The preflight guard is repeated at write time.
                _protect_annotations(validation_path,overwrite_validation)
                blind,audit,_=build_validation_sample.run(work,cfg,validation_path,logger)
                manifest["validation_sample_n"]=len(blind)
                paths=[validation_path,validation_path.with_name(validation_path.stem+"_audit_key.csv.gz"),
                       validation_path.with_name("validation_sampling_summary.csv"),
                       validation_path.with_name("validation_codebook.md"),
                       validation_path.with_name("validation_sampling_manifest.json")]
                request_files=llm_handoff.export_request(blind,validation_path,cfg,out)
                paths.extend(request_files)
                paths.extend(openai_annotation.run(blind,cfg,out,logger))
                evaluation_dir=out/"validation_evaluation"
                manifest["validation_evaluation"]=evaluate_validation.run(blind,audit,cfg,evaluation_dir,handoff_root=out)
                logger.info("Validation evaluation: %s",manifest["validation_evaluation"]["status"])
                if manifest["validation_evaluation"]["status"]=="invalid_annotations":
                    logger.warning("Returned LLM files rejected: %s",manifest["validation_evaluation"].get("reason"))

                end("validation",t,[_artifact(p) for p in paths]+[_artifact(p) for p in sorted(evaluation_dir.iterdir()) if p.is_file()])
            else:skip("validation","disabled in configuration or CLI")
            t=begin("context")
            context_dir=contextual_analysis.run(cfg,out)
            end("context",t,[_artifact(p) for p in sorted(context_dir.iterdir()) if p.is_file()])
        manifest["status"]="completed"
        manifest["finished_at_utc"]=utc_now()
        manifest["elapsed_seconds"]=round(time.monotonic()-timer,3)
        checkpoint();logger.info("Pipeline completed. Manifest: %s",manifest_path)
        return manifest
    except (Exception,KeyboardInterrupt) as exc:
        message=_safe_error(exc,cfg)
        if active:manifest["stages"][active].update(status="failed",error=message)
        manifest.update(status="failed",error=message,finished_at_utc=utc_now(),
                        elapsed_seconds=round(time.monotonic()-timer,3))
        checkpoint();logger.error("Pipeline failed: %s",message)
        raise
    finally:
        if owns_logger:
            for handler in list(logger.handlers):
                logger.removeHandler(handler);handler.close()


def main(argv=None):
    import json
    parser=build_parser();args=parser.parse_args(argv)
    cfg={}
    try:
        cfg=load_config(args.config,args)
        if args.mode=="reuse" and args.force_overwrite:
            raise ValueError("--force-overwrite cannot be combined with --mode reuse.")
        validation_out=_absolute(args.validation_out,Path.cwd()) if args.validation_out else None
        log_file=_absolute(args.log_file,Path.cwd()) if args.log_file else None
        if args.dry_run:
            result=plan(cfg,args.mode,args.fetch_only,args.skip_plots,validation_out)
            _check_path_conflicts(cfg,_validation_path(cfg,validation_out),log_file or Path(cfg["study"]["output_dir"])/"pipeline.log")
            print(json.dumps(result,indent=2));return 0
        execute(cfg,args.mode,args.force_overwrite,args.fetch_only,args.skip_plots,
                validation_out,log_file,args.overwrite_validation)
        return 0
    except KeyboardInterrupt:
        print("Interrupted; completed data checkpoints can be resumed.",file=sys.stderr);return 130
    except Exception as exc:
        print(_safe_error(exc,cfg),file=sys.stderr);return 1


if __name__=="__main__":
    sys.exit(main())
