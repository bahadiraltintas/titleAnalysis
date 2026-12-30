# Title Analysis — reusable end-to-end research pipeline

A configurable pipeline for analyzing structural and lexical change in scholarly article titles sampled from OpenAlex. It examines all eligible titles independently of presumed AI authorship. Its reference cutoff is descriptive, not a causal intervention.

This is a **clean reusable source package**: no previous article corpus, cached OpenAlex pages, feature table, research results, prior LLM judgments or prior sampling audit key are included. All research outputs are generated from the user's own dataset. Optional documentary context sources are separate from title-analysis data.

## Quick start (Linux/macOS)

1. Configure the research in `config.yaml`: study years, sample size per year, sampling seed, cutoff, placebo and sensitivity-exclusion years. The included example studies English-labeled articles across all disciplines in 2018–2026, with 10,000 randomly selected records per year. Select a different research window if required. Keep the cutoff, placebo and exclusion years within the chosen window, and retain sufficient years for the exploratory models.

2. Install Python 3.10+ dependencies (OpenAI SDK is optional only if not using automated annotation):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-llm.txt
```

3. Enter your own credentials in the environment. Never share keys or add them to config files:

```bash
read -rsp "OpenAlex API key: " OPENALEX_API_KEY
export OPENALEX_API_KEY
echo
read -rsp "OpenAI API key: " OPENAI_API_KEY
export OPENAI_API_KEY
echo
```

4. Validate configuration with no network calls, then execute the whole study:

```bash
python pipeline.py --mode auto --llm-api --dry-run
python pipeline.py --mode auto --llm-api
```

In a clean package, auto starts by fetching a fresh sample from OpenAlex. The pipeline creates `data/titles.csv.gz` and its own manifest including query and sample checksums, and then runs all configured analyses, figures and new LLM annotation automatically. OpenAI calling is paid and explicitly enabled by `--llm-api`; alternatively set `validation.openai.enabled: true` for subsequent ordinary runs. Without this option, deterministic validation runs and contextual annotation awaits a manually supplied response. `--no-llm-api` disables paid calls regardless of config.

## Resuming and new experiments

- `--mode auto`: fetch if no verified corpus exists; otherwise use the verified corpus. If the configuration and existing corpus disagree, the pipeline stops instead of silently reusing an incompatible sample.
- `--mode reuse`: use data previously fetched by the researcher (requires its own corpus manifest), without querying OpenAlex. Add `--llm-api` if contextual annotations are not yet present.
- To collect a genuinely new, independent corpus, use a new clean folder or configure a distinct data path and output directory. `--mode fetch --force-overwrite` clears matching checkpoints and replaces the selected corpus; explicitly preserve prior artifacts first. Different live retrievals can vary even with a fixed sampling seed.
- Changing the model, prompt, sampling plan or analysis settings warrants a separate output directory to avoid mixing runs.

## One command, all nine stages

1. Configuration and credential-free snapshot.
2. OpenAlex seeded random fetch/reuse, ID validation and primary classification lookup.
3. Feature extraction (first literal ASCII colon, pre/post segments, configured templates, opening n-grams).
4. Statistics overall/by discipline, rarefaction, paired analysis, fixed/placebo/breakpoint models, configured year-exclusion sensitivity.
5. Core-only sensitivity, including configured year exclusion.
6. Conditional bootstrap, collision probability, diagnostic screen, domain and field standardization, all/core and year-excluded contrasts, descriptive known-domain restriction.
7. Diagnostic and publication figures, including five PNGs under `outputs/figures/manuscript/`.
8. Blinded stratified validation, deterministic checks, and new contextual assessment with weighted/unweighted agreement and subtitle bounds if API or manual response is available.
9. Calculate annual title context exclusively from current data. Optionally attach documentary LLM background sources. No interpolated adoption estimates or causal inference.

The run manifest records the stages, runtime, input/output checksums, and validation status. Keep the newly fetched corpus, its manifest and new annotations if you wish to reproduce this new experiment later.

## Automated blinded OpenAI annotation

The configurable default model is `gpt-6.2-sol` using Responses API Structured Outputs. Change `validation.openai.model` and supported reasoning parameters in config if needed. Only anonymous ID/title pairs are sent. No year, discipline, sampling weights, predicted labels or audit key are transmitted. The local pipeline builds the CSV plus JSON annotation manifest and stores exact prompts, response schema, raw response checkpoints, server model IDs, response IDs, token usage and hashes. Valid matching completed responses are reused without new charges. Invalid or incomplete responses are rejected.

The default limits are 12 titles per request, 1,000 total rows, 100 new requests per invocation, and 4,096 output tokens per request. The number of annotation records depends on the new corpus and stratification. API errors/refusals stop the stage without fabricating results, and successful checkpoints are reused. These are request-volume bounds, not an exact financial cap; manage your project budget separately. API accessibility and billing depend on your account.

Manual file-based assessment is also supported. Upload the generated `outputs/llm_validation_request/annotation_prompt.md` and `validation_sample.csv` to a file-capable LLM or provide them to an annotator; place returned `llm_validation_annotations.csv` and `llm_annotation_manifest.json` under `outputs/llm_validation_response/`; rerun the pipeline using `--mode reuse`. See `llm_validation/README.md`. Never share the audit key or allocation table. A new sample cannot receive labels from a previous experiment.

Official API documentation: [quickstart](https://developers.openai.com/api/docs/quickstart), [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs).

## Optional documentary context

`resources/llm_context/` contains dated, selective external sources about LLM milestones, global usage snapshots and literature. This is an independently replaceable background inventory, not prior research results, not individual researcher adoption data, and not updated automatically. Review source dates and relevance, update the sources or set `context.source_dir` to another directory or an empty value. The annual title-context table is always calculated from the current research corpus.

## Output directory

- `data/`: new corpus, query manifest, classification lookup, cached pages.
- `outputs/`: featured titles, annual/discipline metrics, frequencies, diversity, ITS and breakpoints.
- `outputs/sensitivity/exclude_<years>/` and `outputs/sensitivity/core_only/`: configured robustness analyses.
- `outputs/inference/`: annual estimates, period contrasts, weights, known-domain results.
- `outputs/figures/manuscript/`: five publication PNGs.
- `outputs/llm_validation_request/`: current blinded sample and rendered prompt.
- `outputs/llm_validation_response/`: newly produced annotations and provenance.
- `outputs/llm_api_cache/`: successful API batch checkpoints and effective API prompt.
- `outputs/validation_evaluation/`: current deterministic checks and contextual agreement/bounds when available.
- `outputs/llm_context/`: current annual title context plus optional documentary sources.
- `outputs/pipeline_manifest.json`, `run_config.yaml`, `pipeline.log`: execution/provenance.

## Software tests and scientific limits

```bash
python -m unittest discover -s tests -v
```

The tests use invented title fixtures and simulated API responses only. No research data or real annotations are necessary to run them. Contextual LLM-assisted agreement is not independent human ground truth. Bootstrap intervals are conditional and do not capture database coverage changes or all forms of temporal variation. No authorship detector or causal claim is made.
