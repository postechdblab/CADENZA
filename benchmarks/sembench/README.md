# SemBench queries for CADENZA

CADENZA-only query code extracted from SemBench-CADENZA: **55 queries across five scenarios**. This directory does not contain the other systems, datasets, benchmark evaluators, experiment results, or credentials. It is a query-code release, not a claim of end-to-end reproduction of the paper's measurements.

| Scenario | IDs | Count | Implementation |
|---|---|---:|---|
| Movie | 1–10 | 10 | `queries/movie.py` |
| Wildlife (`animals`) | 1–10 | 10 | `queries/animals.py` |
| MMQA | 1, 2a, 2b, 3a, 3f, 4, 5, 6a, 6b, 6c, 7 | 11 | `queries/mmqa.py` |
| E-Commerce | 1–14 | 14 | `queries/ecomm/q*.py` |
| Cars | 1–10 | 10 | `queries/cars/q*.py` |

BioDEX and the efficiency/quality variants are intentionally excluded. Source revisions and adaptations are recorded in [SOURCE.md](SOURCE.md).

## Browse without credentials

Run from the CADENZA checkout, not an unrelated working directory. The benchmark modules are source-checkout examples and are not included in the engine wheel.

```bash
python -m benchmarks.sembench --list
python -m benchmarks.sembench --list --scenario mmqa
```

Listing uses only the Python standard library; it does not import ML libraries, download data/models, or make API calls.

## Runtime and prepared data

- Use **Python 3.11 or 3.12** for these examples (the seed helpers use `tomllib`). This does not change the engine's Python requirement.
- Install/configure CADENZA and the model/tool resources as described in the [main README](../../README.md).
- The original workload requires the **SemBench LOTUS fork**, not an unverified stock `lotus-ai` installation. Movie Q1/Q2/Q5/Q6 and Cars Q3 use `.lazy...limit().execute()`; Movie self-joins also use `prefilter`. Keep that fork's compatible dependencies in an isolated environment. The fork is **not vendored here**; access to that runtime remains a prerequisite for those queries.
- Fork-specific lazy execution and join `prefilter` routing have **not been integration-tested** by this extraction. Their behavior may differ from the eager connector path. Merely importing a query or obtaining an output is not proof that its complete computation ran through CADENZA.
- E-commerce seed generation additionally requires DuckDB and a pandas parquet engine (e.g. PyArrow). These are workload dependencies, not new CADENZA core dependencies. No packages are installed automatically.
- Prepare datasets with [SemBench](https://github.com/SemBench/SemBench) and the source experiment's preparation steps. Generic upstream data alone may not include CADENZA-specific assets such as `all_car_images_small`. This extraction does not include a downloader or data generator. Dataset licensing/permissions remain separate.

Pass the prepared **`files/` directory**, not the repository root or a single CSV:

```text
/data/SemBench/files/
  movie/data/sf_<scale>/Reviews.csv
  animals/data/sf_<scale>/{image_data.csv,audio_data.csv}
  mmqa/data/sf_<scale>/{*.csv,images/}
  ecomm/data/sf_<scale>/{styles_details.parquet,image_mapping.parquet,images/}
  cars/data/sf_<scale>/{car_data_<scale>.csv,image_car_data_<scale>.csv,
                       audio_car_data_<scale>.csv,text_complaints_data_<scale>.csv}
  cars/data/all_car_images_small/
```

Use the scale factor matching your **prepared** directory; there is no automatic generation. Preserve valid image/audio paths in Animals CSVs. Cars preserves the source's paths relative to the SemBench root (the parent of `files/`). Never substitute missing media with empty inputs when evaluating quality.

## Execute one query

`execute_query` dispatches the query; it does **not** create credentials, configure models, install a connector, or calculate quality/cost/latency metrics. Configure `config` and `rm` using the main README first. Ensure the resource manager has `TextGeneration.default`, `.strong`, `.fast`, and `TextEmbedding.default` assigned to suitable registered resources. Audio queries explicitly request an audio-capable LLM registered with the alias `audio`.

Also configure `lotus.settings.lm` / `helper_lm` with compatible LOTUS LMs for the connector's fallback paths. The source used separate planning, execution, and fast models; substituting models can change results. The source runner defaults were a 50-row validation sample, logical budgets 3/2, 20 BO trials, and direct-execution threshold 300. Those defaults are not silently imposed on your configuration.

```python
from cadenza.connectors.lotus import LotusConnector
from benchmarks.sembench.runner import execute_query

# config and rm: explicitly configured CADENZA config/resource manager.
# LOTUS settings: explicitly configured fallback LMs, using your credentials.
connector = LotusConnector(cadenza_config=config, rm=rm, auto_wrap_lm=False)
try:
    connector.install()
    result = execute_query(
        "movie", "3",
        files_dir="/data/SemBench/files",
        scale_factor=1000,  # replace with an existing prepared scale
        cadenza_config=config,  # the SAME object given to the connector
    )
    print(result)
finally:
    connector.uninstall()
```

**Execution can incur API charges and download tool weights.** Run queries serially in a dedicated process; LOTUS accessors/settings are global. Use a fresh config/connector for an independent experiment. Query-local `sample_size` and `b_log` overrides are restored even on failure. The result retains the source's DataFrame or Series format.

## Seeds and evaluation caveats

These are the source queries, **not label-free variants**:

- Animals Q5/Q6/Q8/Q9 select image seed rows using `Species` metadata.
- MMQA Q2a/Q2b/Q7 select join seed pairs from benchmark gold JSON. Their validation-sample overrides are retained.
- E-commerce seed helpers derive positives from ground-truth SQL over structured metadata. The required query specifications are in `specs/ecomm/`; MMQA gold pairs are in `specs/mmqa/`. These small specifications are included, not the datasets or generated results.
- Seeds choose validation examples, and default oracle-skip behavior can also merge oracle-positive sample rows directly into results. Original per-call `oracle_skip=False` and audio `direct_exec=True` settings remain unchanged. Disclose this protocol when reporting results; do not describe it as held-out, label-free evaluation.
- E-commerce helpers retain the original disk seed cache: `.seed_cache/` next to scale directories, or the `ECOMM_SEED_CACHE_DIR` override. Use a distinct cache per dataset/version; do not reuse it after changing data. First-run seed-generation time differs from a cache hit.
- The existing connector may fall back to LOTUS after a CADENZA error. Inspect execution logs before interpreting any result as an optimized CADENZA run. This release does not modify engine routing, join prefilter forwarding, or fallback semantics.

## Offline checks

```bash
python -m unittest discover -s tests/benchmarks -v
python -m compileall -q benchmarks/sembench
```

The tests cover catalog completeness, dispatch/data paths, config restoration, seed specifications, and MMQA seed alignment. They do not run paid models or reproduce benchmark measurements. The TOML parsing test requires the workload's Python 3.11+ runtime and is version-gated on Python 3.10, which remains supported by the core engine. See [SOURCE.md](SOURCE.md) and [NOTICE](NOTICE) for provenance, retained upstream license terms, and the publication review.
