# Source and adaptations

Extraction date: 2026-12-08.

- Source: [githajae/SemBench-CADENZA](https://github.com/githajae/SemBench-CADENZA), commit `b6bd4375f63bef405772658c16cf2d975ab31a28`. The source repository was access-restricted at extraction time.
- Upstream benchmark: [SemBench/SemBench](https://github.com/SemBench/SemBench), described as “Benchmarking Semantic Query Processing Engines”. Its README offers **MIT OR Apache-2.0**, at the recipient's option. This distribution uses the MIT option and preserves `Copyright (c) 2025 SemBench Team` and the full permission notice in `licenses/SemBench-MIT.txt`. The Apache-2.0 text is also retained for reference.
- Per-file original paths and SHA-256 hashes are recorded in `source_manifest.json`. Query bodies are retained; imports and framework-specific context/setup are adapted as below.

## Mapping

| Extracted files | Source paths |
|---|---|
| `queries/{movie,animals,mmqa}.py` | `src/scenario/<scenario>/runner/cadenza_runner/cadenza_runner.py` |
| `queries/cars/q1.py` … `q10.py` | `files/cars/query/cadenza/Q1.py` … `Q10.py` |
| `queries/ecomm/q1.py` … `q14.py` | `files/ecomm/queries/dialects/cadenza/q1.py` … `q14.py` |
| `queries/ecomm/{common,operator_seeds}.py` | `src/scenario/ecomm/runner/cadenza_runner/` |
| `queries/mmqa_seeds.py` | `src/scenario/mmqa/runner/cadenza_runner/operator_seeds.py` |
| `specs/ecomm/q*.toml` | `files/ecomm/queries/q*.toml` |
| `specs/mmqa/q{2a,2b,7}.json` | `files/mmqa/query/natural_language/` |

## Adaptations

- Replaced the three scenario classes' heavyweight generic runner inheritance/initialization with `QueryContext`. Removed `sys.path` manipulation. Changed imports to this package's relative imports.
- Kept query prompts, projections, limits, operator ordering, seeds, and per-query config/keyword overrides. Movie policy/ranking select the source defaults (`approximate` / `map`). The small empty-result fallback preserves the generic source runner's schemas.
- Redirected seed-specification paths to the bundled `specs/` directory. The query runner validates catalog IDs and prepared data directories, and restores the two fields modified by scenario methods.
- Escaped apostrophes in DuckDB data-directory string literals and ensured the seed helper closes its connection on errors. Query SQL and seed selection are unchanged.
- Added an offline catalog CLI and tests. No engine, model, optimizer, or dependency declaration changes. No dataset download, baseline runner, evaluator, or reported results are included.

## Publication review (2026-12-08)

The source fork had no root LICENSE at the extracted revision. For this extraction, upstream material is distributed using its existing MIT option, with its notice retained; it is not automatically relicensed by CADENZA. The CADENZA-specific additions were checked against the source's Git author history (Jaehyun Ha / JaehyunHa) and are published at Jaehyun Ha's express request for this release. New integration code follows CADENZA's declared MIT terms (`pyproject.toml`). See `NOTICE` for attribution and scope. No upstream NOTICE file was present in the reviewed upstream root.

Representative fork author records: `5c1196dcdbd833ad64fffaf76cc0febd1bc1b548` (e-commerce seeds), `ccbda35029f9b64cfc8810b7bf24818f93b78235` (Movie/Animals updates), `8eedfc2f2c95a7361b47556c65b574ba299a12ae` (MMQA), and `3b372ee7ecb123df6aa0ee9f98bd813f1d31c9f8` (Cars).

Runtime access is also separate: some queries still need the source LOTUS fork and prepared assets. This is not a self-contained artifact claiming the source environment or paper's measured results are publicly reproducible.
