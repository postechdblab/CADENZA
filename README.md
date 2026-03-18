# Cadenza

Cadenza is a semantic DataFrame operation engine. It exposes six operations — `sem_filter`, `sem_map`, `sem_join`, `sem_extract`, `sem_agg`, and `sem_topk` — that let you express natural-language transformations over pandas DataFrames. Internally, Cadenza translates intent into optimised execution plans via LLM-guided logical planning, Bayesian-optimised physical planning, and multi-stage cascade execution using 50+ local ML models.

Cadenza runs standalone or plugs into external DataFrame systems (e.g. LOTUS) via its **connector** layer — no source modification of the host system required.

## Installation

```bash
# Core only (orchestrator, planner, engine — no ML models)
pip install cadenza

# With Azure/OpenAI adapters
pip install cadenza[adapters]

# With pre-built ML tools (50+ local models)
pip install cadenza[tools]

# Everything
pip install cadenza[all]
```

Or from source:

```bash
git clone <repo-url>
cd cadenza
pip install -e ".[dev]"
```

### Docker (Development)

The included Docker setup gives you a reproducible dev environment with all dependencies pre-installed.

```bash
# Start the dev container in the background
docker compose -f docker/docker-compose.yml up -d dev

# Open a shell (re-run anytime to get another terminal)
docker compose -f docker/docker-compose.yml exec dev bash

# Run tests inside Docker
docker compose -f docker/docker-compose.yml run --rm test

# GPU-enabled development (requires nvidia-docker)
docker compose -f docker/docker-compose.yml up -d dev-gpu
docker compose -f docker/docker-compose.yml exec dev-gpu bash

# Stop containers when done
docker compose -f docker/docker-compose.yml down
```

The `dev` and `dev-gpu` services mount the project root into `/app`, so edits on the host are immediately reflected inside the container. A named volume (`cadenza-cache`) persists pip and model caches across container restarts.

### Environment Setup

```bash
# Azure OpenAI (required for built-in adapter)
export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/"
export AZURE_OPENAI_API_VERSION="2024-12-01-preview"

# Optional: dump AFlow/DyFlow debug artifacts
export CADENZA_AFLOW_DUMP_DIR="/tmp/cadenza_aflow_dumps"
```

## Quickstart

### Standalone

```python
import pandas as pd
from cadenza.catalog import CADENZA_CATALOG
from cadenza.adapters.registry import ClientRegistry
from cadenza.adapters.azure import AzureOpenAIChatAdapter, AzureOpenAIEmbeddingAdapter
from cadenza.resource.resource_manager import ResourceManager
from cadenza.common.config import CadenzaConfig, LogicalConfig
from cadenza.orchestrator import CadenzaOrchestrator

# 1. Register your LLM and embedding adapters
registry = ClientRegistry()
registry.register_llm("gpt-4o-mini", AzureOpenAIChatAdapter(model="gpt-4o-mini", deployment="gpt-4o-mini"))
registry.register_embedding("ada-002", AzureOpenAIEmbeddingAdapter(model="text-embedding-ada-002", deployment="ada-002"))

# 2. Build the resource manager (bridges your adapters + auto-discovers local tools)
rm = ResourceManager(registry=registry, auto_discover=True)

# 3. Configure and create the orchestrator
config = CadenzaConfig(
    logical=LogicalConfig(planning_model=AzureOpenAIChatAdapter(model="gpt-4o-mini", deployment="gpt-4o-mini"))
)
orchestrator = CadenzaOrchestrator(catalog=CADENZA_CATALOG, config=config, rm=rm)

# 4. Use the API
df = pd.DataFrame({"review": ["Great product!", "Terrible, broke on day one.", "Works fine."]})

filtered_df, stats = orchestrator.sem_filter("reviews that mention a defect or complaint", df)
mapped_df, stats   = orchestrator.sem_map("classify sentiment as positive or negative", df, suffix="_sentiment")
extract_df, stats  = orchestrator.sem_extract(df, input_cols=["review"], output_cols={"sentiment": "positive/negative", "topic": None})
agg_df, stats      = orchestrator.sem_agg("Summarize all customer complaints", df, cols=["review"])
topk_df, stats     = orchestrator.sem_topk("most negative review", df, k=1, cols=["review"])
```

### With LOTUS (via Connector)

```python
from cadenza.connectors import LotusConnector

# Install the connector — LOTUS sem_ops now route through Cadenza
conn = LotusConnector()
conn.install()

# Use LOTUS normally — Cadenza optimises under the hood
import lotus
from lotus.models import LM

lotus.settings.configure(lm=LM(model="gpt-4o-mini"))

df = pd.DataFrame({"review": ["Great product!", "Terrible, broke on day one.", "Works fine."]})
filtered_df = df.sem_filter("The {review} mentions a defect or complaint")
mapped_df   = df.sem_map("Classify the sentiment of {review} as positive or negative")
extract_df  = df.sem_extract(["review"], {"sentiment": "positive/negative", "topic": None})
agg_df      = df.sem_agg("Summarize the {review} entries")
topk_df     = df.sem_topk("The {review} is most negative", K=1)

# Restore original LOTUS behaviour
conn.uninstall()
```

## API

All six operations are methods on `CadenzaOrchestrator`. Each returns `(result_df, stats_dict)`.

### `sem_filter`

Keeps rows that satisfy a natural-language condition.

```python
filtered_df, stats = orchestrator.sem_filter(
    instruction="rows where the customer is unhappy",
    df=df,
    cols=["review"],          # optional: restrict to these columns
    cadenza_config=config,    # optional: per-call config override
)
```

### `sem_map`

Adds a new column to each row based on a natural-language transformation.

```python
mapped_df, stats = orchestrator.sem_map(
    instruction="extract the product name mentioned in the review",
    df=df,
    suffix="_product",        # name of the output column
    cols=["review"],
    cadenza_config=config,
)
```

### `sem_join`

Joins two DataFrames on rows where a natural-language condition holds between them.

```python
joined_df, stats = orchestrator.sem_join(
    l1=products_df,
    l2=reviews_df,
    instruction="the review is about the product",
    left_on_map={"product_name": "product"},   # {original_col: projected_col}
    right_on_map={"review_text": "review"},
    cadenza_config=config,
)
# Overlapping column names get :left / :right suffixes automatically
```

### `sem_extract`

Extracts structured fields from each row into new columns.

```python
extract_df, stats = orchestrator.sem_extract(
    df=df,
    input_cols=["review"],
    output_cols={                       # {field_name: description_or_None}
        "sentiment": "positive/negative/neutral",
        "topic": None,
    },
    cadenza_config=config,
)
```

### `sem_agg`

Aggregates (reduces) all rows into a single summary. Supports `group_by` for per-group aggregation.

```python
agg_df, stats = orchestrator.sem_agg(
    instruction="Summarize the main customer complaints",
    df=df,
    cols=["review"],
    group_by=["category"],    # optional: one summary per group
    suffix="_summary",        # output column name (default: "_output")
    cadenza_config=config,
)
```

### `sem_topk`

Ranks rows by semantic relevance and returns the top K.

```python
topk_df, stats = orchestrator.sem_topk(
    instruction="most helpful review for a buyer",
    df=df,
    k=5,
    cols=["review"],
    cadenza_config=config,
)
```

## Architecture

```
                     User Intent (natural language)
                                │
               ┌────────────────┼────────────────┐
               ▼                ▼                ▼
        ┌────────────┐  ┌─────────────┐  ┌─────────────────┐
        │ Standalone │  │ Connectors  │  │ Baselines       │
        │ (direct)   │  │ (LOTUS ...) │  │ AFlow / DyFlow  │
        └─────┬──────┘  └──────┬──────┘  └─────────────────┘
              │                │
              └───────┬────────┘
                      ▼
           ┌──────────────────────┐
           │  CadenzaOrchestrator │
           │  6 semantic operators│
           └──────────┬──────────┘
                      │
        ┌─────────────┼─────────────┐
        ▼             ▼             ▼
 ┌────────────┐ ┌───────────┐ ┌───────────────┐
 │ Direct     │ │ Logical   │ │ Rule          │
 │ Exec       │ │ Planner   │ │ Enumerator    │
 │ (small in) │ │ Intent→DAG│ │ Candidate Plans│
 └────────────┘ └─────┬─────┘ └───────┬───────┘
                      │               │
                      └───────┬───────┘
                              ▼
                   ┌──────────────────┐
                   │ Physical Planner │
                   │ Bayesian Optim.  │
                   └────────┬─────────┘
                            ▼
                   ┌──────────────────┐
                   │ Execution Engine │
                   │ Cascade Stages   │
                   └────────┬─────────┘
                            │
          ┌─────────────────┼─────────────────┐
          ▼                 ▼                 ▼
   ┌─────────────┐  ┌──────────────┐  ┌────────────────┐
   │ Local Tools │  │ LLM Adapters │  │ Embedding      │
   │ (50+ models)│  │ (Azure, ...) │  │ Adapters       │
   └─────────────┘  └──────────────┘  └────────────────┘
```

### Pipeline Stages

| Stage | Module | Input | Output |
|---|---|---|---|
| **Logical Planning** | `planner/logical/` | Intent + table schema | Plan DAG (nodes: SCAN, MAP, FILTER, JOIN, ...) |
| **Rule Enumeration** | `planner/logical/enumerator.py` | Plan | Multiple candidate plans (decomposition, filter pushdown, sort fusion) |
| **Physical Planning** | `planner/physical/` | Candidate plans + validation data | Single optimised PhysicalPlan with tuned parameters |
| **Execution** | `execution/engine.py` | PhysicalPlan + input tables | Output DataFrame + per-node stats |

### Multi-Stage Cascade Execution

Each physical operator is a pipeline of **stages**, ordered from cheap/specialised to expensive/general:

```
Row → [EnrichmentStage] → [ScoreStage₁ (NER)] → [ScoreStage₂ (Zero-Shot)] → [AlwaysStage (LLM)]
           │                      │                        │                         │
       Always runs         Accept if score ≥ θ₁     Accept if score ≥ θ₂      Final fallback
```

- **EnrichmentStage**: Always runs on all rows (e.g., language detection before translation)
- **ScoreStage**: Cascadable; outputs quality score per row, accepts above threshold
- **BinaryStage**: Cascadable; pass/fail gate
- **AlwaysStage**: Never cascades; final fallback (typically LLM)

A data-aware **router** assigns rows to stages via percentile bucketing, and Bayesian Optimisation tunes the thresholds.

## Connectors

Connectors let Cadenza attach to external DataFrame systems. Instead of calling `CadenzaOrchestrator` directly, you install a connector and the host system's semantic operators are transparently routed through Cadenza.

### `LotusConnector`

Monkey-patches LOTUS's six DataFrame accessors (`SemFilterDataframe`, `SemMapDataframe`, `SemJoinDataframe`, `SemExtractDataFrame`, `SemAggDataframe`, `SemTopKDataframe`) so that `df.sem_filter(...)`, `df.sem_map(...)`, `df.sem_join(...)`, `df.sem_extract(...)`, `df.sem_agg(...)`, and `df.sem_topk(...)` route through `CadenzaOrchestrator`.

```python
from cadenza.connectors import LotusConnector

conn = LotusConnector(
    cadenza_config=config,   # optional: custom CadenzaConfig
    auto_wrap_lm=True,       # auto-wrap lotus.settings.lm as LLMAdapter
)
conn.install()

# LOTUS code works unchanged — Cadenza intercepts and optimises
df.sem_filter("The {text} is positive")
df.sem_map("Summarise {text}", suffix="_summary")
df1.sem_join(df2, "the {article} belongs to {category}")
df.sem_extract(["text"], {"sentiment": "pos/neg"})
df.sem_agg("Summarize {text}")
df.sem_topk("Best {text}", K=3)

conn.uninstall()   # restores original LOTUS behaviour
```

**How it works:**

1. `install()` saves the original `__call__` methods of all six LOTUS DataFrame accessor classes and replaces them with wrappers.
2. Each wrapper checks `CadenzaOrchestrator.is_optimization_available()` — if the input is large enough, it delegates to Cadenza; otherwise it falls through to the original LOTUS code path. On Cadenza failure, it automatically falls back to LOTUS with a logged warning.
3. `LotusLMAdapter` bridges `lotus.models.LM` to Cadenza's `LLMAdapter` protocol by converting `Message` objects to dicts and wrapping `LMOutput` into `GenerateResult`.
4. When `auto_wrap_lm=True`, `lotus.settings.lm` is automatically wrapped and used as the planning model, oracle model, and direct-exec model.
5. `uninstall()` restores the originals.

### Writing a Custom Connector

Extend `AbstractConnector` to integrate Cadenza with any system:

```python
from cadenza.connectors.base import AbstractConnector

class SparkConnector(AbstractConnector):
    @property
    def name(self) -> str:
        return "spark"

    def is_available(self) -> bool:
        try:
            import pyspark
            return True
        except ImportError:
            return False

    def install(self) -> None:
        # patch Spark's semantic ops to route through CadenzaOrchestrator
        ...

    def uninstall(self) -> None:
        # restore original Spark behaviour
        ...
```

## Adapters

Adapters connect Cadenza to external LLM and embedding APIs. Protocol-based — no base class required.

### Built-in: Azure OpenAI

```python
from cadenza.adapters.azure import AzureOpenAIChatAdapter, AzureOpenAIEmbeddingAdapter

llm = AzureOpenAIChatAdapter(model="gpt-4o", deployment="gpt-4o")
emb = AzureOpenAIEmbeddingAdapter(model="text-embedding-ada-002", deployment="ada-002")
```

Authentication uses `DefaultAzureCredential` by default. Override endpoint and API version via `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_VERSION` environment variables.

### Custom Adapter

Implement the protocol — any object with the right methods works.

```python
from cadenza.adapters.types import GenerateResult, Usage, Message

class MyLLMAdapter:
    model = "my-model"
    max_batch_size = 16

    def generate(self, batch: list[list[Message]], **kwargs) -> GenerateResult:
        outputs = [self._call_api(msgs) for msgs in batch]
        return GenerateResult(outputs=outputs, usage=Usage(requests=len(batch)), model=self.model)

    def _call_api(self, messages: list[Message]) -> str:
        ...
```

```python
from cadenza.adapters.types import EmbedResult, Usage

class MyEmbeddingAdapter:
    model = "my-embed-model"
    max_batch_size = 64

    def embed(self, texts: list[str], **kwargs) -> EmbedResult:
        embeddings = [self._encode(t) for t in texts]
        return EmbedResult(embeddings=embeddings, usage=Usage(requests=len(texts)), model=self.model)

    def _encode(self, text: str) -> list[float]:
        ...
```

### Adapter Wrappers

Compose wrappers around any adapter for batching, caching, and retries.

```python
from cadenza.adapters.batching import BatchingLLMAdapter
from cadenza.adapters.caching import CachingLLMAdapter, InMemoryLLMCache
from cadenza.adapters.retry import RetryingLLMAdapter, RetryPolicy

llm = MyLLMAdapter()
llm = BatchingLLMAdapter(llm)                         # splits oversized batches automatically
llm = CachingLLMAdapter(llm, InMemoryLLMCache(2048))  # deduplicates identical requests
llm = RetryingLLMAdapter(llm, RetryPolicy(max_retries=3, backoff_factor=2.0))
```

## Configuration

`CadenzaConfig` groups all tuning knobs. Each sub-config is independent.

```python
from cadenza.common.config import CadenzaConfig, LogicalConfig, CommonConfig
from cadenza.planner.physical.config import PhysicalConfig

config = CadenzaConfig(
    logical=LogicalConfig(
        planning_model=my_llm,   # LLM used to translate intent -> execution plan
        b_log=3,                 # number of independent synthesis attempts
        b_ref=2,                 # max refinement rounds per attempt
    ),
    physical=PhysicalConfig(
        planning_lm=my_llm,      # LLM used for router synthesis (optional)
        bo_n_trials=5,           # Bayesian optimization trials for physical planning
        w_quality=1.0,           # BO objective weight for quality (default: 1.0)
        w_cost=0.4,              # BO objective weight for cost (default: 0.4)
        w_latency=0.3,           # BO objective weight for latency (default: 0.3)
        quality_evaluator=None,  # (result_df, gt_df) -> float; auto-set by orchestrator
    ),
    common=CommonConfig(
        oracle_model=my_llm,       # LLM used to synthesise ground-truth validation data
        direct_exec_threshold=50,  # rows <= this -> skip optimisation, call LLM directly
        direct_exec_model=my_llm,  # LLM to use for direct execution
        sample_size=100,
    ),
)
```

### Quality Evaluators

`PhysicalConfig.quality_evaluator` is the function BO uses to score each trial. **Without it, BO cannot distinguish good from bad configurations — all trials score 0.**

When using `CadenzaOrchestrator`, evaluators are auto-assigned:

| Operation | Evaluator | What it measures |
|---|---|---|
| `sem_filter` | `RetrievalF1Evaluator` | F1 between kept row IDs and ground-truth |
| `sem_filter` (no GT) | `EmptyGroundTruthPenaltyEvaluator` | Length-based heuristic (penalises extremes) |
| `sem_map` | `GenerationTokenF1Evaluator` | Token-level F1 between generated and expected text |

When using `PhysicalPlanOptimizer` directly, you **must** set `quality_evaluator` explicitly:

```python
from cadenza.evaluator.evaluators import RetrievalF1Evaluator

config = PhysicalConfig(
    bo_n_trials=20,
    quality_evaluator=RetrievalF1Evaluator(),  # REQUIRED for meaningful BO
)
```

### LLM Roles per Stage

| Config field | Stage | Purpose |
|---|---|---|
| `logical.planning_model` | Logical planner | Translates natural language intent into an operator plan |
| `physical.planning_lm` | Physical planner | Synthesises data-aware routers (optional) |
| `common.oracle_model` | Validation synthesis | Generates ground-truth samples for BO quality evaluation |
| `common.direct_exec_model` + `direct_exec_threshold` | Direct execution | Bypasses optimisation for small inputs |
| `ClientRegistry` LLMs via `ResourceManager` | Operator execution | Called at execution time by operator implementations |

## Resource Manager

`ResourceManager` manages all ML tools — both registered LLM/embedding adapters and local HuggingFace models. Local models use lazy initialisation (loaded on first call) with optional GPU round-robin allocation.

```python
from cadenza.resource.resource_manager import ResourceManager
from cadenza.resource.tasks import TextGeneration, TextEmbedding

rm = ResourceManager(registry=registry, auto_discover=True)

# Override default TaskSpec role assignments
rm.assign(TextGeneration.strong, "gpt-4o") \
  .assign(TextGeneration.default, "gpt-4o-mini") \
  .assign(TextEmbedding.default, "ada-002")

# Use a local tool directly
tool = rm.get("BertNerResource")
result_df = tool.predict_batch(pd.DataFrame({"text": ["Barack Obama was born in Hawaii."]}))
```

### Available Local Tools

<details>
<summary>Text (25 tools)</summary>

| TaskSpec | Tool | Output columns |
|---|---|---|
| `TokenClassification.NER.default` | BERT NER | `entities` |
| `TokenClassification.NER.multilingual` | WikiNeural NER | `entities` |
| `TokenClassification.NER.biomedical` | BioMedical NER | `entities` |
| `TokenClassification.NER.disease` | OpenMed Disease NER | `entities` |
| `TokenClassification.Coref.default` | SpanBERT Coref | `clusters` |
| `TokenClassification.Keyphrase.default` | Keyphrase Extraction | `keyphrases` |
| `RelationExtraction.default` | REBEL | `head`, `relation`, `tail` |
| `TextClassification.NLI.default` | NLI DeBERTa | `label`, `score` |
| `TextClassification.ZeroShot.default` | BART Zero-Shot | `label`, `score` |
| `TextClassification.Sentiment.multilingual` | Multilingual Sentiment | `label`, `score` |
| `TextClassification.Sentiment.twitter` | Twitter Sentiment | `label`, `score` |
| `TextClassification.Emotion.default` | DistilRoBERTa Emotion | `label`, `score` |
| `TextClassification.Emotion.go` | GoEmotions | `label`, `score` |
| `TextClassification.Toxic.default` | Toxic-BERT | `label`, `score` |
| `TextClassification.Sarcasm.default` | Twitter Sarcasm | `label`, `score` |
| `TextClassification.LanguageDetection.multilingual` | FastText LangDetect | `language`, `confidence` |
| `Translation.default` | NLLB Translation | `translated_text` |
| `Summarization.default` | Text Summarization | `summary` |
| `GrammarCorrection.default` | T5 Grammar Correction | `corrected_text` |
| `QuestionAnswering.extractive` | Extractive QA | `answer`, `score` |
| `TableQA.sqa` | TAPAS SQA | `answer` |
| `TableQA.wtq` | TAPAS WTQ | `answer` |
| `TextRanking.Reranking.default` | MS-MARCO MiniLM | `score` |
| `TextRanking.Reranking.multilingual` | Jina Reranker | `score` |
| `TextRanking.STS.default` | STS Cross-Encoder | `score` |

</details>

<details>
<summary>Vision (18 tools)</summary>

| TaskSpec | Tool | Output columns |
|---|---|---|
| `ImageEmbedding.clip` | CLIP Image Embedding | `embedding` |
| `ImageSimilarity.clip` | CLIP Image Similarity | `score` |
| `ImageCaptioning.default` | BLIP-2 | `caption` |
| `VisualQA.default` | BLIP-2 VQA | `answer` |
| `ObjectDetection.General.*` | YOLOv8 (nano/small/medium/large/xlarge) | `detections` |
| `ObjectDetection.Pose.*` | YOLOv8 Pose | `keypoints` |
| `ZeroShotObjectDetection.default` | Grounding DINO | `detections` |
| `ZeroShotObjectDetection.world` | YOLO-World | `detections` |
| `ImageSegmentation.default` | SAM | `masks` |
| `ImageSegmentation.semantic` | Mask2Former | `segments` |
| `ImageClassification.*` | CLIP ViT | `label`, `score` |
| `ZeroShotImageClassification.*` | CLIP / SigLIP | `label`, `score` |
| `OCR.Printed.*` | TrOCR Printed | `text` |
| `OCR.Handwritten.default` | TrOCR Handwritten | `text` |
| `OCR.Document.default` | GOT-OCR2 | `text` |
| `DepthEstimation.*` | Depth Pro | `depth_map`, `focal_length` |
| `DocumentQA.default` | LayoutLM Document QA | `answer` |
| `ImageEditing.default` | InstructPix2Pix | `image` |

</details>

<details>
<summary>Audio (7 tools)</summary>

| TaskSpec | Tool | Output columns |
|---|---|---|
| `SpeechRecognition.*` | Whisper (tiny/base/small/medium/large-v3) | `transcription` |
| `AudioClassification.default` | Audio Classification | `label`, `score` |
| `SpeechEmotion.default` | Speech Emotion Recognition | `label`, `score` |
| `FaceEmotion.default` | Face Emotion Detection | `label`, `score` |

</details>

### Embedding Tools

| TaskSpec | Tool | Dimensions |
|---|---|---|
| `TextEmbedding.default` | AllMiniLM-L6-v2 | 384 |
| `TextEmbedding.multilingual` | MiniLM Multilingual | 384 |
| `TextEmbedding.bge_m3` | BGE-M3 | 1024 |

## Catalog & Operators

The `CadenzaCatalog` defines all logical operators and their physical implementations.

### Logical Operators

28 logical operators across three modalities:

- **Text (17)**: NER, Classification, Embedding, Sentiment, Summarization, Translation, QA, Relation Extraction, Rewriting, Claim Detection, Event Extraction, Keyphrase, Language Detection, NLI, Outline, Similarity, Toxicity
- **Image (11)**: Captioning, Classification, VQA, Object Detection, Region Detection, Embedding, Similarity, OCR, Editing, Depth Estimation, Face Emotion
- **Audio (3)**: ASR, Classification, Sentiment

Each logical operator is described by a `LogicalOpSpec` with:
- **op_type**: `MAP` (1:1 rows) or `FLAT_MAP` (1:N rows)
- **modality**: `text`, `image`, or `audio`
- **bindings**: Input slot to dtype mapping
- **outputs**: Column definitions with value contracts (enum, range, format)
- **const_params**: Semantic parameters fixed at plan time

### Physical Implementations

Each logical operator maps to one or more `PhysicalImplSpec`s, each containing a `PhysicalOperator` — a multi-stage cascade pipeline with tunable parameters optimised via Bayesian Optimisation.

```python
from cadenza.catalog import CADENZA_CATALOG

# List all logical operators
for spec in CADENZA_CATALOG.logical_ops.values():
    print(f"{spec.name} ({spec.modality}, {spec.op_type})")

# Get the physical operator for execution
operator = CADENZA_CATALOG.get_operator("op_text_ner")
result_df = operator.execute(input_df, rm=resource_manager, params={...})
```

## Baselines

Two experimental baseline planners are included for comparison purposes. Both generate Python workflow functions (`def workflow(df, rm) -> pd.DataFrame`) instead of Plan DAGs.

### AFlow

MCTS-based code search, faithfully porting the [original AFlow algorithm](https://arxiv.org/abs/2410.10762):

- **Selection**: Soft mixed probability (softmax + uniform over top-k rounds)
- **Expansion**: LLM-guided single-mutation code modification with experience-based prohibition
- **Evaluation**: Multi-run validation (default 5 runs, mean score)
- **Backpropagation**: Per-parent experience memory tracking success/failure modifications
- **Convergence**: Early stopping when top-k average score stabilises

Extended with multi-objective reward: `reward = wq*quality - wc*log(1+cost) - wt*log(1+latency)`

```python
from cadenza.baselines.aflow import run_aflow_pipeline

result_df = run_aflow_pipeline(
    user_instruction="classify sentiment",
    input_cols=["text"],
    output_cols=["sentiment"],
    df=df,
    config=config,
    resource_manager=rm,
)
```

### DyFlow

LLM-guided iterative stage design, porting the [original DyFlow algorithm](https://github.com/wyf23187/DyFlow):

- **Designer-Executor pattern**: LLM designs execution stages, executor runs them
- **8 operator types**: DECOMPOSE_PROBLEM, GENERATE_PLAN, GENERATE_ANSWER, REFINE_ANSWER, REVIEW_SOLUTION, SELF_CONSISTENCY_ENSEMBLE, TEST_CODE, ORGANIZE_SOLUTION
- **State management**: Dot-path data access, incremental stage summarisation
- **Hill-climbing**: Strict reward improvement enforcement

```python
from cadenza.baselines.dyflow import run_dyflow_pipeline

result_df = run_dyflow_pipeline(
    user_instruction="classify sentiment",
    input_cols=["text"],
    output_cols=["sentiment"],
    df=df,
    config=config,
    resource_manager=rm,
)
```

## Cost Tracking

```python
with rm.track_cost(include_local=True, gpu_hourly_rate=0.71) as tracker:
    filtered_df, _ = orchestrator.sem_filter("unhappy customers", df)

profile = tracker.profile()
print(f"API cost: ${profile.api_cost_usd:.4f}")
print(f"Total:    ${profile.total_cost_usd:.4f}")
print(f"Elapsed:  {profile.wall_clock_seconds:.2f}s")
```

## Testing

```bash
# Run all fast tests (no model downloads)
pytest tests/ -x -q

# Run integration tests (downloads HuggingFace models, slow)
pytest tests/ -x -q -m integration

# Run specific module tests
pytest tests/baselines/ -v
pytest tests/adapters/ -v
pytest tests/connectors/ -v
pytest tests/e2e/ -v
```

### Test Organisation

| Directory | Tests | Coverage |
|---|---|---|
| `tests/adapters/` | Protocol compliance, composition, caching, retry, type validation |
| `tests/resource/` | Tool smoke tests (lazy init, GPU alloc), unit tests, integration (real model calls) |
| `tests/catalog/` | Operator specs, physical operator execution, value contracts, stage pipeline |
| `tests/common/` | Config instances, logical plan structures, physical parameter building |
| `tests/execution/` | Engine execution, expression evaluation, plan validation, capability checks |
| `tests/planner/` | Logical planner (intent to Plan), enumeration rules, physical compiler/optimiser |
| `tests/evaluator/` | Quality metrics (F1, accuracy, penalty) |
| `tests/e2e/` | Full pipeline with MockLLMAdapter (sem_filter, sem_map, sem_join) |
| `tests/baselines/` | AFlow (36 tests), DyFlow (27 tests) |
| `tests/connectors/` | LotusConnector lifecycle, routing, LM adapter bridge, config auto-wrapping |

## Project Structure

```
cadenza/
├── __init__.py                    # Public API exports
├── orchestrator.py                # CadenzaOrchestrator (6 semantic operators)
├── conftest.py                    # Pytest import resolution
│
├── connectors/                    # Pluggable integration layer
│   ├── base.py                    #   AbstractConnector interface
│   └── lotus.py                   #   LotusConnector + LotusLMAdapter bridge
│
├── adapters/                      # Protocol-based LLM/embedding adapter layer
│   ├── protocol.py                #   LLMAdapter, EmbeddingAdapter (Protocols)
│   ├── types.py                   #   Message, Usage, GenerateResult, EmbedResult
│   ├── content_types.py           #   TextContent, ImageContent, AudioContent
│   ├── registry.py                #   ClientRegistry (instance-based, no singletons)
│   ├── batching.py                #   BatchingLLMAdapter, BatchingEmbeddingAdapter
│   ├── caching.py                 #   CachingLLMAdapter, InMemoryLLMCache
│   ├── retry.py                   #   RetryingLLMAdapter, RetryPolicy
│   └── azure.py                   #   AzureOpenAIChatAdapter, AzureOpenAIEmbeddingAdapter
│
├── resource/                      # ML tool registry & execution
│   ├── base_resource.py           #   BaseResource[In, Out] with lazy init
│   ├── bridges.py                 #   LLMAdapterResource, EmbeddingAdapterResource
│   ├── resource_manager.py        #   ResourceManager, GpuRoundRobinAllocator, CostTracker
│   ├── tasks.py                   #   TaskSpec taxonomy (frozen dataclasses)
│   └── tools/                     #   50+ local model implementations
│
├── catalog/                       # Operator definitions
│   ├── catalog.py                 #   LogicalOpSpec, PhysicalImplSpec, CadenzaCatalog
│   ├── physical_operator.py       #   PhysicalOperator, Stage types (Score/Binary/Always)
│   └── operators/                 #   Factory functions per operator
│       ├── text/                  #     17 text operators
│       ├── image/                 #     11 image operators
│       └── audio/                 #     3 audio operators
│
├── common/                        # Shared data structures
│   ├── config.py                  #   CadenzaConfig, LogicalConfig, CommonConfig, ExecutionConfig
│   ├── constants.py               #   TRACK_ID_COL
│   ├── logical.py                 #   Plan, Node types (SCAN/MAP/FILTER/JOIN/REDUCE/...)
│   ├── physical.py                #   PhysicalPlan, build_catalog_params()
│   └── params.py                  #   ConstParamSpec, TunableParamSpec hierarchies
│
├── execution/                     # Plan execution engine
│   ├── engine.py                  #   CadenzaEngine.execute(plan, tables)
│   ├── exprs.py                   #   Expression evaluators (split_regex, upper, concat, ...)
│   ├── result.py                  #   ExecutionResult, NodeStat
│   ├── capability.py              #   EngineCapabilitySpec
│   ├── oracle.py                  #   Oracle synthesisers (validation data generation)
│   ├── plan_validator.py          #   PlanValidator (structural + schema + catalog checks)
│   └── validate.py                #   Expression validation rules
│
├── planner/
│   ├── logical/                   # Intent -> logical Plan
│   │   ├── logical_planner.py     #   LogicalPlanner (LLM-guided, retry loop)
│   │   ├── parser.py              #   PlanParser (JSON -> Plan)
│   │   ├── prompt.py              #   PromptBuilder (system + user prompts)
│   │   ├── enumerator.py          #   RuleEnumerator (structural + semantic rules)
│   │   └── examples.py            #   Few-shot example plans
│   └── physical/                  # Plan -> optimised PhysicalPlan
│       ├── physical_planner.py    #   PhysicalPlanner (compile + optimise)
│       ├── compiler.py            #   PhysicalPlanCompiler (candidate expansion)
│       ├── optimizer.py           #   PhysicalPlanOptimizer (Bayesian Optimisation)
│       ├── router_factory.py      #   RouterFactory (data-aware router synthesis)
│       └── config.py              #   PhysicalConfig (BO settings)
│
├── evaluator/                     # Quality metrics for BO
│   └── evaluators.py              #   RetrievalF1, GenerationTokenF1, etc.
│
└── baselines/                     # Experimental comparison baselines
    ├── aflow/                     #   AFlow: MCTS-based code search
    │   └── aflow.py
    └── dyflow/                    #   DyFlow: LLM-guided iterative stage design
        ├── dyflow.py
        ├── operator.py
        ├── state.py
        └── templates.py
```

## Design Principles

1. **Protocol-Based Architecture** — No inheritance for adapters. Duck typing via `typing.Protocol`. Any object with `generate()` or `embed()` works.

2. **Instance-Based Dependency Injection** — No global singletons. Every component receives its dependencies at construction. Enables concurrent instances and easy testing.

3. **Lazy Initialisation** — Local ML models are loaded on first `predict_batch()` call. Thread-safe with optional locking. Avoids GPU memory waste on unused tools.

4. **Declarative Plan Representation** — Plans are pure data structures (Pydantic models), JSON-serialisable. `TuneSpec.value=None` means logical (not yet tuned); `TuneSpec.value` set means physical (ready to execute).

5. **Multi-Stage Cascade** — Physical operators route rows through specialised → general-purpose → LLM fallback stages. Bayesian Optimisation tunes acceptance thresholds.

6. **Multi-Objective Optimisation** — Baselines optimise `reward = wq*quality - wc*log(1+cost) - wt*log(1+latency)` to balance accuracy, API cost, and latency.

7. **Pluggable Connectors** — Cadenza integrates into external systems (LOTUS, etc.) via monkey-patching connectors. No source modification of the host system required. Each connector implements `install()` / `uninstall()` for clean lifecycle management.

## Requirements

- Python 3.10 – 3.12
- **Core**: numpy, pandas, pydantic, optuna (no PyTorch required)
- **With adapters**: + openai, litellm, azure-identity
- **With tools**: + torch, transformers, spacy, and more (see `pyproject.toml`)

## License

See LICENSE file.
