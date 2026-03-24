# CADENZA Demo Scenario Design (v3)

**목표**: 5분 발표. 청중이 CADENZA의 핵심 아이디어를 Ah-ha moment와 함께 체감하도록.

**Tech Stack**: Next.js + TypeScript + Framer Motion

---

## Tech Stack

| 항목 | 선택 | 근거 |
|------|------|------|
| Framework | Next.js (React) + TypeScript | reference-demo 일관성, 컴포넌트 재사용 |
| Animation | Framer Motion | Scene 전환, progressive disclosure 애니메이션 |
| Charts | D3.js | DAG 시각화 (기존 데모에서 검증됨) |
| Styling | CSS Modules 또는 Tailwind | reference-demo 패턴 참고 |
| Data | 하드코딩 mock (논문 Table 1 기준) | 5분 발표용, 실시간 백엔드 불필요 |

---

## 영상 vs 논문 구분

| 파트 | 영상 포함 | 논문 기술 | 비고 |
|------|----------|----------|------|
| **Intro (I-0 ~ I-2)** | O | X | Research Track 논문 요약. 영상에서만 사용. |
| **Demo (D-1 ~ D-5)** | O | O | 논문 Section 3 "Demonstration"의 핵심. |

---

## 전체 구조

```
┌─────────────────────────────────────────────────────┐
│  Intro — CADENZA Overview (영상 전용)        ~2분    │
│  I-0: Problem — "one template, one LLM call"의 한계  │
│  I-1: Key Idea — Intent를 단계별로 분해하면?          │
│  I-2: CADENZA — 자동 분해 + 최적 실행                 │
│  ※ Research Track 논문 요약. E-Commerce 예시 사용.     │
├─────────────────────────────────────────────────────┤
│  Demo — Interactive Walkthrough              ~3분    │
│  D-1: Data & Query — 데이터 탐색 + 쿼리 구성         │
│  D-2: Logical Plans — DAG 탐색 + 직접 구성           │
│  D-3: Physical Plan Construction — 라우터 앙상블 체험 │
│  D-4: Multi-Objective Tuning — BO 시뮬레이션         │
│  D-5: Execution & Re-optimize — 결과 + 순환          │
│  ※ E-Commerce 시나리오 기준. mock 데이터로 동작.      │
└─────────────────────────────────────────────────────┘
```

Navigation: SceneNav 패턴 — 상단 탭(Intro / Demo) + step dots + Back/Next.

**시간 배분**: I-0 (40초) + I-1 (30초) + I-2 (30초) = ~100초

**Intro → Demo 연결 서사**:
Intro에서는 E-Commerce SemFilter("노란색+은색 운동화 찾기")로
"분해하면 최적화 공간이 열린다"는 핵심 insight를 전달.
Demo에서는 같은 E-Commerce 데이터 위에서 더 복잡한 SemJoin으로 확장,
CADENZA가 실제로 이 과정을 어떻게 수행하는지 인터랙티브하게 체험.

---

## Intro: CADENZA Overview (영상 전용, 논문 미기술)

Research Track 논문의 핵심 아이디어를 E-Commerce 예시로 직관적으로 설명.
전문 용어(TxRA, OpImgOCR 등)는 최소화하고, 개념 자체에 집중.

### I-0 — The Problem (40초)

**핵심 메시지**: "기존 시스템은 자연어로 정의된 semantic query를 무조건 통째로 하나의 LLM에 넘긴다. Intent가 아무리 달라도 실행 구조는 항상 동일하다."

**Running Example**: SemBench E-Commerce Q2 — **"Find yellow and silver sports shoes"**
- 실제 SemBench 쿼리. 우리 데이터에 ground truth 존재 (7건 hit).
- 이미지 기반 필터링 → SQL의 WHERE 절로 표현 불가능 (색상/종류가 이미지에만 있음).

**화면 구성**:

1. **E-Commerce 데이터 등장** — Demo와 동일한 패션 상품 이미지들이 화면에 깔림 (운동화, 티셔츠, 백팩 등).

2. **Semantic Query 소개** — 이 데이터에서 이런 질문을 하고 싶다:
   - "이 상품 이미지 중에서 **노란색과 은색 운동화**를 찾아줘"
   - SQL로 표현:
     ```
     SELECT * FROM products
     WHERE SemFilter('yellow and silver sports shoes', image)
     ```
   - 색상과 종류가 이미지에만 있어서 — 기존 SQL로는 불가능. Semantic operator가 필요.

3. **기존 시스템의 처리 방식** — 애니메이션:
   - **방법 A**: 상품 이미지 하나하나를 GPT-4에 던짐 → "이게 노란색+은색 운동화야?"
     - 5,000개 이미지 × GPT-4 VQA = **$50**, 느리고 비쌈. 모든 상품에 동일 비용.
   - **방법 B**: 임베딩 유사도로 필터 → 빠르지만, "노란색+은색"이라는 복합 조건에 약함
   - 핵심: **하나의 fixed form** (LLM 한 번 or 임베딩 한 번)으로만 처리

4. **문제의 본질 — "one template → one logical operator"**:
   - "노란+은색 운동화 찾기"든, "브랜드 추출"이든, "감성 분석"이든 — 실행 구조가 항상 동일
   - 애니메이션: 서로 다른 intent들이 모두 **하나의 동일한 박스(LLM)**로 수렴
   - **"모든 intent가 다른 task인데, 실행 구조는 왜 항상 같아야 하는가?"**

**Ah-ha**: "'노란색+은색 운동화 찾기'를 잘 생각해보면, 이건 실제로 여러 단계다 — 상품 종류를 파악하고, 색상을 뽑고, 조건에 맞는지 확인하는 것. 그런데 기존 시스템은 이 분해 자체를 하지 않는다."

**인터랙션**: 자동 애니메이션. 상품 이미지 → LLM 박스로 흘러가는 모습. "But what if we could break this down?" 텍스트와 함께 다음 씬 유도.

---

### I-1 — Key Idea: "What If We Could Decompose?" (30초)

**핵심 메시지**: "monolithic LLM 호출을 의미 있는 sub-step들로 분해하면, 각 단계를 독립적으로 최적화할 수 있다."

**화면 구성**:

1. **Before → After 전환** (I-0의 running example 이어받음):
   - Before: 상품 이미지 → [GPT-4: "노란+은색 운동화?"] → Yes/No
   - "Decompose" 버튼/트리거 → 애니메이션 전환
   - After:
     ```
     상품 이미지
         |
     [ 상품 종류 분류 ]        ← "운동화인가?"
         |
     [ 색상 추출 ]             ← "무슨 색인가?"
         |
     [ 조건 필터 ]             ← "노란색 AND 은색?"
     ```
   - 자연어로 각 단계를 설명 (형식적 operator 이름은 쓰지 않음)

2. **분해의 핵심 이점** — 각 단계 옆에 비용/속도 뱃지 등장:
   - "상품 종류 분류" → CLIP 한 번이면 충분
   - "색상 추출" → color model 또는 CLIP
   - "조건 필터" → 단순 AND 조건 (무료, 즉시)
   - **5,000장 전체 처리 비용**: GPT-4 VQA 전량 = **$50** vs CADENZA 분해 = **$1.50** (33배 저렴)
   - 그리고 각 단계의 결과가 중간 attribute로 드러남 → 디버깅도 가능

3. **핵심 메시지 강조**:
   - "분해한 순간, 중간 결과가 드러난다. 중간 결과가 드러나면, 각 단계에 다른 도구를 쓸 수 있다."
   - 이것이 CADENZA의 출발점.

**Ah-ha**: "monolithic LLM 호출은 블랙박스. 분해하면 화이트박스가 되고, 최적화 공간이 열린다."

**인터랙션**: "Decompose" 버튼 → Before/After 전환 애니메이션. 각 단계에 비용 뱃지 등장.

---

### I-2 — CADENZA: Automatic Decomposition + Optimal Execution (30초)

**핵심 메시지**: "CADENZA는 이 분해를 자동으로 수행하고, 각 단계마다 입력 난이도에 따라 최적 도구를 배정한다."

**화면 구성** — 아키텍처 + 물리 실행을 하나로:

1. **아키텍처 다이어그램** (간소화, 5초):
   ```
   Semantic Operator Instance
       예: SemFilter("yellow and silver sports shoes", image)
       |
   [ Logical Planner ]     ← "무엇을 계산할 것인가" — sub-step DAG로 분해
       |
   [ Physical Planner ]    ← "어떻게 계산할 것인가" — 최적 backend 배정 + BO 튜닝
       |
   [ Engine ]              ← 실행
   ```
   - 전통 DB의 "논리 플랜 → 물리 플랜 → 실행"과 같은 구조

2. **분해 → 최적 실행 연결** (I-1의 DAG에서 자연스럽게 이어짐, 15초):
   - Logical Planner → "종류 분류→색상 추출→필터" DAG 생성 (여러 대안 중 하나)
   - Physical Planner → 각 단계에 최적 backend 배정
   - "색상 추출" 단계를 확대하여 data-aware routing 시각화:
     ```
     각 상품 이미지 --> [난이도 판단] --> +-- 단색 배경, 명확한 색  → color histogram (즉시)
                                         +-- 복잡한 패턴           → CLIP (빠름)
                                         +-- 애매한 그라데이션      → GPT-4 VQA (정확)
     ```
   - 분배 비율: 파이 차트 — 대부분이 cheap backend로 처리됨

3. **전체 파이프라인 비용 요약** (5초):
   - GPT-4-only: **$50** (5,000장) vs CADENZA: **$1.50** → 33배 저렴
   - "분해가 있어야 이런 세밀한 분배가 가능하다."

**Ah-ha**: "DB 옵티마이저처럼, 논리 플랜을 자연어 intent에서 합성하고, 입력 난이도에 따라 자동으로 도구를 배정한다."

**인터랙션**: 아키텍처 → running example → routing 으로 자동 애니메이션.
"이제 직접 체험해보자 — 같은 데이터에서 더 복잡한 질문으로." → Demo 파트 전환.

---

## Demo: Interactive Walkthrough (논문 Section 3 대응)

> **Running Example**: SemJoin — *"match each product description to its most fitting product image"*
> (논문 Section 2의 running example과 동일. Figure 3의 세 가지 logical plan 활용.)

### 쿼리 입력 구조

CADENZA는 single-operator optimizer이므로, 쿼리는 반정형 SQL 포맷:

```sql
SELECT ...
FROM <table(s)>
WHERE SemFilter('<intent>', <columns>)      -- SemFilter
-- 또는
SELECT SemMap('<intent>', <columns>)         -- SemMap
FROM <table>
-- 또는
SELECT ...
FROM <table_a> SemJoin(<table_b>,            -- SemJoin
     '<intent>', <left_cols>, <right_cols>)
```

### 데이터셋

**E-Commerce (Fashion Product Images, SemBench 기준)** — 주력 시나리오:
- 원본: Kaggle `paramaggarwal/fashion-product-images-dataset` (Myntra 인도 패션 쇼핑몰)
- 데모 데이터: `demo/data/ecomm/` (SF100, 100행, 38MB)
  - `styles.parquet` — 10컬럼 기본 메타 (gender, articleType, baseColour, productDisplayName 등)
  - `styles_details.parquet` — 47컬럼 상세 (brandName, price, productDescriptors(HTML), articleAttributes 등)
  - `image_mapping.parquet` — id <-> filename <-> 원본 URL
  - `images/` — 상품 사진 JPG 100개 (흰 배경 위 상품)
- 브랜드 분포: ADIDAS(18), Reebok(11), Nike(5), Puma(5) 등
- 카테고리 분포: Tshirts(35), Backpacks(9), Sports Shoes(7) 등

**기타 데이터셋** (UI에서 선택 가능, 범용성 시연):
- Movie (19K reviews, 감성분석 위주)
- Wildlife (camera-trap images, 종 탐지)

### 쿼리 프리셋 (SemBench 기반)

UI에서 선택 가능한 5개 프리셋 목록. **★ 표시가 실제 mock 데이터 구현 대상**.

| # | 연산자 | Intent | 모달리티 |
|---|--------|--------|---------|
| Q1 | SemFilter | "Find backpacks from Reebok" | Text |
| Q2 | SemFilter | "Find yellow and silver sports shoes" | Image |
| Q3 | SemMap | "Extract brand name from description" | Text |
| Q4 | SemMap | "Extract primary color from image" | Image |
| **Q5** | **SemJoin** | **"Match each product description to its most fitting product image"** | **Text+Image** |

**Q5를 주력 시나리오로 선정한 이유** (논문 Section 2 running example과 동일):
- SemJoin이 CADENZA의 가장 인상적인 데모 (플랜 다양성, 라우터 복잡성)
- Text↔Image cross-modal matching은 구조화 쿼리로 절대 풀 수 없는 semantic 태스크
- 논문 Figure 3의 세 가지 logical plan이 자연스럽게 나옴:
  - Plan A (Embedding Match): TextEmbed + ImgEmbed → 공유 임베딩 공간에서 유사도 필터
  - Plan B (Caption + Text Match): ImgCap으로 이미지→텍스트 변환 후 텍스트 유사도 매칭 (cross-modal proxying)
  - Plan C (Extract + Verify): TextSplit → ImgCls → TextNER → TextNLI → ImgVQA 다단계 검증

---

### D-1 — Data & Query Construction (30초)

**논문 대응**: Section 3, 2번째 문단 (query builder + preference panel)

**핵심 메시지**: "이 데이터에서 이런 질문을 하고 싶다 → CADENZA가 처리."

**화면 구성**:

```
+-------------------------------------------------------+
|  [Data Explorer]                                       |
|  +---------------------------------------------------+|
|  | Product Card Grid (3x3 or scrollable)             ||
|  | +--------+ +--------+ +--------+                  ||
|  | | [IMG]  | | [IMG]  | | [IMG]  |                  ||
|  | | Adidas | | Nike   | | Puma   |                  ||
|  | | Tshirt | | Shoes  | | Bag    |                  ||
|  | | ₹1,299 | | ₹3,499 | | ₹899   |                  ||
|  | +--------+ +--------+ +--------+                  ||
|  +---------------------------------------------------+|
|                                                        |
|  [Query Builder] — (논문 Figure 2: query_builder.pdf)  |
|  +---------------------------------------------------+|
|  | Operator:  [SemJoin v]                            ||
|  | Dataset:   [E-Commerce Fashion (SF 5K) v]         ||
|  | Intent:    [Match each product description to its ]||
|  |            [most fitting product image            ]||
|  | Columns:   [x productDisplayName  x image]        ||
|  |                                                    ||
|  | Presets:   [ Q5: Desc-Image Match v ]              ||
|  |                                                    ||
|  | Priority:                                          ||
|  |  [Quality First] [Balanced] [Budget]               ||
|  |                  ~~~~~~~~~                          ||
|  |  Quality [■■■■□]  Speed [■■■□□]  Cost [■■□□□]     ||
|  |  -> w_q=1.0  w_l=0.4  w_c=0.3          [Advanced] ||
|  +---------------------------------------------------+|
|                                                        |
|  [ Advanced Settings ]                                 |
|  | Seed plan budget: [5]  Tuning trial count: [20]   ||
|                                                        |
|  [ Compile with CADENZA -> ]                           |
+-------------------------------------------------------+
```

- **상단**: 데이터 탐색 패널 — scrollable table view + individual record cards
  - 카드에 text attributes와 images 모두 표시 (논문: "scrollable table view and individual record cards showing both text attributes and images")
  - 카드 클릭 시 상세 정보 (description, attributes 등)
- **하단**: 쿼리 빌더 (논문 Figure 2)
  - 연산자 템플릿 선택 (SemFilter, SemMap, SemJoin 등)
  - NL intent 직접 입력 또는 프리셋 5개 중 선택 (논문: "five preset queries")
  - Input columns from schema 선택
  - **Priority 설정** (논문: "three presets + fine-grained slider"):
    - **프리셋 버튼**: "Quality First" / "Balanced" / "Budget"
    - **Fine-grained slider**: 프리셋 선택 후 Quality/Speed/Cost 미세 조정
    - **내부 매핑 표시**: `→ w_q=1.0, w_l=0.4, w_c=0.3` (논문: "internal vector displayed transparently")
  - **Advanced Settings**: seed plan budget, tuning trial count (논문: "Advanced settings expose the seed plan budget and tuning trial count")
  - 프리셋 프로필 매핑:
    | 프리셋 | Quality | Speed | Cost | w_q | w_l | w_c |
    |--------|---------|-------|------|-----|-----|-----|
    | Quality First | ■■■■■ | ■■□□□ | ■□□□□ | 1.0 | 0.2 | 0.1 |
    | Balanced | ■■■■□ | ■■■□□ | ■■□□□ | 1.0 | 0.4 | 0.3 |
    | Budget | ■■■□□ | ■■■■□ | ■■■■■ | 0.6 | 0.4 | 1.0 |

**인터랙션**:
- 데이터 카드 클릭/스크롤 → 상세보기
- 프리셋 선택 → 필드 자동 채움
- Priority 프리셋 버튼 → 슬라이더 + 내부 weight 실시간 연동
- "Compile with CADENZA →" 버튼 → D-2로 전환

---

### D-2 — Logical Plans: DAG Exploration + Manual Construction (40초)

**논문 대응**: Section 3, 3번째 문단 (logical plan generation + interactive exploration + build from scratch)

**핵심 메시지**: "CADENZA가 하나의 intent에서 완전히 다른 구조의 전략들을 생성. 사용자가 직접 플랜을 구성하거나 수정할 수도 있다."

**화면 구성**:

```
+-------------------------------------------------------+
|  Logical Plan Explorer                                 |
|                                                        |
|  +-- Plan Cards --+  +-- Selected Plan DAG ----------+|
|  | [Plan A]  ★    |  |                               ||
|  | Embedding      |  |  [TextEmbed]   [ImgEmbed]     ||
|  | Match          |  |       \           /            ||
|  |                |  |    [σ_sim≥λ (cosine)]          ||
|  | [Plan B]       |  |                               ||
|  | Caption +      |  |                               ||
|  | Text Match     |  +-------------------------------+|
|  |                |                                    |
|  | [Plan C]       |  +-- Operator Catalog -----------+|
|  | Extract +      |  | [Table 1 operators]           ||
|  | Verify         |  | TextNER  TextCls  ImgCls ...  ||
|  +-----------------+  | (drag to canvas)             ||
|                       +-------------------------------+|
|  +-- Build from Scratch ----+                          |
|  | [+ New Empty Plan]       |                          |
|  | Drag operators → canvas  |                          |
|  | Wire connections         |                          |
|  | [Validate Schema]        |                          |
|  | [Run on Validation Set]  |                          |
|  +---------------------------+                          |
+-------------------------------------------------------+
```

- **좌측**: 플랜 카드 리스트 (Plan A / B / C)
  - 각 카드: 플랜 이름, 전략 요약
  - 카드 클릭 → 우측 DAG 업데이트
- **우측 상단**: 선택된 플랜의 interactive TxRA DAG
  - 노드 = task-specific operator (카테고리별 색상, 논문: "nodes colored by operator category")
  - 노드 클릭 → type, input/output schema, role 표시 (논문: "clicks any node to inspect its type, input/output schema, and role")
- **우측 하단**: Operator Catalog 사이드 패널
  - Table 1의 전체 operator 목록 (논문: "side panel lists the full operator catalog (Table 1)")
  - 선택된 plan에서 사용 중인 operator 하이라이트 (논문: "highlighting operators in the selected plan")
- **Plan 직접 구성** (논문: "build plans from scratch"):
  - catalog에서 operator를 canvas로 drag & drop
  - 연결선 생성 (wiring)
  - 실시간 schema validation (논문: "real-time schema validation checks well-formedness")
  - validation set으로 correctness 확인 가능 (논문: "run the plan against the validation set to verify correctness")
- **기존 Plan 수정** (논문: "swaps individual operators or applies transformation rules step by step"):
  - 노드 우클릭 → operator 교체
  - transformation rule 적용 → 새 candidate 생성 애니메이션
  - 예: cross-modal proxying 트리거 → Plan A에서 Plan B 파생 과정 시각화

**논문 Figure 3 (logical_plans.pdf)과 대응하는 세 가지 플랜**:
- **Plan A (Embedding Match)**: TextEmbed + ImgEmbed → 공유 임베딩 공간에서 cross-modal 유사도 필터. 빠르지만 coarse.
- **Plan B (Caption + Text Match)**: ImgCap → 이미지를 텍스트로 변환 후 텍스트 유사도 매칭. Plan A에서 cross-modal proxying semantic rule로 파생.
- **Plan C (Extract + Verify)**: TextSplit → ImgCls → TextNER → TextNLI → ImgVQA. 다단계 fine-grained 검증 파이프라인.

**Ah-ha**: "같은 'match description to image'인데, Embedding Match / Caption+Text / Extract+Verify 세 가지 완전히 다른 전략이 나온다. 게다가 사용자가 직접 새 전략을 만들 수도 있다."

**인터랙션**:
- 플랜 카드 클릭 → DAG 전환 (애니메이션)
- DAG 노드 클릭 → operator 상세 (I/O 스키마 + 자연어 설명)
- Catalog에서 drag & drop → 새 plan 구성 + schema validation
- Validation set 실행 → correctness 확인
- Transformation rule 적용 → 새 candidate 등장 애니메이션
- "Compile to Physical Plans →" 버튼 → D-3로 전환

---

### D-3 — Physical Plan Construction + Router Deep-Dive (50초)

**논문 대응**: Section 3, 4번째 문단 (physical plan construction + routed ensembles + synthesize + include/exclude)

**핵심 메시지**: "각 operator가 독립적으로 routed ensemble을 갖고, 사용자가 backend를 합성·선택·제외할 수 있다."

**화면 구성** — (논문 Figure 4: physical_compile.pdf):

```
+-------------------------------------------------------+
|  Physical Plan Construction                            |
|                                                        |
|  +-- Physical DAG -----------------------------------+|
|  |                                                    ||
|  |   [TextNER]  <-- click!                           ||
|  |       |                                            ||
|  |   [TextNLI]  [ImgVQA]                             ||
|  |       \         /                                  ||
|  |     [σ_score≥λ]                                   ||
|  |                                                    ||
|  +---------------------------------------------------+|
|                                                        |
|  +-- Operator Detail Panel (노드 클릭 시) -----------+|
|  |  TextNER (Named Entity Recognition)                ||
|  |                                                    ||
|  |  Routed Ensemble:                                  ||
|  |  [====] Symbolic  (regex match)  [✓ include]      ||
|  |  [===]  Specialized (BERT-NER)   [✓ include]      ||
|  |  [=]    GPT-4                    [✓ include]      ||
|  |  [.]    Composite                [✗ exclude]      ||
|  |                                                    ||
|  |  Implementation Code:            [expand v]        ||
|  |  ├ Symbolic: re.match(r'(Adidas|Nike)...')        ||
|  |  ├ Specialized: pipeline("ner", "dslim/bert...")  ||
|  |  └ GPT-4: "Extract brand name from: {text}"      ||
|  |                                                    ||
|  |  [ + Synthesize New Implementation ]               ||
|  |  | Directive: [___________________]               ||
|  |  | Backend registry: [available resources...]     ||
|  +---------------------------------------------------+|
+-------------------------------------------------------+
```

**핵심 흐름**:
1. D-2에서 logical plan 선택 → physical plan construction 트리거 (논문: "Selecting a logical plan triggers physical plan construction")
2. 각 task-specific operator에 routed ensemble 표시 (논문: "displays routed ensembles for each task-specific operator")
3. Available backends 리스팅 (논문: "listing available backends (e.g., Regex Match, BERT-NER, GPT-4 for NER)")
4. **합성 코드 열어보기** (논문: "synthesized implementation code expandable on click")
5. **새 implementation 합성** (논문: "synthesize new implementations on the fly by issuing natural-language directives")
   - CADENZA가 backend registry의 available model-serving resources를 참고 표시
   - 합성된 코드가 즉시 ensemble에 추가
6. **Include/Exclude** (논문: "selectively includes or excludes any implementation from the ensemble")
   - 예: symbolic backend이 현재 intent에 부적합하면 disable
   - 예: cost-sensitive run을 위해 specialized models만 retain

**Ah-ha**: "같은 NER 연산자인데, 'Adidas Men Tshirt'은 regex로 0.001초만에, 'Artisan handcrafted...'는 GPT-4로 처리. 그리고 사용자가 필요하면 새로운 구현을 합성해서 추가할 수 있다."

**인터랙션**:
- **DAG 노드 클릭 → Operator Detail Panel 업데이트** (핵심 인터랙션)
- Backend Details expand → 합성된 코드 + 모델/파라미터 상세
- Include/Exclude 토글 → ensemble 구성 변경
- "+ Synthesize New Implementation" → NL directive 입력 → 새 backend 추가
- Backend registry 참조 표시

---

### D-4 — Multi-Objective Tuning (40초)

**논문 대응**: Section 3, 5번째 문단 (BO tuning + live visualizations + manual adjust + preference switching)

**핵심 메시지**: "BO가 routing threshold와 backend parameter를 자동 튜닝. Priority를 바꾸면 탐색 과정 자체가 달라진다."

**화면 구성** — (논문 Figure 5: mo_tuning.pdf):

```
+-------------------------------------------------------+
|  Multi-Objective Tuning                                |
|                                                        |
|  +-- BO Progress -----------------------------------+ |
|  | Trial  Plan   Quality  Latency  Cost    Utility  | |
|  |   1    A-v1    0.71     4.2s    $0.08    0.52    | |
|  |   2    B-v1    0.65     2.1s    $0.03    0.48    | |
|  |   3    C-v1    0.78     6.3s    $0.12    0.54    | |
|  |   4    A-v2    0.82     3.2s    $0.04    0.67    | |
|  |   ...                                            | |
|  |  20    A-v8    0.85     2.8s    $0.03    0.72 *  | |
|  +--------------------------------------------------+ |
|                                                        |
|  +-- Scatter Plot -----+  +-- Routing Cards --------+ |
|  | Quality vs Cost      |  | TextNER:               | |
|  |  Pareto frontier     |  |  Regex  47% ████       | |
|  |    ·  ·              |  |  BERT   38% ███        | |
|  |   · ★·              |  |  GPT-4  12% █          | |
|  |  ·   ·              |  |  Comp    3% ▏          | |
|  +----------------------+  |                         | |
|                            | [Manual Adjust Slider]  | |
|                            +-------------------------+ |
|                                                        |
|  +-- Per-Tuple Inspection ---------------------------+ |
|  | Set params → Execute on sample → View routing     | |
|  | "Adidas Men Tshirt" → Regex (conf: 0.95)          | |
|  | "Premium Leather..."→ BERT  (conf: 0.72)          | |
|  | "Artisan handcra..." → GPT-4 (conf: 0.89)         | |
|  +--------------------------------------------------+ |
|                                                        |
|  [ Switch Priority: Balanced → Budget → Re-optimize ] |
+-------------------------------------------------------+
```

**핵심 흐름** (논문에서 기술하는 모든 interaction 포함):

1. **Trial log** (논문: "trial log of quality, latency, and cost")
   - Trial-by-trial 로그가 순차적으로 나타남 (애니메이션)

2. **Scatter plot** (논문: "scatter plot tracking the Pareto frontier")
   - Quality vs Cost (또는 Latency) 축으로 Pareto frontier 실시간 추적

3. **Per-operator routing cards** (논문: "per-operator routing cards animating how dispatch proportions shift across trials")
   - 각 trial마다 routing 분배 비율이 업데이트되는 애니메이션

4. **Manual adjust** (논문: "manually adjust router ratios and observe metric changes")
   - 사용자가 직접 router ratio 슬라이더 조작 → 메트릭 변화 관찰

5. **Re-run tuning locally** (논문: "re-run tuning locally from a promising configuration")
   - 유망한 configuration에서 local re-run 가능

6. **Per-tuple routing inspection** (논문: "set arbitrary parameter values and execute the plan on individual samples, inspecting per-tuple routing decisions and backend outputs side by side")
   - 임의 parameter 설정 → 개별 sample에 plan 실행
   - 각 tuple이 어느 backend로 dispatched되었는지 + backend output을 나란히 표시
   - **왜** router가 그런 dispatch policy를 학습했는지 이해 가능

7. **Preference switching** (논문 핵심 interaction: "switching preferences: toggling from Balanced to Budget re-runs optimization, producing a visibly different trajectory and winner")
   - Balanced → Budget 전환 → BO 재실행
   - 완전히 다른 탐색 경로 + 다른 winner
   - "preferences steer the trade-off" 시각적으로 입증

**Ah-ha**: "priority를 바꾸면 탐색 과정 자체가 달라지고, 전혀 다른 plan이 최적이 된다. 'Quality First'면 Extract+Verify 플랜, 'Budget'이면 Embedding Match 플랜."

**인터랙션**:
- BO 시뮬레이션 자동 재생 (속도 조절 가능)
- Router ratio 수동 조작 → 메트릭 변화 관찰
- Per-tuple inspection: 개별 sample 실행 → routing decision + backend output 확인
- Priority 변경 → "Re-optimize" → 새로운 BO 시뮬레이션
- Trial 행 hover → 해당 configuration 하이라이트

---

### D-5 — Execution & Re-optimize (30초)

**논문 대응**: Section 3, 마지막 문단 (full execution + qualitative inspection + interactive DAG + re-optimize loop)

**핵심 메시지**: "최적 plan이 전체 데이터에 실행되고, 결과를 확인한 뒤 priority를 바꿔 다시 최적화할 수 있다."

**화면 구성**:

```
+-------------------------------------------------------+
|  Execution Results                                     |
|                                                        |
|  +-- SemJoin Matched Pairs -------------------------+ |
|  | [IMG] Adidas Tee  <->  [IMG] Nike Tee  (desc)    | |
|  | [IMG] Puma Bag    <->  [IMG] Reebok Bag (desc)   | |
|  | Score: 0.92            Score: 0.87                | |
|  +--------------------------------------------------+ |
|                                                        |
|  +-- Final DAG (interactive) -----------------------+ |
|  |   [TextEmbed]  [ImgEmbed]                         | |
|  |       \           /                               | |
|  |    [σ_sim≥0.73]   <-- click for routing dist     | |
|  |                                                    | |
|  | Node click → optimized routing distribution       | |
|  +--------------------------------------------------+ |
|                                                        |
|  [ "Change Priority & Re-optimize" ]                   |
|  → Returns to preference panel (D-1)                   |
|  → Iterative exploration without re-specifying query   |
+-------------------------------------------------------+
```

**핵심 흐름**:

1. **Full dataset execution** (논문: "The winning plan executes over the full dataset")
   - 최적 plan이 전체 데이터셋에 실행

2. **Qualitative inspection** (논문: "For SemJoin, matched product pairs are displayed with images for qualitative inspection")
   - SemJoin 결과: 매칭된 product pair를 이미지와 함께 표시
   - 사용자가 결과를 정성적으로 검토 가능

3. **Interactive final DAG** (논문: "The final DAG remains interactive: clicking any operator reveals its optimized routing distribution")
   - 최종 DAG에서 아무 operator나 클릭 → 최적화된 routing distribution 확인
   - 어떤 backend에 몇 % 배분되었는지 시각화

4. **Re-optimize loop** (논문: "'Change Priority & Re-optimize' button returns the user to the preference panel, enabling iterative exploration without re-specifying the query")
   - "Change Priority & Re-optimize" 버튼 → D-1의 preference panel로 복귀
   - 쿼리 재입력 없이 priority만 바꿔서 전체 파이프라인 재탐색
   - D-1 → D-2 → D-3 → D-4 → D-5 순환 구조

**인터랙션**:
- Matched pairs 스크롤 → 더 많은 결과 확인
- Final DAG 노드 클릭 → routing distribution 확인
- "Change Priority & Re-optimize" → D-1로 순환

---

## Design Principles

1. **Progressive Disclosure**: 한 번에 하나의 개념만.
2. **Ah-ha First**: 각 Scene에 명확한 Ah-ha moment.
3. **Intro ≠ Demo**: Intro는 CADENZA 아이디어 요약 (영상 전용). Demo는 인터랙티브 체험 (논문에 기술).
4. **Full UI, Single Implementation**: UI는 모든 쿼리 타입/데이터셋 지원. mock 데이터는 Q5 SemJoin만 실제 구현.
5. **Drill-Down, Not Scene-Switch**: D-2 → D-3 전환 시, 같은 레이아웃 안에서 logical → physical 변환. D-3 내에서 노드 클릭 → router detail.
6. **BO는 실제 시뮬레이션**: Priority 변경 시 Pareto front 위 이동이 아니라, 탐색 과정 자체를 다시 실행.
7. **Visual Consistency**: 연산자 카테고리 색상 전체 일관 (Structural=blue, Attributive=purple, Associative=teal, Latent=gray).
8. **5-Minute Pacing**: Intro ~100초 (3 scenes), Demo ~3분.
9. **Circular Flow**: D-5 → D-1 순환 (priority 변경 → 재최적화) 가능.
10. **Intuitive Priority UI**: raw weight (w_q/w_l/w_c) 대신 프리셋 버튼 + fine-grained slider를 1차 인터페이스로 제공. 내부 매핑은 투명하게 표시하되 강조하지 않음. Advanced 토글로 seed plan budget / tuning trial count도 수용.
11. **Build from Scratch**: 사용자가 operator catalog에서 drag & drop으로 직접 plan 구성, schema validation, validation set 검증까지 가능.

---

## 데이터 준비

- **원본**: SemBench E-Commerce → Fashion Product Images (Kaggle)
- **다운로드**: `/tmp/sembench`에 clone 후 `download.py --download-from-drive --scale-factor 100`
- **데모용**: 다운로드 완료 후 샘플 20-30개 추출 → `demo/data/`에 이미지 + 메타데이터 저장
- **포맷**: JSON (메타데이터) + JPG (이미지 썸네일)

---

## 논문 Section 3 매핑

Demo paper의 Section 3 (Demonstration)에서 기술할 내용과 Demo Scene의 대응:

| 논문 문단 | Demo Scene | 논문에서 기술하는 내용 |
|----------|-----------|---------------------|
| Para 1 (opening) | — | 3개 SemBench 시나리오 소개, E-Commerce walkthrough |
| Para 2 (query builder) | D-1 | 데이터 탐색, 쿼리 구성, 프리셋, preference panel, advanced settings |
| Para 3 (logical plans) | D-2 | DAG 시각화, 노드 inspect, catalog, build from scratch, transformation rules |
| Para 4 (physical plans) | D-3 | Routed ensembles, backend listing, synthesize implementations, include/exclude |
| Para 5 (BO tuning) | D-4 | Trial log, Pareto scatter, routing cards, manual adjust, per-tuple inspect, preference switch |
| Para 6 (execution) | D-5 | Full execution, SemJoin pair display, interactive DAG, "Change Priority & Re-optimize" |

**논문 Figure 대응**:
- Figure 1: System Architecture (Section 2, architecture.pdf)
- Table 1: TxRA Operator Catalog (Section 2)
- Figure 2: Query Builder UI (Section 2/D-1, query_builder.pdf)
- Figure 3: Three Logical Plans (Section 2/D-2, logical_plans.pdf)
- Figure 4: Physical Plan Construction (Section 3/D-3, physical_compile.pdf)
- Figure 5: Multi-Objective Tuning (Section 3/D-4, mo_tuning.pdf)
