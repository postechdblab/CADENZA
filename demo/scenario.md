# CADENZA Demo Scenario Design (v2)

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
| Data | 하드코딩 mock (논문 Table 3 기준) | 5분 발표용, 실시간 백엔드 불필요 |

---

## 영상 vs 논문 구분

| 파트 | 영상 포함 | 논문 기술 | 비고 |
|------|----------|----------|------|
| **Intro (I-0 ~ I-3)** | O | X | Research Track 논문 요약. 영상에서만 사용. |
| **Demo (D-1 ~ D-5)** | O | O | 논문 Section 3 "Demonstration Scenarios"의 핵심. |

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
│  D-2: Logical Plans — DAG 탐색                       │
│  D-3: Physical Compilation — 컴파일 + 라우터 체험     │
│  D-4: Optimization — BO 시뮬레이션                   │
│  D-5: Results — 비교 & What-if                       │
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

UI에서 선택 가능한 전체 프리셋 목록. **★ 표시가 실제 mock 데이터 구현 대상**.

| # | 연산자 | Intent | 모달리티 | SF100 검증 | 구현 |
|---|--------|--------|---------|-----------|------|
| Q1 | SemFilter | "Find backpacks from Reebok" | Text | 7건 hit | UI only |
| Q2 | SemFilter | "Find yellow and silver sports shoes" | Image | 7건 hit | UI only |
| Q3 | SemMap | "Extract brand name from description" | Text | 100건 | UI only |
| Q4 | SemMap | "Extract primary color from image" | Image | 100건 | UI only |
| Q5 | SemClassify | "Classify product category (Dress/Shirt/...)" | Text | - | UI only |
| Q6 | SemClassify | "Classify product category from image" | Image | - | UI only |
| **Q7** | **SemJoin** | **"Find visually similar products from competing brands"** | **Text+Image** | **TBD** | **★ 구현** |
| Q8 | SemJoin | "Match products that could be styled together" | Text+Image | - | UI only |
| Q9 | SemJoin | "Same color, same category product pairs" | Image | - | UI only |

**Q7을 주력 시나리오로 선정한 이유**:
- SemJoin이 CADENZA의 가장 인상적인 데모 (플랜 다양성, 라우터 복잡성)
- **"visually similar + competing brands"**는 구조화 쿼리로 절대 풀 수 없는 semantic 태스크
  - "visually similar" → 이미지 임베딩/비교 필요
  - "competing brands" → 브랜드 간 경쟁관계 판단 필요 (semantic reasoning)
- 여러 logical plan이 자연스럽게 나옴:
  - Plan A (Text-First): 브랜드명 추출 → 경쟁관계 판단 → 이미지 유사도 검증
  - Plan B (Image-First): 이미지 임베딩 유사도 → 브랜드 필터링
  - Plan C (Hybrid): 이미지 + 텍스트 동시 활용
- E-Commerce 데이터에 이미지가 있어서 multimodal plan이 가능

> **Note**: Q7의 intent는 조정 가능. 핵심은 "구조화 SQL로 불가능 + multimodal + plan 다양성"을 만족하는 것.

---

### D-1 — Data & Query Construction (30초)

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
|  [Query Builder]                                       |
|  +---------------------------------------------------+|
|  | Operator:  [SemJoin v]                            ||
|  | Dataset:   [E-Commerce Fashion (SF 5K) v]         ||
|  | Intent:    [Find visually similar products from   ]||
|  |            [competing brands                      ]||
|  | Columns:   [x productDisplayName  x image]        ||
|  |                                                    ||
|  | Presets:   [ Q7: Visual Similarity Join v ]        ||
|  |                                                    ||
|  |                                                    ||
|  | Priority:                                          ||
|  |  [Quality First] [Balanced] [Budget]               ||
|  |                  ~~~~~~~~~                          ||
|  |  Quality [■■■■□]  Speed [■■■□□]  Cost [■■□□□]     ||
|  |  -> w_q=1.0  w_l=0.4  w_c=0.3          [Advanced] ||
|  +---------------------------------------------------+|
|                                                        |
|  [ Compile with CADENZA -> ]                           |
+-------------------------------------------------------+
```

- **상단**: 데이터 탐색 패널. 상품 이미지 + 이름 + 브랜드 + 가격이 카드로 나열
  - 카드 클릭 시 상세 정보 (description, attributes 등)
  - 청중이 "아, 이런 데이터구나"를 먼저 이해
- **하단**: 쿼리 빌더
  - 연산자/데이터셋/intent/컬럼 자유 설정
  - 프리셋 드롭다운 → 모든 필드 자동 채움
  - **Priority 설정** (2-layer UI):
    - **레이어 1 — 프리셋 버튼**: "Quality First" / "Balanced" / "Budget"
      - 클릭 한 번으로 설정 완료. 대부분의 사용자는 여기서 끝.
    - **레이어 2 — 5칸 바**: 프리셋 선택 후 Quality/Speed/Cost를 미세 조정 가능
    - **내부 매핑 표시**: 바 아래에 작은 글씨로 `→ w_q=1.0, w_l=0.4, w_c=0.3` 표시
      - 프리셋/바 변경 시 실시간 업데이트
      - "직관적 설정이 내부적으로 이렇게 변환된다"를 투명하게 보여줌
    - **[Advanced] 토글**: 누르면 raw weight 슬라이더 직접 노출 (파워 유저용)
  - 프리셋 프로필 매핑 (Author Feedback R1.O9 반영):
    | 프리셋 | Quality | Speed | Cost | w_q | w_l | w_c |
    |--------|---------|-------|------|-----|-----|-----|
    | Quality First | ■■■■■ | ■■□□□ | ■□□□□ | 1.0 | 0.2 | 0.1 |
    | Balanced | ■■■■□ | ■■■□□ | ■■□□□ | 1.0 | 0.4 | 0.3 |
    | Budget | ■■■□□ | ■■■■□ | ■■■■■ | 0.6 | 0.4 | 1.0 |

**인터랙션**:
- 데이터 카드 클릭/스크롤 → 상세보기
- 프리셋 선택 → 필드 자동 채움
- Priority 프리셋 버튼 → 바 + 내부 weight 실시간 연동
- "Compile with CADENZA →" 버튼 → D-2로 전환

---

### D-2 — Logical Plans: DAG Exploration (40초)

**핵심 메시지**: "CADENZA가 하나의 intent에서 완전히 다른 구조의 전략들을 생성."

**화면 구성**:

```
+-------------------------------------------------------+
|  Logical Plan Explorer                                 |
|                                                        |
|  +-- Plan Cards --+  +-- Selected Plan DAG ----------+|
|  | [Plan A]  ★    |  |                               ||
|  | Text-First     |  |   [OpTxtNER]                  ||
|  | Brand Matching |  |       |                        ||
|  |                |  |   [OpTxtRel]  [OpImgEmbed]     ||
|  | [Plan B]       |  |       \         /              ||
|  | Image-First    |  |     [OpTxtPairScore]           ||
|  | Region Align.  |  |            |                   ||
|  |                |  |        [sigma]                  ||
|  | [Plan C]       |  |                               ||
|  | Hybrid         |  +-------------------------------+|
|  | Verification   |                                    |
|  +-----------------+                                   |
|                                                        |
|  Step: Seed Generation -> Refinement -> Exploration    |
|        ●●●○                                            |
+-------------------------------------------------------+
```

- **좌측**: 플랜 카드 리스트 (Plan A / B / C)
  - 각 카드: 플랜 이름, 전략을 자연어로 요약, 예상 Q/L/C 뱃지
  - 카드 클릭 → 우측 DAG 업데이트
- **우측**: 선택된 플랜의 DAG 시각화
  - 노드 = task-specific operator (카테고리별 색상)
  - 엣지 = 데이터 흐름
  - 노드 hover → 연산자 상세 (입력/출력 스키마, 자연어 설명)
  - **노드 텍스트는 충분히 크게** — 글자가 작으면 설명 어려움 (코멘트 #7)
- **하단**: 플랜 생성 과정 step indicator — **단계별 천천히, 예제와 함께**:
  1. **Seed Generation**: LLM이 intent를 분석해 초기 전략 3개 생성
     - 각 seed가 어떤 접근인지 자연어 요약 표시
     - 예: "Plan A: 텍스트에서 브랜드명을 먼저 추출, 이후 이미지 유사도 비교"
  2. **Refinement**: 각 seed를 검증 + 비호환 노드 수정
     - 변경된 부분이 DAG에서 하이라이트 (before/after)
  3. **Exploration**: 변환 규칙으로 변형 생성 (FilterPushdown, Reordering 등)
     - 규칙 적용 시 DAG가 어떻게 변하는지 애니메이션
  - **각 단계 클릭 시 해당 시점의 플랜 상태를 보여줌** (progressive disclosure)

**Ah-ha**: "같은 'visually similar products from competing brands'인데, Text-First / Image-First / Hybrid 세 가지 완전히 다른 전략이 나온다."

**인터랙션**:
- 플랜 카드 클릭 → DAG 전환 (애니메이션)
- DAG 노드 hover → 연산자 상세 툴팁 (자연어 설명 + I/O 스키마)
- Step indicator 클릭 → 해당 단계로 이동 (천천히 따라가기 가능)
- DAG 드래그/줌
- "Compile to Physical Plans →" 버튼 → D-3로 전환

---

### D-3 — Physical Compilation + Router Deep-Dive (50초)

**핵심 메시지**: "각 operator가 독립적으로 physical implementation을 갖고, data-aware router가 입력을 분배."

**화면 구성** — D-2와 동일 레이아웃을 유지하되, DAG가 physical plan으로 변환됨:

```
+-------------------------------------------------------+
|  Physical Plan Inspector                               |
|                                                        |
|  +-- Plan Cards --+  +-- Physical DAG ---------------+|
|  | [Plan A] ★     |  |                               ||
|  | Compiled       |  |   [OpTxtNER]  <-- click!      ||
|  | Q:0.82 L:3.2s  |  |       |                        ||
|  | C:$0.04        |  |   [OpTxtRel]  [OpImgEmbed]     ||
|  |                |  |       \         /              ||
|  | [Plan B]       |  |     [OpTxtPairScore]           ||
|  | Compiled       |  |            |                   ||
|  | Q:0.79 L:5.1s  |  |        [sigma]                 ||
|  | C:$0.02        |  |                               ||
|  |                |  +-------------------------------+|
|  | [Plan C]       |                                    |
|  | Compiled       |  +-- Operator Detail Panel ------+|
|  +-----------------+  |  OpTxtNER (Named Entity Rec.) ||
|                       |                               ||
|                       |  Router Distribution:          ||
|                       |  [====] Symbolic  (regex) 47% ||
|                       |  [===]  Specialized (BERT) 38%||
|                       |  [=]    GPT-4           12%   ||
|                       |  [.]    Composite        3%   ||
|                       |                               ||
|                       |  Sample Routing:               ||
|                       |  "Adidas Men Tshirt" -> Regex  ||
|                       |  "Premium Leather.." -> BERT   ||
|                       |  "Artisan handcra.." -> GPT-4  ||
|                       |                               ||
|                       |  Backend Details:  [expand v]  ||
|                       +-------------------------------+|
+-------------------------------------------------------+
```

**핵심 흐름**:
1. D-2에서 "Compile" 버튼 → DAG 노드가 physical implementation으로 변환 (transition 애니메이션)
2. 변환 후 각 노드에 implementation 뱃지 표시 (Symbolic / Specialized / LLM / Composite 비율)
3. **노드 클릭 → 하단에 Operator Detail Panel 등장**:
   - Router의 분배 비율 (stacked bar)
   - 실제 샘플 데이터의 라우팅 예시 (어떤 입력이 어떤 backend로 갔는지)
   - **Backend별 합성 코드 보기** (코멘트 #9): expand 시 CADENZA가 합성한 구현 코드 표시
     - Symbolic: regex 패턴 코드 (예: `re.match(r'(Adidas|Nike|Puma)', text)`)
     - Specialized: 모델 호출 코드 (예: `pipe = pipeline("ner", model="dslim/bert-base-NER")`)
     - General-Purpose: GPT-4 프롬프트 (예: `"Extract brand name from: {text}"`)
   - **Knob은 자동 최적화됨** (코멘트 #8): 패널에 "Tuned by BO in next step" 표시.
     라우팅 cutpoint, threshold 등의 parameter는 여기서 수동 조작하지 않음 — D-4 BO가 자동으로 최적값을 찾음.
     현재 표시되는 값은 warm-start 초기값.

**Ah-ha**: "같은 NER 연산자인데, 'Adidas Men Tshirt'은 regex로 0.001초만에, 'Artisan handcrafted...'는 GPT-4로 처리. 입력 난이도에 따라 자동 분배. 그리고 이 코드는 CADENZA가 자동으로 합성한 것."

**인터랙션**:
- 플랜 카드 클릭 → physical DAG 전환 (모든 logical plan의 physical version을 볼 수 있음, 코멘트 #10)
- **DAG 노드 클릭 → Operator Detail Panel 업데이트** (핵심 인터랙션)
- Backend Details expand → 합성된 코드 + 모델/파라미터 상세

---

### D-4 — Optimization: Bayesian Tuning (40초)

**핵심 메시지**: "여러 physical plan을 동시에 BO로 탐색. Utility weight에 따라 탐색 과정 자체가 바뀐다."

**화면 구성**:

```
+-------------------------------------------------------+
|  Multi-Objective Optimization                          |
|                                                        |
|  Priority: [Balanced]                                  |
|  Quality [■■■■□]  Speed [■■■□□]  Cost [■■□□□]        |
|  -> w_q=1.0  w_l=0.4  w_c=0.3                         |
|  [Change Priority & Re-optimize]                       |
|                                                        |
|  +-- Validation --+ Sampled 200 tuples                 |
|  | Labels: oracle | Proxy labels via GPT-4    [done]   |
|  +-----------------+                                   |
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
|  +-- Visualization --------+  +-- Winner -----------+ |
|  | [Hypervolume Curve]      |  | Plan A-v8           | |
|  |   /~~~--___              |  | Q: 0.85  L: 2.8s   | |
|  |  /                       |  | C: $0.03            | |
|  | /                        |  | Utility: 0.72       | |
|  +--+--+--+--+--+--+--+--> |  +---------------------+ |
|  0  5  10  15  20 trials    |                          |
|  +--------------------------+                          |
|                                                        |
|  [ Accept & Execute -> ]                               |
+-------------------------------------------------------+
```

**핵심 흐름**:
1. D-1에서 설정한 priority가 표시됨 (프리셋명 + 내부 weight)
2. **Validation Set 준비** (코멘트 #5, #6):
   - "Optimize" 버튼 클릭 시, BO 시작 전에 상태 표시:
     ```
     Preparing validation set...
     ├ Sampled 200 tuples from dataset        ← 절대 숫자 (% 아닌)
     └ Generating proxy labels via oracle LLM  ← 유저가 직접 라벨링하는 것이 아님
     Done. Starting optimization...
     ```
   - 이 과정은 2~3초 애니메이션으로 표시 후 자동 진행
   - 핵심: validation label은 **oracle LLM이 자동 생성**하며, 사용자가 수동으로 선택하는 것이 아님을 명확히 보여줌
3. BO 시뮬레이션 시작
   - Trial-by-trial 로그가 순차적으로 나타남 (애니메이션)
   - Hypervolume curve가 실시간으로 그려짐
   - 각 trial에서 어떤 plan의 어떤 configuration이 시도되었는지 표시
4. 완료 후 Winner 패널에 최적 plan + configuration 표시
5. **"Adjust & Re-optimize" → priority 변경 후 다시 BO 실행**
   - 다른 priority → 다른 탐색 경로 → 다른 winner
   - 예: "Budget" 선택 → cost 중심 탐색 → Plan B(cheap)가 winner

**Ah-ha**: "priority를 바꾸면 탐색 과정 자체가 달라지고, 전혀 다른 plan이 최적이 된다. 'Quality First'면 Hybrid 플랜, 'Budget'이면 Text-First 플랜."

**인터랙션**:
- BO 시뮬레이션 자동 재생 (속도 조절 가능)
- Priority 프리셋 변경 또는 바 미세조정 → "Re-optimize" → 새로운 BO 시뮬레이션
  - 내부 weight 변환이 실시간으로 표시됨
- Trial 행 hover → 해당 configuration의 physical plan 하이라이트

---

### D-5 — Results & Comparison (30초)

**핵심 메시지**: "CADENZA는 baseline 대비 대폭 저렴하고, 빠르고, 품질도 좋다."

**화면 구성**:

```
+-------------------------------------------------------+
|  Execution Results                                     |
|                                                        |
|  +-- Metric Cards ----------------------------------+ |
|  |  Quality        Latency         Cost              | |
|  |  0.85           2.8s            $0.03             | |
|  |  (+0.23 vs LLM) (12x faster)   (32x cheaper)     | |
|  +--------------------------------------------------+ |
|                                                        |
|  +-- System Comparison Table ------------------------+ |
|  |           Quality  Latency  Cost                  | |
|  | Naive LLM  0.62    34.1s   $0.96                  | |
|  | LOTUS      0.68    18.4s   $0.72                  | |
|  | CADENZA    0.85     2.8s   $0.03  <-- winner      | |
|  +--------------------------------------------------+ |
|                                                        |
|  +-- Sample Results ---------------------------------+ |
|  | Matched Pairs:                                    | |
|  | [IMG] Adidas Tee  <->  [IMG] Nike Tee             | |
|  | [IMG] Puma Bag    <->  [IMG] Reebok Bag           | |
|  | Score: 0.92            Score: 0.87                | |
|  +--------------------------------------------------+ |
|                                                        |
|  +-- What-if ----------------------------------------+ |
|  | "What if we switch to Budget priority?"           | |
|  | [Try different priority ->]  (back to D-1)        | |
|  +--------------------------------------------------+ |
+-------------------------------------------------------+
```

- **Metric Cards**: 핵심 지표 3개, baseline 대비 개선폭
- **System Comparison**: CADENZA vs Naive LLM vs LOTUS (또는 다른 baseline)
- **Sample Results**: 실제 매칭 결과 (이미지 쌍 + 유사도 점수)
- **What-if**: "다른 priority로 다시 해보기" → D-1로 돌아가는 순환 구조

**인터랙션**:
- 비교 테이블의 시스템 행 hover → 해당 시스템의 approach 간략 설명
- Sample Results 스크롤 → 더 많은 매칭 쌍 확인
- "Try different priority" → D-1로 순환

---

## Design Principles

1. **Progressive Disclosure**: 한 번에 하나의 개념만.
2. **Ah-ha First**: 각 Scene에 명확한 Ah-ha moment.
3. **Intro =/= Demo**: Intro는 CADENZA 아이디어 요약 (영상 전용). Demo는 인터랙티브 체험 (논문에 기술).
4. **Full UI, Single Implementation**: UI는 모든 쿼리 타입/데이터셋 지원. mock 데이터는 Q7만 실제 구현.
5. **Drill-Down, Not Scene-Switch**: D-2 → D-3 전환 시, 같은 레이아웃 안에서 logical → physical 변환. D-3 내에서 노드 클릭 → router detail.
6. **BO는 실제 시뮬레이션**: Priority 변경 시 Pareto front 위 이동이 아니라, 탐색 과정 자체를 다시 실행.
7. **Visual Consistency**: 연산자 카테고리 색상 전체 일관 (Structural=blue, Attributive=purple, Associative=teal, Latent=gray).
8. **5-Minute Pacing**: Intro ~100초 (3 scenes), Demo ~3분.
9. **Circular Flow**: D-5 → D-1 순환 (priority 변경 → 재최적화) 가능.
10. **Intuitive Priority UI**: raw weight (w_q/w_l/w_c) 대신 프리셋 버튼 + 5칸 바를 1차 인터페이스로 제공. 내부 매핑은 투명하게 표시하되 강조하지 않음. Advanced 토글로 파워 유저도 수용.
11. **Validation 투명성**: BO 시작 전 validation set 구성 과정 (200 tuples 샘플링 + oracle LLM proxy labeling)을 명시적으로 보여줌. 사용자가 수동 라벨링하는 것이 아님을 명확히.

---

## 데이터 준비

- **원본**: SemBench E-Commerce → Fashion Product Images (Kaggle)
- **다운로드**: `/tmp/sembench`에 clone 후 `download.py --download-from-drive --scale-factor 100`
- **데모용**: 다운로드 완료 후 샘플 20-30개 추출 → `demo/data/`에 이미지 + 메타데이터 저장
- **포맷**: JSON (메타데이터) + JPG (이미지 썸네일)

---

## 논문 Section 3 매핑

Demo paper의 Section 3 (Demonstration Scenarios)에서 기술할 내용과 Demo Scene의 대응:

| 논문 기술 | Demo Scene | 설명 |
|----------|-----------|------|
| 데이터셋 소개 + 쿼리 예시 | D-1 | E-Commerce 데이터셋 + Q7 쿼리 소개 |
| Logical plan 생성 과정 | D-2 | 3개 plan 생성 + DAG 시각화 |
| Physical compilation + routing | D-3 | Operator별 physical implementation + router 분배 |
| Multi-objective optimization | D-4 | BO 시뮬레이션 + weight 조절 |
| 결과 비교 | D-5 | Baseline 대비 성능 + sample results |

**논문에서 강조할 핵심 Figure**:
- Figure 1: System Architecture (Research Track 간소화)
- Table 1: TxRA 핵심 오퍼레이터 (대표적인 것만)
- Figure 2: Demo UI — D-2/D-3 화면 (Logical/Physical plan 시각화)
- Figure 3: Demo UI — D-4 화면 (BO 시뮬레이션 + weight 조절)
