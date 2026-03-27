// ─── CADENZA Demo Mock Data ──────────────────────────────────────────────────

export const OP_CATEGORIES = {
  structural:  { label: 'Structural',  color: '#0071e3', bg: '#e8f1fd' },
  attributive: { label: 'Attributive', color: '#bf5af2', bg: '#f4e8fd' },
  associative: { label: 'Associative', color: '#32ade6', bg: '#e3f4fd' },
  generative:  { label: 'Generative',  color: '#ff9f0a', bg: '#fff3e0' },
  latent:      { label: 'Latent',      color: '#6e6e73', bg: '#f0f0f0' },
  filter:      { label: 'Filter/Scan', color: '#34c759', bg: '#e6f9ec' },
} as const;

export type OpCategory = keyof typeof OP_CATEGORIES;

// ─── DAG types ──────────────────────────────────────────────────────────────
export interface DagNode {
  id: string;
  label: string;
  category: OpCategory;
  desc: string;
}
export interface DagEdge { source: string; target: string; label?: string; }
export interface PlanDef {
  id: string;
  name: string;
  subtitle: string;
  description: string;
  qualityBadge: string;
  costBadge: string;
  latencyBadge: string;
  highlight?: boolean;
  nodes: DagNode[];
  edges: DagEdge[];
}

// ─── Logical Plans (Q7: "visually similar products from competing brands") ──
export const PLANS: Record<string, PlanDef> = {
  planA: {
    id: 'planA',
    name: 'Plan A',
    subtitle: 'Caption + NER + NLI',
    description: 'Caption the image, extract brand (ORG) entities from text via NER, then check if caption entails the brand via NLI.',
    qualityBadge: '0.82',
    costBadge: '$0.37',
    latencyBadge: '~3min',
    nodes: [
      { id: 'scan_img',  label: 'SCAN(images)',  category: 'filter',      desc: 'Read product images' },
      { id: 'scan_desc', label: 'SCAN(desc)',     category: 'filter',      desc: 'Read product descriptions' },
      { id: 'caption',   label: 'OpImgCap',       category: 'generative',  desc: 'Generate image caption' },
      { id: 'ner',       label: 'OpTextNER',      category: 'attributive', desc: 'Extract named entities from description' },
      { id: 'sigma_org', label: 'σ type=ORG',     category: 'filter',      desc: 'Keep only organization (brand) entities' },
      { id: 'nli',       label: 'OpTextNLI',      category: 'associative', desc: 'Does caption entail the brand entity?' },
      { id: 'sigma',     label: 'σ label=Entail ∧ score≥λ', category: 'filter', desc: 'Keep entailment matches above threshold' },
    ],
    edges: [
      { source: 'scan_img', target: 'caption', label: 'image' },
      { source: 'scan_desc', target: 'ner', label: 'desc' },
      { source: 'ner', target: 'sigma_org', label: 'entity, type' },
      { source: 'caption', target: 'nli', label: 'caption' },
      { source: 'sigma_org', target: 'nli', label: 'entity' },
      { source: 'nli', target: 'sigma', label: 'label, score' },
    ],
  },
  planB: {
    id: 'planB',
    name: 'Plan B',
    subtitle: 'OCR + NER + TextSim',
    description: 'Read brand text from image via OCR, extract brand from description via NER, compare brand strings via text similarity.',
    qualityBadge: '0.78',
    costBadge: '$0.58',
    latencyBadge: '~5min',
    nodes: [
      { id: 'scan_img',  label: 'SCAN(images)',  category: 'filter',      desc: 'Read product images' },
      { id: 'scan_desc', label: 'SCAN(desc)',     category: 'filter',      desc: 'Read product descriptions' },
      { id: 'ocr',       label: 'OpImgOCR',       category: 'structural',  desc: 'Extract text from image (logo, labels)' },
      { id: 'ner',       label: 'OpTextNER',      category: 'attributive', desc: 'Extract named entities from description' },
      { id: 'sigma_org', label: 'σ type=ORG',     category: 'filter',      desc: 'Keep only organization (brand) entities' },
      { id: 'txt_sim',   label: 'OpTextSim',      category: 'associative', desc: 'Text similarity between OCR text and brand entity' },
      { id: 'sigma',     label: 'σ score≥λ',      category: 'filter',      desc: 'Similarity threshold' },
    ],
    edges: [
      { source: 'scan_img', target: 'ocr', label: 'image' },
      { source: 'scan_desc', target: 'ner', label: 'desc' },
      { source: 'ner', target: 'sigma_org', label: 'entity, type' },
      { source: 'ocr', target: 'txt_sim', label: 'text' },
      { source: 'sigma_org', target: 'txt_sim', label: 'entity' },
      { source: 'txt_sim', target: 'sigma', label: 'score' },
    ],
  },
  planC: {
    id: 'planC',
    name: 'Plan C',
    subtitle: 'ObjDetect + NER + CrossModal',
    description: 'Detect logo objects in image, extract brand from text via NER, compare logo region with brand entity via cross-modal similarity.',
    qualityBadge: '0.83',
    costBadge: '$0.80',
    highlight: true,
    latencyBadge: '~7min',
    nodes: [
      { id: 'scan_img',  label: 'SCAN(images)',  category: 'filter',      desc: 'Read product images' },
      { id: 'scan_desc', label: 'SCAN(desc)',     category: 'filter',      desc: 'Read product descriptions' },
      { id: 'obj',       label: 'OpImgObj',       category: 'attributive', desc: 'Detect objects in image (including logos)' },
      { id: 'sigma_logo',label: 'σ object=logo',  category: 'filter',      desc: 'Keep only detected logo regions' },
      { id: 'ner',       label: 'OpTextNER',      category: 'attributive', desc: 'Extract named entities from description' },
      { id: 'sigma_org', label: 'σ type=ORG',     category: 'filter',      desc: 'Keep only organization (brand) entities' },
      { id: 'sim',       label: 'OpTxtImgSim',    category: 'associative', desc: 'Cross-modal similarity: brand text ↔ logo region' },
      { id: 'sigma',     label: 'σ score≥λ',      category: 'filter',      desc: 'Similarity threshold' },
    ],
    edges: [
      { source: 'scan_img', target: 'obj', label: 'image' },
      { source: 'obj', target: 'sigma_logo', label: 'object' },
      { source: 'scan_desc', target: 'ner', label: 'desc' },
      { source: 'ner', target: 'sigma_org', label: 'entity, type' },
      { source: 'sigma_logo', target: 'sim', label: 'object' },
      { source: 'sigma_org', target: 'sim', label: 'entity' },
      { source: 'sim', target: 'sigma', label: 'score' },
    ],
  },
};

// ─── Shared plan store (cross-page state for demo) ───────────────────────────
// D2Plans writes to this, D3Physical/D4Optimize read from it.
let _activePlanIds: string[] = [];
let _customPlans: Record<string, PlanDef> = {};

export function setActivePlans(ids: string[], customs: Record<string, PlanDef>) {
  _activePlanIds = ids;
  _customPlans = customs;
}

export function getActivePlanIds(): string[] { return _activePlanIds; }
export function getActivePlans(): Record<string, PlanDef> {
  const all: Record<string, PlanDef> = {};
  _activePlanIds.forEach(id => {
    if (PLANS[id]) all[id] = PLANS[id];
    else if (_customPlans[id]) all[id] = _customPlans[id];
  });
  return all;
}

// ─── Shared physical compilation state ───────────────────────────────────────
export interface PhysicalState {
  disabledBackends: Record<string, Set<number>>; // planId:opLabel → disabled backend indices
  selectedImpl: Record<string, number>;           // planId:opLabel → chosen backend index
  generatedRouters: Record<string, boolean>;       // planId:opLabel → router generated
}

let _physicalState: PhysicalState = {
  disabledBackends: {},
  selectedImpl: {},
  generatedRouters: {},
};

export function setPhysicalState(state: PhysicalState) { _physicalState = state; }
export function getPhysicalState(): PhysicalState { return _physicalState; }

// ─── Shared comparison state (Results → Optimize round-trip) ─────────────────
export interface PrevRunSummary {
  priority: string;
  winnerId: string;
  winnerName: string;
  quality: number;
  latency: number;
  cost: number;
  utility: number;
}

let _comparisonMode = false;
let _prevRun: PrevRunSummary | null = null;

export function enterComparisonMode(prev: PrevRunSummary) { _comparisonMode = true; _prevRun = prev; }
export function exitComparisonMode() { _comparisonMode = false; }
export function isComparisonMode() { return _comparisonMode; }
export function getPrevRun() { return _prevRun; }

// ─── Run history (for cross-run comparison) ──────────────────────────────────
export interface RunRecord {
  id: number;
  priority: string;
  wq: number; wl: number; wc: number;
  trials: Record<string, { trial: number; quality: number; latency: number; cost: number }[]>;
  winners: Record<string, { quality: number; latency: number; cost: number; utility: number }>;
  routing: Record<string, Record<string, number[]>>;  // planId → opLabel → distribution %
  overallWinner: string;
  timestamp: number;
}

let _runHistory: RunRecord[] = [];
let _runCounter = 0;

export function saveRun(run: Omit<RunRecord, "id" | "timestamp">): RunRecord {
  const record = { ...run, id: _runCounter++, timestamp: Date.now() };
  _runHistory.push(record);
  return record;
}
export function getRunHistory(): RunRecord[] { return _runHistory; }
export function clearRunHistory() { _runHistory = []; _runCounter = 0; }

// ─── Physical Operator: Data-Aware Router ────────────────────────────────────
// Each operator has a Data-Aware Router that scores input difficulty [0,1]
// and dispatches rows to the most cost-effective backend implementation.
// Backends range from Specialized (cheap ML models) to General-Purpose (LLMs).
// BO tunes the routing thresholds for optimal quality-cost-latency trade-off.

export interface BackendDef {
  name: string;
  role: 'symbolic' | 'specialized' | 'general_purpose' | 'composite';
  model: string;
  cost: string;
  color: string;
  desc: string;
  code?: string;
}

// Backend family colors (consistent across all operators)
export const BACKEND_COLORS = {
  symbolic: '#34c759',        // green — deterministic rules, cheapest
  specialized: '#ff9f0a',     // orange — compact task-tuned models
  general_purpose: '#ff453a', // red — foundation models (LLMs), most expensive
  composite: '#0071e3',       // blue — multi-stage pipelines
} as const;

export interface RouterSample { text: string; score: number; label: string; }

export interface OperatorRouter {
  title: string;
  desc: string;
  feature: string; // what the router_fn scores on
  backends: BackendDef[];
  samples: RouterSample[];
}

export const OPERATOR_ROUTERS: Record<string, OperatorRouter> = {
  OpTextSum: {
    title: 'Text Summarization',
    desc: 'Condenses HTML product description into clean summary. Router scores by HTML complexity.',
    feature: 'html_tag_count · text_length · has_structured_list',
    backends: [
      { name: 'Regex Strip', role: 'symbolic', model: 'Python re + BeautifulSoup', cost: '$0.000', color: '#34c759', desc: 'Strip HTML tags, keep text content', code: 'text = re.sub(r"<[^>]+>", " ", html).strip()' },
      { name: 'BART Summarizer', role: 'specialized', model: 'facebook/bart-large-cnn', cost: '$0.004', color: '#ff9f0a', desc: 'Abstractive summarization model', code: 'summary = bart_model(text, max_length=80)' },
      { name: 'GPT-4', role: 'general_purpose', model: 'GPT-4', cost: '$0.020', color: '#ff453a', desc: 'LLM summarization for complex HTML', code: '"Summarize this product description in one sentence, focusing on visual attributes."' },
    ],
    samples: [
      { text: '"<p>Black polo shirt...</p>"', score: 0.90, label: 'Simple HTML → Regex Strip' },
      { text: '"<p><strong>Composition</strong><br/>..."', score: 0.50, label: 'Structured HTML → BART' },
      { text: '"<p style=\\"...\\">nested <span>...</span>"', score: 0.15, label: 'Complex → GPT-4' },
    ],
  },
  OpTextKeyphrase: {
    title: 'Keyphrase Extraction',
    desc: 'Extracts visual keyphrases from product description. Router scores by text structure.',
    feature: 'text_length · html_depth · attribute_density',
    backends: [
      { name: 'TF-IDF Extract', role: 'symbolic', model: 'sklearn TfidfVectorizer', cost: '$0.000', color: '#34c759', desc: 'Statistical keyphrase extraction', code: 'keyphrases = tfidf_top_k(text, k=5)' },
      { name: 'KeyBERT', role: 'specialized', model: 'KeyBERT (all-MiniLM)', cost: '$0.003', color: '#ff9f0a', desc: 'Embedding-based keyphrase extraction', code: 'keyphrases = keybert.extract(text, top_n=5)' },
      { name: 'GPT-4', role: 'general_purpose', model: 'GPT-4', cost: '$0.018', color: '#ff453a', desc: 'LLM extracts visual attributes from noisy HTML', code: '"Extract the 5 most visually distinctive attributes from this product description."' },
    ],
    samples: [
      { text: '"Black running shoe, mesh upper"', score: 0.92, label: 'Clear attributes → TF-IDF' },
      { text: '"Premium athletic apparel with..."', score: 0.48, label: 'Implicit → KeyBERT' },
      { text: '"<p>KineticFit sure-Fit panels..."', score: 0.12, label: 'Technical HTML → GPT-4' },
    ],
  },
  OpTextNER: {
    title: 'Named Entity Recognition',
    desc: 'Extracts brand/org entities. Router scores by brand signal strength in text.',
    feature: 'word_count · has_brand_keyword · capitalization_ratio',
    backends: [
      { name: 'Regex Match', role: 'symbolic', model: 'Python re (FnBackend)', cost: '$0.000', color: '#34c759', desc: 'Known brand name pattern matching', code: 're.findall(r"\\b(Nike|Adidas|Puma|Reebok|FILA)\\b", text)' },
      { name: 'BERT-NER', role: 'specialized', model: 'dslim/bert-base-NER', cost: '$0.003', color: '#ff9f0a', desc: 'Token classification NER model', code: 'pipe = pipeline("ner", model="dslim/bert-base-NER")' },
      { name: 'GPT-4', role: 'general_purpose', model: 'GPT-4', cost: '$0.021', color: '#ff453a', desc: 'LLM entity extraction', code: '"Extract all brand entities from: {text}"' },
    ],
    samples: [
      { text: '"Adidas Men Black Tshirt"', score: 0.95, label: 'Explicit brand → Regex' },
      { text: '"Premium athletic apparel..."', score: 0.50, label: 'Implicit → BERT-NER' },
      { text: '"Artisan handcrafted..."', score: 0.10, label: 'No signal → GPT-4' },
    ],
  },
  OpTextCls: {
    title: 'Text Classification',
    desc: 'Classifies text into labels. Router scores by label confidence.',
    feature: 'segment_len · lexical_diversity',
    backends: [
      { name: 'Keyword Lookup', role: 'symbolic', model: 'Python dict (FnBackend)', cost: '$0.000', color: '#34c759', desc: 'Known keyword-to-label mapping', code: 'LABEL_MAP = {"Nike": "sport", "Gucci": "luxury", ...}' },
      { name: 'BART Zero-Shot', role: 'specialized', model: 'facebook/bart-large-mnli', cost: '$0.003', color: '#ff9f0a', desc: 'Zero-shot classification', code: 'pipe = pipeline("zero-shot-classification", model="bart-large-mnli")' },
      { name: 'GPT-4', role: 'general_purpose', model: 'GPT-4', cost: '$0.021', color: '#ff453a', desc: 'LLM classification', code: '"Classify into [{labels}]: {text}"' },
    ],
    samples: [
      { text: '"Nike" → sport', score: 0.95, label: 'Known brand → Keyword' },
      { text: '"All Saints" → ?', score: 0.48, label: 'Ambiguous → BART' },
      { text: '"Maison Margiela"', score: 0.12, label: 'Niche → GPT-4' },
    ],
  },
  OpTextRel: {
    title: 'Relation Extraction',
    desc: 'Extracts semantic triples. Router scores by entity pair familiarity.',
    feature: 'entity_count · pair_co_occurrence',
    backends: [
      { name: 'Lookup Table', role: 'symbolic', model: 'Python set (FnBackend)', cost: '$0.000', color: '#34c759', desc: 'Known competition pair lookup', code: 'COMPETITORS = {("Nike","Adidas"), ("Puma","Reebok"), ...}' },
      { name: 'REBEL', role: 'specialized', model: 'Babelscape/rebel-large', cost: '$0.004', color: '#ff9f0a', desc: 'Seq2seq relation extraction', code: 'triplets = rebel_model(text)' },
      { name: 'GPT-4', role: 'general_purpose', model: 'GPT-4', cost: '$0.024', color: '#ff453a', desc: 'LLM relation reasoning', code: '"What is the relationship between {A} and {B}?"' },
    ],
    samples: [
      { text: 'Nike vs Adidas', score: 0.97, label: 'Known pair → Lookup' },
      { text: 'Puma vs FILA', score: 0.55, label: 'Known brands → REBEL' },
      { text: 'Doodle vs Myntra', score: 0.08, label: 'Obscure → GPT-4' },
    ],
  },
  OpImgEmbed: {
    title: 'Image Embedding',
    desc: 'Embeds product image into vector. Single backend, no routing needed.',
    feature: 'N/A',
    backends: [
      { name: 'CLIP ViT-L', role: 'specialized', model: 'openai/clip-vit-large-patch14', cost: '$0.005', color: '#0071e3', desc: 'CLIP image encoder', code: 'embedding = clip_model.get_image_features(img)' },
    ],
    samples: [
      { text: 'Any product image', score: 0.5, label: 'All rows → CLIP' },
    ],
  },
  OpImgPairScore: {
    title: 'Image Pair Scoring',
    desc: 'Scores visual similarity between image pairs. Router scores by embedding distance.',
    feature: 'embedding_l2_distance · category_match',
    backends: [
      { name: 'Histogram Dist', role: 'symbolic', model: 'OpenCV histogram (FnBackend)', cost: '$0.000', color: '#34c759', desc: 'Color histogram distance', code: 'score = cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL)' },
      { name: 'CLIP Cosine', role: 'specialized', model: 'CLIP cosine similarity', cost: '$0.001', color: '#ff9f0a', desc: 'Semantic embedding comparison', code: 'score = cosine_similarity(embed_a, embed_b)' },
      { name: 'GPT-4V', role: 'general_purpose', model: 'GPT-4V', cost: '$0.030', color: '#ff453a', desc: 'Visual reasoning', code: '"Rate visual similarity 0-1 for these products."' },
    ],
    samples: [
      { text: 'Same product, diff color', score: 0.96, label: 'Similar → CLIP' },
      { text: 'Same category, diff style', score: 0.57, label: 'Moderate → threshold' },
      { text: 'Different categories', score: 0.11, label: 'Dissimilar → GPT-4V' },
    ],
  },
  OpImgOCR: {
    title: 'Image OCR',
    desc: 'Extracts text from product image — reads brand logos, labels, tags.',
    feature: 'image_clarity · text_region_count · font_complexity',
    backends: [
      { name: 'Tesseract', role: 'symbolic', model: 'tesseract-ocr', cost: '$0.000', color: '#34c759', desc: 'Open-source OCR engine', code: 'text = pytesseract.image_to_string(img)' },
      { name: 'EasyOCR', role: 'specialized', model: 'JaidedAI/EasyOCR', cost: '$0.002', color: '#ff9f0a', desc: 'Deep learning OCR with multi-language support', code: 'results = easyocr.Reader(["en"]).readtext(img)' },
      { name: 'GPT-4V', role: 'general_purpose', model: 'GPT-4V', cost: '$0.030', color: '#ff453a', desc: 'LLM reads text from complex/stylized logos', code: '"Read all visible text and brand names in this image."' },
    ],
    samples: [
      { text: 'Clear printed text on label', score: 0.95, label: 'Easy → Tesseract' },
      { text: 'Stylized brand logo', score: 0.45, label: 'Medium → EasyOCR' },
      { text: 'Embossed/subtle branding', score: 0.10, label: 'Hard → GPT-4V' },
    ],
  },
  OpImgObj: {
    title: 'Object Detection',
    desc: 'Detects objects in product image — identifies logos, tags, product components.',
    feature: 'image_complexity · object_count · edge_density',
    backends: [
      { name: 'YOLOv8', role: 'specialized', model: 'ultralytics/yolov8n', cost: '$0.003', color: '#ff9f0a', desc: 'Fast real-time object detection', code: 'boxes = YOLO("yolov8n.pt")(img).boxes' },
      { name: 'Grounding DINO', role: 'specialized', model: 'IDEA-Research/grounding-dino', cost: '$0.008', color: '#0071e3', desc: 'Open-vocabulary object detection with text prompts', code: 'boxes = grounding_dino(img, "brand logo")' },
      { name: 'GPT-4V', role: 'general_purpose', model: 'GPT-4V', cost: '$0.030', color: '#ff453a', desc: 'Visual reasoning for subtle/unusual objects', code: '"Identify and locate all brand logos in this image."' },
    ],
    samples: [
      { text: 'Prominent logo on white bg', score: 0.92, label: 'Clear → YOLO' },
      { text: 'Small logo on patterned fabric', score: 0.50, label: 'Medium → Grounding DINO' },
      { text: 'Embossed/hidden branding', score: 0.12, label: 'Subtle → GPT-4V' },
    ],
  },
  OpImgRegion: {
    title: 'Image Region Segmentation',
    desc: 'Segments image into regions. Router scores by scene complexity.',
    feature: 'resolution · edge_density',
    backends: [
      { name: 'YOLOv8', role: 'specialized', model: 'ultralytics/yolov8n', cost: '$0.004', color: '#ff9f0a', desc: 'Object detection', code: 'boxes = YOLO("yolov8n.pt")(img).boxes' },
      { name: 'SAM', role: 'general_purpose', model: 'facebook/sam-vit-huge', cost: '$0.028', color: '#ff453a', desc: 'Segment Anything', code: 'masks = sam_predictor.generate(img)' },
    ],
    samples: [
      { text: 'White bg product', score: 0.91, label: 'Simple → YOLO' },
      { text: 'Lifestyle scene', score: 0.52, label: 'Moderate → YOLO' },
      { text: 'Cluttered display', score: 0.09, label: 'Complex → SAM' },
    ],
  },
  OpTextQA: {
    title: 'Question Answering',
    desc: 'Answers questions over text. Router scores by answer extractability.',
    feature: 'context_length · answer_span_likelihood',
    backends: [
      { name: 'Pattern Extract', role: 'symbolic', model: 'Python re (FnBackend)', cost: '$0.000', color: '#34c759', desc: 'Regex-based answer extraction', code: 'match = re.search(r"brand[:\\s]+(\\w+)", text)' },
      { name: 'Extractive QA', role: 'specialized', model: 'distilbert-squad', cost: '$0.004', color: '#ff9f0a', desc: 'Span extraction QA', code: 'pipe = pipeline("question-answering", model="distilbert-squad")' },
      { name: 'GPT-4', role: 'general_purpose', model: 'GPT-4', cost: '$0.024', color: '#ff453a', desc: 'Open-ended reasoning', code: '"Answer: {question}\\nContext: {text}"' },
    ],
    samples: [
      { text: '"What brand?" + "Nike Dri-FIT"', score: 0.90, label: 'Extractable → QA model' },
      { text: '"What brand?" + "premium..."', score: 0.48, label: 'Indirect → threshold' },
      { text: '"Are they competitors?"', score: 0.12, label: 'Reasoning → GPT-4' },
    ],
  },
  OpImgSim: {
    title: 'Image Similarity',
    desc: 'Computes similarity between text and image embeddings in shared CLIP space.',
    feature: 'embedding_distance',
    backends: [
      { name: 'Cosine Sim', role: 'symbolic', model: 'numpy (FnBackend)', cost: '$0.000', color: '#34c759', desc: 'Direct cosine similarity', code: 'score = np.dot(v1, v2) / (norm(v1) * norm(v2))' },
      { name: 'GPT-4V', role: 'general_purpose', model: 'GPT-4V', cost: '$0.030', color: '#ff453a', desc: 'Visual reasoning for ambiguous cases', code: '"Rate similarity 0-1 between this text and image."' },
    ],
    samples: [
      { text: 'High cosine similarity', score: 0.95, label: 'Obvious match → Cosine' },
      { text: 'Moderate similarity', score: 0.50, label: 'Threshold-dependent' },
      { text: 'Low similarity', score: 0.10, label: 'Non-match → GPT-4V verify' },
    ],
  },
  OpTxtImgSim: {
    title: 'Text-Image Similarity',
    desc: 'Cross-modal similarity between brand text entity and detected logo image region in CLIP space.',
    feature: 'embedding_distance · text_length · region_clarity',
    backends: [
      { name: 'CLIP Cosine', role: 'symbolic', model: 'CLIP ViT-L (FnBackend)', cost: '$0.001', color: '#34c759', desc: 'Encode text + crop region in CLIP space, cosine sim', code: 'score = cosine(clip_text(brand), clip_image(logo_crop))' },
      { name: 'SigLIP', role: 'specialized', model: 'google/siglip-base', cost: '$0.003', color: '#ff9f0a', desc: 'Sigmoid-calibrated text-image matching', code: 'score = siglip(brand_text, logo_crop)' },
      { name: 'GPT-4V', role: 'general_purpose', model: 'GPT-4V', cost: '$0.030', color: '#ff453a', desc: 'Visual reasoning: does this logo match the brand?', code: '"Does this logo region match the brand {entity}? Rate 0-1."' },
    ],
    samples: [
      { text: '"Nike" ↔ swoosh logo', score: 0.95, label: 'Iconic logo → CLIP' },
      { text: '"Puma" ↔ cat logo', score: 0.55, label: 'Stylized → SigLIP' },
      { text: '"Arrow" ↔ small embossed tag', score: 0.10, label: 'Subtle → GPT-4V' },
    ],
  },
  OpImgCap: {
    title: 'Image Captioning',
    desc: 'Generates descriptive caption from product image.',
    feature: 'image_complexity · detail_level',
    backends: [
      { name: 'BLIP-2', role: 'specialized', model: 'Salesforce/blip2-opt-2.7b', cost: '$0.005', color: '#ff9f0a', desc: 'Fast image captioning', code: 'caption = blip2_model.generate(image)' },
      { name: 'GPT-4V', role: 'general_purpose', model: 'GPT-4V', cost: '$0.030', color: '#ff453a', desc: 'Detailed visual description', code: '"Describe this product image in detail."' },
    ],
    samples: [
      { text: 'Simple product on white bg', score: 0.90, label: 'Clear → BLIP-2' },
      { text: 'Complex lifestyle scene', score: 0.30, label: 'Detailed → GPT-4V' },
    ],
  },
  OpImgVQA: {
    title: 'Visual Question Answering',
    desc: 'Answers questions about the image content.',
    feature: 'question_complexity · visual_clarity',
    backends: [
      { name: 'BLIP-2 VQA', role: 'specialized', model: 'Salesforce/blip2-opt-2.7b', cost: '$0.005', color: '#ff9f0a', desc: 'Fast VQA', code: 'answer = blip2_model.generate(image, question)' },
      { name: 'GPT-4V', role: 'general_purpose', model: 'GPT-4V', cost: '$0.030', color: '#ff453a', desc: 'Complex visual reasoning', code: '"Look at this image and answer: {question}"' },
    ],
    samples: [
      { text: 'Simple yes/no question', score: 0.85, label: 'Easy → BLIP-2' },
      { text: 'Complex reasoning needed', score: 0.15, label: 'Hard → GPT-4V' },
    ],
  },
  OpTextEmbed: {
    title: 'Text Embedding',
    desc: 'Encodes text into vector representation. Single backend.',
    feature: 'N/A',
    backends: [
      { name: 'MiniLM', role: 'specialized', model: 'all-MiniLM-L6-v2', cost: '$0.001', color: '#0071e3', desc: 'Sentence embedding', code: 'embedding = model.encode(text)' },
    ],
    samples: [
      { text: 'Any text input', score: 0.5, label: 'All rows → MiniLM' },
    ],
  },
  OpTextNLI: {
    title: 'Natural Language Inference',
    desc: 'Determines inference relationship between two texts.',
    feature: 'text_pair_complexity · overlap',
    backends: [
      { name: 'String Match', role: 'symbolic', model: 'Python (FnBackend)', cost: '$0.000', color: '#34c759', desc: 'Exact/normalized string match', code: 'match = normalize(a) == normalize(b)' },
      { name: 'DeBERTa NLI', role: 'specialized', model: 'cross-encoder/nli-deberta-v3-base', cost: '$0.003', color: '#ff9f0a', desc: 'NLI classification', code: 'label = nli_model(premise, hypothesis)' },
      { name: 'GPT-4', role: 'general_purpose', model: 'GPT-4', cost: '$0.021', color: '#ff453a', desc: 'Complex entailment reasoning', code: '"Does {A} entail {B}? Answer: entailment/contradiction/neutral"' },
    ],
    samples: [
      { text: 'Identical attributes', score: 0.95, label: 'Exact → String Match' },
      { text: 'Similar but not identical', score: 0.50, label: 'Close → DeBERTa' },
      { text: 'Ambiguous relationship', score: 0.10, label: 'Complex → GPT-4' },
    ],
  },
  OpTextSim: {
    title: 'Text Similarity',
    desc: 'Symmetric sentence-pair similarity score.',
    feature: 'text_length · vocabulary_overlap',
    backends: [
      { name: 'TF-IDF Cosine', role: 'symbolic', model: 'sklearn (FnBackend)', cost: '$0.000', color: '#34c759', desc: 'Bag-of-words similarity', code: 'score = cosine_similarity(tfidf(a), tfidf(b))' },
      { name: 'STS CrossEncoder', role: 'specialized', model: 'cross-encoder/stsb-roberta-base', cost: '$0.003', color: '#ff9f0a', desc: 'Semantic text similarity', code: 'score = sts_model.predict([(a, b)])' },
      { name: 'GPT-4', role: 'general_purpose', model: 'GPT-4', cost: '$0.021', color: '#ff453a', desc: 'Semantic reasoning', code: '"Rate similarity 0-1 between these texts."' },
    ],
    samples: [
      { text: 'High word overlap', score: 0.92, label: 'Obvious → TF-IDF' },
      { text: 'Paraphrased content', score: 0.50, label: 'Semantic → CrossEncoder' },
      { text: 'Different phrasing, same meaning', score: 0.15, label: 'Complex → GPT-4' },
    ],
  },
  OpImgCls: {
    title: 'Image Classification',
    desc: 'Classifies image into predefined categories.',
    feature: 'image_clarity · category_ambiguity',
    backends: [
      { name: 'CLIP Zero-shot', role: 'symbolic', model: 'openai/clip-vit-large-patch14', cost: '$0.001', color: '#34c759', desc: 'Zero-shot classification', code: 'label = clip_classify(image, candidate_labels)' },
      { name: 'ResNet FT', role: 'specialized', model: 'Fine-tuned ResNet', cost: '$0.003', color: '#ff9f0a', desc: 'Fine-tuned image classifier', code: 'label = resnet_model(image)' },
      { name: 'GPT-4V', role: 'general_purpose', model: 'GPT-4V', cost: '$0.030', color: '#ff453a', desc: 'Visual reasoning for ambiguous images', code: '"Classify this product image into [{labels}]."' },
    ],
    samples: [
      { text: 'Clear product photo', score: 0.92, label: 'Obvious → CLIP' },
      { text: 'Ambiguous product', score: 0.45, label: 'Moderate → ResNet' },
      { text: 'Obscured/unusual item', score: 0.10, label: 'Hard → GPT-4V' },
    ],
  },
  OpTextSplit: {
    title: 'Text Segmentation',
    desc: 'Segments long text into chunks. Router scores by structural complexity.',
    feature: 'text_length · delimiter_count · nesting_depth',
    backends: [
      { name: 'Regex Split', role: 'specialized', model: 'Python re (FnBackend)', cost: '$0.000', color: '#34c759', desc: 'Delimiter-based splitting', code: 'segments = re.split(r"[;|\\n]", text)' },
      { name: 'GPT-4', role: 'general_purpose', model: 'GPT-4', cost: '$0.018', color: '#ff453a', desc: 'Deep structural parsing', code: '"Segment this JSON into meaningful fields: {text}"' },
    ],
    samples: [
      { text: '"Brand: Nike; Color: Black"', score: 0.94, label: 'Clean → Regex' },
      { text: '"material_comp: 60%..."', score: 0.44, label: 'Semi-structured → Regex' },
      { text: '"{nested:{deep:...}}"', score: 0.08, label: 'Complex → GPT-4' },
    ],
  },
  // ─── Competitor Single Operators ─────────────────────────────────────────
  SemJoin: {
    title: 'Semantic Join (Single Operator)',
    desc: 'Monolithic semantic join — no decomposition into sub-tasks.',
    feature: 'N/A (single operator)',
    backends: [
      { name: 'LLM-based', role: 'general_purpose', model: 'GPT-4V', cost: '$0.060', color: '#ff453a', desc: 'LLM evaluates each pair end-to-end', code: '"Does this description match this image? Rate 0-1."' },
      { name: 'Embedding-based', role: 'specialized', model: 'openai/clip-vit-large-patch14', cost: '$0.002', color: '#ff9f0a', desc: 'Cross-modal embedding similarity', code: 'score = cosine(clip_text(desc), clip_image(img))' },
      { name: 'LLM-Cascades', role: 'composite', model: 'LLM chain with early-stop', cost: '$0.025', color: '#0071e3', desc: 'Sequential LLM calls with early termination on confident results', code: 'if llm_quick(pair) > θ₁: accept\nelif llm_quick(pair) < θ₂: reject\nelse: llm_full(pair)\n# θ₁, θ₂ determined by optimization' },
      { name: 'LLM-Embedding-Cascades', role: 'composite', model: 'CLIP → GPT-4V fallback', cost: '$0.015', color: '#5856d6', desc: 'Embedding pre-filter + LLM verification for uncertain pairs', code: 'if clip_score > θ₁: accept\nelif clip_score < θ₂: reject\nelse: gpt4v_verify(desc, img)\n# θ₁, θ₂ determined by optimization' },
    ],
    samples: [
      { text: 'Obvious match', score: 0.95, label: 'Easy → CLIP' },
      { text: 'Ambiguous pair', score: 0.50, label: 'Medium → Cascade' },
      { text: 'Subtle mismatch', score: 0.10, label: 'Hard → GPT-4V' },
    ],
  },
  SemFilter: {
    title: 'Semantic Filter (Single Operator)',
    desc: 'Monolithic semantic filter — no decomposition.',
    feature: 'N/A (single operator)',
    backends: [
      { name: 'LLM-based', role: 'general_purpose', model: 'GPT-4V', cost: '$0.030', color: '#ff453a', desc: 'LLM evaluates each row end-to-end', code: '"Does this row match the condition? Yes/No."' },
      { name: 'Embedding-based', role: 'specialized', model: 'openai/clip-vit-large-patch14', cost: '$0.001', color: '#ff9f0a', desc: 'Zero-shot classification via embeddings', code: 'score = clip_classify(input, [condition, "not " + condition])' },
      { name: 'LLM-Cascades', role: 'composite', model: 'LLM chain with early-stop', cost: '$0.012', color: '#0071e3', desc: 'Sequential LLM calls with early termination', code: 'if llm_quick(row) > θ₁: accept\nelse: llm_full(row)\n# θ₁ determined by optimization' },
      { name: 'LLM-Embedding-Cascades', role: 'composite', model: 'CLIP → GPT-4V fallback', cost: '$0.008', color: '#5856d6', desc: 'Embedding pre-filter + LLM for uncertain rows', code: 'if clip_score > θ₁: accept\nelse: gpt4v_verify(row)\n# θ₁ determined by optimization' },
    ],
    samples: [
      { text: 'Clear match', score: 0.92, label: 'Easy → CLIP' },
      { text: 'Borderline', score: 0.50, label: 'Medium → Cascade' },
      { text: 'Complex condition', score: 0.15, label: 'Hard → GPT-4V' },
    ],
  },
};

export const NON_ROUTABLE_OPS = new Set([
  'SCAN(desc)', 'SCAN(images)', 'SCAN', 'σ price≤500', 'σ score≥λ', 'σ sim≥λ', 'σ answer=Yes', 'TopK',
  'σ type=ORG', 'σ object=logo', 'σ label=Entail ∧ score≥λ',
  'γ AVG(score)',
]);

// ─── BO Trials ──────────────────────────────────────────────────────────────
export interface BOTrial {
  trial: number; quality: number; latency: number; cost: number; utility: number; plan: string; config: string;
}

export function generateBOTrials(wq: number, wl: number, wc: number): BOTrial[] {
  const trials: BOTrial[] = [];
  const plans = ['A', 'B', 'C'];
  const bases = [
    { q: 0.82, l: 1.8, c: 0.00185 },
    { q: 0.78, l: 2.2, c: 0.0029 },
    { q: 0.83, l: 1.4, c: 0.004 },
  ];

  for (let i = 0; i < 20; i++) {
    const pi = i % 3;
    const b = bases[pi];
    const noise = () => (Math.random() - 0.5) * 0.12;
    const q = Math.max(0, Math.min(1, b.q + noise() * (1 - i / 25)));
    const l = Math.max(0.5, b.l + noise() * 8 * (1 - i / 30));
    const c = Math.max(0.005, b.c + noise() * 0.05 * (1 - i / 30));
    const u = wq * q - wl * (l / 10) - wc * (c / 0.1);
    trials.push({
      trial: i + 1,
      quality: +q.toFixed(3),
      latency: +l.toFixed(1),
      cost: +c.toFixed(3),
      utility: +u.toFixed(3),
      plan: `Plan ${plans[pi]}`,
      config: `v${Math.floor(i / 3) + 1}`,
    });
  }
  return trials.sort((a, b) => a.trial - b.trial);
}

// ─── Priority Presets ───────────────────────────────────────────────────────
export const PRIORITY_PRESETS = [
  { id: 'quality', label: 'Quality First', wq: 1.0, wl: 0.2, wc: 0.1, bars: [5, 2, 1] },
  { id: 'balanced', label: 'Balanced', wq: 1.0, wl: 0.4, wc: 0.3, bars: [4, 3, 2] },
  { id: 'budget', label: 'Budget', wq: 0.6, wl: 0.4, wc: 1.0, bars: [3, 4, 5] },
  { id: 'custom', label: 'Custom', wq: 1.0, wl: 0.4, wc: 0.3, bars: [0, 0, 0] },
] as const;

// ─── Comparison Metrics ─────────────────────────────────────────────────────
export const METRICS = [
  { label: 'Naive LLM', quality: 0.64, latency: 34.1, cost: 0.96 },
  { label: 'LOTUS',     quality: 0.72, latency: 18.4, cost: 0.72 },
  { label: 'CADENZA',   quality: 0.89, latency: 3.1,  cost: 0.05, winner: true },
];

// ─── Query Presets ──────────────────────────────────────────────────────────
export interface QueryPreset {
  id: string; operator: string; intent: string; dataset: string; columns: string[]; implemented: boolean; rightColumns?: string[];
}

export const QUERY_PRESETS: QueryPreset[] = [
  { id: 'q1', operator: 'SemFilter', intent: 'Find backpacks from Reebok', dataset: 'E-Commerce Fashion', columns: ['productDisplayName', 'productDescriptors'], implemented: false },
  { id: 'q2', operator: 'SemFilter', intent: 'Find black running shoes with white soles and no visible logo', dataset: 'E-Commerce Fashion', columns: ['productImage'], implemented: false },
  { id: 'q3', operator: 'SemMap', intent: 'Extract brand name from description', dataset: 'E-Commerce Fashion', columns: ['productDisplayName', 'productDescriptors'], implemented: false },
];

export const PLAN_COLORS: Record<string, string> = {
  planA: '#0071e3',
  planB: '#bf5af2',
  planC: '#34c759',
};
