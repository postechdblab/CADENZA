from dataclasses import dataclass


@dataclass(frozen=True)
class TaskSpec:
    category: str  # HF top-level slug  e.g. "token-classification"
    task: str      # sub-task within category  e.g. "ner"
    variant: str   # quality / size / domain variant  e.g. "default", "small"

    def __str__(self) -> str:
        return f"{self.category}/{self.task}/{self.variant}"

    def __repr__(self) -> str:
        return f"TaskSpec({self.category!r}, {self.task!r}, {self.variant!r})"


# ─── NLP ──────────────────────────────────────────────────────────────────────

class TextGeneration:
    """LLM text generation. variant = quality tier."""
    default = TaskSpec("text-generation", "general", "default")
    strong  = TaskSpec("text-generation", "general", "strong")
    fast    = TaskSpec("text-generation", "general", "fast")


class TextEmbedding:
    """Text embedding / feature extraction. variant = language coverage."""
    default      = TaskSpec("text-embedding", "general", "default")
    english      = TaskSpec("text-embedding", "general", "english")
    multilingual = TaskSpec("text-embedding", "general", "multilingual")
    bge_m3       = TaskSpec("text-embedding", "general", "bge-m3")


class TokenClassification:
    """Token-level labeling. Nested class = sub-task, variant = specialisation."""

    class NER:
        """Named entity recognition."""
        default      = TaskSpec("token-classification", "ner", "default")
        gliner       = TaskSpec("token-classification", "ner", "gliner")
        biomedical   = TaskSpec("token-classification", "ner", "biomedical")
        disease      = TaskSpec("token-classification", "ner", "disease")

    class Coref:
        """Coreference resolution."""
        default = TaskSpec("token-classification", "coref", "default")

    class Keyphrase:
        """Keyphrase extraction."""
        default = TaskSpec("token-classification", "keyphrase", "default")


class TextClassification:
    """Sequence-level classification. Nested class = sub-task."""

    class NLI:
        """Natural language inference (entailment)."""
        default = TaskSpec("text-classification", "nli", "default")

    class ZeroShot:
        """Zero-shot classification via NLI backbone."""
        default = TaskSpec("text-classification", "zero-shot", "default")

    class Sentiment:
        """Sentiment analysis. variant = training domain."""
        multilingual = TaskSpec("text-classification", "sentiment", "multilingual")
        twitter      = TaskSpec("text-classification", "sentiment", "twitter")

    class Emotion:
        """Emotion detection. variant = label set."""
        default = TaskSpec("text-classification", "emotion", "default")
        go      = TaskSpec("text-classification", "emotion", "go")

    class Toxic:
        """Toxic / hate-speech detection."""
        default = TaskSpec("text-classification", "toxic", "default")

    class Sarcasm:
        """Sarcasm / irony detection."""
        default = TaskSpec("text-classification", "sarcasm", "default")

    class LanguageDetection:
        """Language identification."""
        default      = TaskSpec("text-classification", "language-detection", "default")
        multilingual = TaskSpec("text-classification", "language-detection", "multilingual")


class Translation:
    """Machine translation. variant = quality tier."""
    default = TaskSpec("translation", "general", "default")


class Summarization:
    """Text summarisation. variant = domain."""
    default = TaskSpec("summarization", "general", "default")
    medical = TaskSpec("summarization", "general", "medical")


class TextRanking:
    """Cross-encoder ranking / similarity. Nested class = sub-task."""

    class Reranking:
        """Passage re-ranking (query vs. document)."""
        default      = TaskSpec("text-ranking", "reranking", "default")
        multilingual = TaskSpec("text-ranking", "reranking", "multilingual")

    class STS:
        """Semantic textual similarity (sentence vs. sentence)."""
        default = TaskSpec("text-ranking", "sts", "default")


class GrammarCorrection:
    """Grammar correction (seq2seq text2text). variant = quality tier."""
    default = TaskSpec("text2text-generation", "grammar-correction", "default")
    large   = TaskSpec("text2text-generation", "grammar-correction", "large")


class QuestionAnswering:
    """Extractive reading comprehension."""
    extractive = TaskSpec("question-answering", "general", "extractive")
    tiny       = TaskSpec("question-answering", "general", "tiny")


class TableQA:
    """Table question answering. variant = training benchmark."""
    sqa = TaskSpec("table-question-answering", "general", "sqa")
    wtq = TaskSpec("table-question-answering", "general", "wtq")


class RelationExtraction:
    """Relation extraction (triplet: head, relation, tail). variant = domain."""
    default = TaskSpec("token-classification", "relation-extraction", "default")


class EventExtraction:
    """Event extraction (event type + arguments). variant = domain."""
    default = TaskSpec("token-classification", "event-extraction", "default")


# ─── Vision ───────────────────────────────────────────────────────────────────

class ImageEmbedding:
    """Semantic image embedding (image → dense vector). variant = model."""
    clip = TaskSpec("image-embedding", "general", "clip")


class ImageSimilarity:
    """Image-image semantic similarity via CLIP. variant = model."""
    clip = TaskSpec("image-similarity", "general", "clip")


class VisionLanguage:
    """Vision-language LLMs (image + text → text). variant = quality tier."""
    default = TaskSpec("vision-language", "general", "default")
    strong  = TaskSpec("vision-language", "general", "strong")


class ImageCaptioning:
    """Image-to-text captioning."""
    default = TaskSpec("image-captioning", "general", "default")
    strong  = TaskSpec("image-captioning", "general", "strong")


class VisualQA:
    """Visual question answering."""
    default = TaskSpec("visual-question-answering", "general", "default")
    strong  = TaskSpec("visual-question-answering", "general", "strong")


class ObjectDetection:
    """Object detection. Nested class = detection type, variant = model size."""

    class General:
        """General object detection."""
        nano      = TaskSpec("object-detection", "general", "nano")
        small     = TaskSpec("object-detection", "general", "small")
        medium    = TaskSpec("object-detection", "general", "medium")
        large     = TaskSpec("object-detection", "general", "large")
        xlarge    = TaskSpec("object-detection", "general", "xlarge")
        v11_nano   = TaskSpec("object-detection", "general", "v11-nano")
        v11_small  = TaskSpec("object-detection", "general", "v11-small")
        v11_medium = TaskSpec("object-detection", "general", "v11-medium")

    class Pose:
        """Human pose estimation."""
        nano   = TaskSpec("object-detection", "pose", "nano")
        medium = TaskSpec("object-detection", "pose", "medium")


class ZeroShotObjectDetection:
    """Zero-shot object detection via grounding."""
    default = TaskSpec("zero-shot-object-detection", "general", "default")
    world   = TaskSpec("zero-shot-object-detection", "general", "world")


class ImageSegmentation:
    """Image segmentation / mask generation."""
    default  = TaskSpec("image-segmentation", "general", "default")
    semantic = TaskSpec("image-segmentation", "semantic", "default")


class ImageClassification:
    """Image classification. variant = model size / resolution."""
    base_16  = TaskSpec("image-classification", "general", "base-16")
    base_32  = TaskSpec("image-classification", "general", "base-32")
    large_16 = TaskSpec("image-classification", "general", "large-16")
    base_384 = TaskSpec("image-classification", "general", "base-384")


class OCR:
    """Optical character recognition. Nested class = input type."""

    class Printed:
        """Printed text OCR. variant = model size."""
        base  = TaskSpec("ocr", "printed", "base")
        small = TaskSpec("ocr", "printed", "small")

    class Handwritten:
        """Handwritten text OCR."""
        default = TaskSpec("ocr", "handwritten", "default")

    class Document:
        """Unified document OCR (text, tables, formulas, scene text)."""
        default = TaskSpec("ocr", "document", "default")


class ImageEditing:
    """Instruction-based image editing (image-to-image)."""
    default = TaskSpec("image-editing", "general", "default")


class ZeroShotImageClassification:
    """Zero-shot image classification via CLIP/SigLIP. variant = training data."""
    default   = TaskSpec("zero-shot-image-classification", "general", "default")
    laion     = TaskSpec("zero-shot-image-classification", "general", "laion")
    clip_base = TaskSpec("zero-shot-image-classification", "general", "clip_base")


class DepthEstimation:
    """Monocular depth estimation. variant = model size."""
    small = TaskSpec("depth-estimation", "general", "small")
    base  = TaskSpec("depth-estimation", "general", "base")
    large = TaskSpec("depth-estimation", "general", "large")


class DocumentQA:
    """Document visual question answering."""
    default = TaskSpec("document-question-answering", "general", "default")


# ─── Audio ────────────────────────────────────────────────────────────────────

class SpeechRecognition:
    """Automatic speech recognition. variant = model size."""
    tiny     = TaskSpec("speech-recognition", "general", "tiny")
    base     = TaskSpec("speech-recognition", "general", "base")
    small    = TaskSpec("speech-recognition", "general", "small")
    medium   = TaskSpec("speech-recognition", "general", "medium")
    large_v3 = TaskSpec("speech-recognition", "general", "large-v3")


class AudioClassification:
    """Audio event classification."""
    default = TaskSpec("audio-classification", "general", "default")


class SpeechEmotion:
    """Speech-based emotion recognition."""
    default = TaskSpec("audio-classification", "speech-emotion", "default")


class FaceEmotion:
    """Facial expression / face emotion classification."""
    default = TaskSpec("image-classification", "face-emotion", "default")
