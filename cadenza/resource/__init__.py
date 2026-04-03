"""cadenza.resource: ML tool registry and resource system."""
from cadenza.resource.base_resource import (
    BaseAPIResource,
    BaseResource,
    DictCompatibleModel,
)
from cadenza.resource.bridges import (
    EmbResourceInput,
    EmbResourceOutput,
    EmbeddingAdapterResource,
    LLMAdapterResource,
    LLMResourceInput,
    LLMResourceOutput,
)
from cadenza.resource.resource_manager import (
    CostProfile,
    CostTracker,
    GpuRoundRobinAllocator,
    ResourceManager,
    ResourceRole,
)
from cadenza.resource.tasks import (
    TaskSpec,
    # NLP
    TextGeneration,
    TextEmbedding,
    TokenClassification,
    TextClassification,
    Translation,
    Summarization,
    TextRanking,
    GrammarCorrection,
    QuestionAnswering,
    RelationExtraction,
    # Vision
    VisionLanguage,
    ImageCaptioning,
    VisualQA,
    ObjectDetection,
    ZeroShotObjectDetection,
    ImageSegmentation,
    ImageClassification,
    OCR,
    ImageEditing,
    ZeroShotImageClassification,
    DepthEstimation,
    DocumentQA,
    # Audio
    SpeechRecognition,
    AudioClassification,
)

__all__ = [
    # base
    "BaseResource",
    "BaseAPIResource",
    "DictCompatibleModel",
    # bridges
    "LLMAdapterResource",
    "LLMResourceInput",
    "LLMResourceOutput",
    "EmbeddingAdapterResource",
    "EmbResourceInput",
    "EmbResourceOutput",
    # manager
    "ResourceManager",
    "ResourceRole",
    "GpuRoundRobinAllocator",
    "CostTracker",
    "CostProfile",
    # tasks — TaskSpec + category classes
    "TaskSpec",
    "TextGeneration",
    "TextEmbedding",
    "TokenClassification",
    "TextClassification",
    "Translation",
    "Summarization",
    "TextRanking",
    "GrammarCorrection",
    "QuestionAnswering",
    "RelationExtraction",
    "VisionLanguage",
    "ImageCaptioning",
    "VisualQA",
    "ObjectDetection",
    "ZeroShotObjectDetection",
    "ImageSegmentation",
    "ImageClassification",
    "OCR",
    "ImageEditing",
    "ZeroShotImageClassification",
    "DepthEstimation",
    "DocumentQA",
    "SpeechRecognition",
    "AudioClassification",
]
