"""
catalog.operators — PhysicalOperator registry.

Call ``register_all_operators(catalog)`` to wire all text and image operators
into a CadenzaCatalog instance.  This replaces the legacy manifest.json /
kernel_code approach.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict

if TYPE_CHECKING:
    from cadenza.catalog.catalog import CadenzaCatalog

from cadenza.catalog.operators.audio.op_audio_asr import make_op_audio_asr
from cadenza.catalog.operators.audio.op_audio_cls import make_op_audio_cls
from cadenza.catalog.operators.audio.op_audio_embed import make_op_audio_embed
from cadenza.catalog.operators.audio.op_audio_senti import make_op_audio_senti
from cadenza.catalog.operators.audio.op_audio_text_sim import make_op_audio_text_sim
from cadenza.catalog.operators.image.op_image_cap import make_op_image_cap
from cadenza.catalog.operators.image.op_image_cls import make_op_image_cls
from cadenza.catalog.operators.image.op_image_edit import make_op_image_edit
from cadenza.catalog.operators.image.op_image_embed import make_op_image_embed
from cadenza.catalog.operators.image.op_image_keypt import make_op_image_keypt
from cadenza.catalog.operators.image.op_image_obj import make_op_image_obj
from cadenza.catalog.operators.image.op_image_ocr import make_op_image_ocr
from cadenza.catalog.operators.image.op_image_region import make_op_image_region
from cadenza.catalog.operators.image.op_image_depth import make_op_image_depth
from cadenza.catalog.operators.image.op_image_face import make_op_image_face
from cadenza.catalog.operators.image.op_image_scene_rel import make_op_image_scene_rel
from cadenza.catalog.operators.image.op_image_pair_match import make_op_image_pair_match
from cadenza.catalog.operators.image.op_image_sim import make_op_image_sim
from cadenza.catalog.operators.image.op_image_text_sim import make_op_image_text_sim
from cadenza.catalog.operators.image.op_image_bool_predicate import make_op_image_bool_predicate
from cadenza.catalog.operators.image.op_image_conjunctive_filter import make_op_image_conjunctive_filter
from cadenza.catalog.operators.image.op_image_vqa import make_op_image_vqa
from cadenza.catalog.operators.text.op_text_claim import make_op_text_claim
from cadenza.catalog.operators.text.op_text_cls import make_op_text_cls
from cadenza.catalog.operators.text.op_text_coref import make_op_text_coref
from cadenza.catalog.operators.text.op_text_embed import make_op_text_embed
from cadenza.catalog.operators.text.op_text_event import make_op_text_event
from cadenza.catalog.operators.text.op_text_keyphrase import make_op_text_keyphrase
from cadenza.catalog.operators.text.op_text_lang import make_op_text_lang
from cadenza.catalog.operators.text.op_text_ner import make_op_text_ner
from cadenza.catalog.operators.text.op_text_nli import make_op_text_nli
from cadenza.catalog.operators.text.op_text_relevance import make_op_text_relevance
from cadenza.catalog.operators.text.op_text_outline import make_op_text_outline
# OpTextPairScore removed — merged into OpTextSim
from cadenza.catalog.operators.text.op_text_qa import make_op_text_qa
from cadenza.catalog.operators.text.op_text_rel import make_op_text_rel
from cadenza.catalog.operators.text.op_text_rew import make_op_text_rew
from cadenza.catalog.operators.text.op_text_senti import make_op_text_senti
from cadenza.catalog.operators.text.op_text_sim import make_op_text_sim
from cadenza.catalog.operators.text.op_text_tox import make_op_text_tox
from cadenza.catalog.operators.text.op_text_split import make_op_text_split
from cadenza.catalog.operators.text.op_text_sum import make_op_text_sum
from cadenza.catalog.operators.text.op_text_table import make_op_text_table
from cadenza.catalog.operators.text.op_text_trans import make_op_text_trans

# Mapping: LogicalOpSpec.name → factory function
_OPERATOR_REGISTRY: Dict[str, Callable] = {
    # ── text ──────────────────────────────────────────────────────────────
    "OpTextClaim":     make_op_text_claim,
    "OpTextCls":       make_op_text_cls,
    "OpTextCoref":     make_op_text_coref,
    "OpTextEmbed":     make_op_text_embed,
    "OpTextEvent":     make_op_text_event,
    "OpTextKeyphrase": make_op_text_keyphrase,
    "OpTextLang":      make_op_text_lang,
    "OpTextNER":       make_op_text_ner,
    "OpTextNLI":       make_op_text_nli,
    "OpTextRelevance": make_op_text_relevance,
    "OpTextOutline":   make_op_text_outline,
    # OpTextPairScore removed
    "OpTextQA":        make_op_text_qa,
    "OpTextRelEx":       make_op_text_rel,
    "OpTextRew":       make_op_text_rew,
    "OpTextSenti":     make_op_text_senti,
    "OpTextSim":       make_op_text_sim,
    "OpTextSplit":     make_op_text_split,
    "OpTextSum":       make_op_text_sum,
    "OpTextTable":     make_op_text_table,
    "OpTextTox":       make_op_text_tox,
    "OpTextTrans":     make_op_text_trans,
    # ── image ─────────────────────────────────────────────────────────────
    "OpImageCap":       make_op_image_cap,
    "OpImageCls":       make_op_image_cls,
    "OpImageDepth":     make_op_image_depth,
    "OpImageEdit":      make_op_image_edit,
    "OpImageEmbed":     make_op_image_embed,
    "OpImageFace":      make_op_image_face,
    "OpImageKeypt":     make_op_image_keypt,
    "OpImageObj":       make_op_image_obj,
    "OpImageOCR":       make_op_image_ocr,
    # OpImagePairScore removed — use OpImageCls or OpImageSim instead
    "OpImageRegion":    make_op_image_region,
    "OpImageSceneRel":  make_op_image_scene_rel,
    "OpImagePairMatch": make_op_image_pair_match,
    "OpImageSim":       make_op_image_sim,
    "OpImageTextSim":   make_op_image_text_sim,
    "OpImageBoolPredicate": make_op_image_bool_predicate,
    "OpImageConjunctiveFilter": make_op_image_conjunctive_filter,
    "OpImageVQA":       make_op_image_vqa,
    # ── audio ─────────────────────────────────────────────────────────────
    "OpAudioASR":      make_op_audio_asr,
    "OpAudioCls":      make_op_audio_cls,
    "OpAudioEmbed":    make_op_audio_embed,
    "OpAudioSenti":    make_op_audio_senti,
    "OpAudioTextSim":  make_op_audio_text_sim,
}


def register_all_operators(catalog: "CadenzaCatalog") -> int:
    """Register all text and image PhysicalOperators into *catalog*.

    Each operator is registered as a single ``PhysicalImplSpec`` with
    ``backend='cascade'`` — the multi-stage specialized→GP cascade replaces
    the old separate specialized / general_purpose / composed impls.

    Returns the number of operators registered.
    """
    from cadenza.catalog.catalog import PhysicalImplSpec

    n = 0
    for logical_name, factory in _OPERATOR_REGISTRY.items():
        if logical_name not in catalog.logical_ops:
            # Skip operators that aren't registered in this catalog instance
            continue
        operator = factory()
        impl = PhysicalImplSpec(
            impl_id=f"catalog::{logical_name}::cascade::v1",
            logical_name=logical_name,
            backend="cascade",
            operator=operator,
            param_space=operator.param_space,
        )
        catalog.register_physical(impl)
        n += 1
    return n
