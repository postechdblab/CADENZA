"""
cadenza.dtype_extensions
──────────────────────────────
Cadenza-side pandas ExtensionArrays that tag columns with a semantic
modality. LOTUS provides ``ImageArray``/``ImageDtype`` (for images);
Cadenza ships complementary extensions for modalities LOTUS does not
cover natively — currently just ``AudioArray``.

Usage mirrors LOTUS::

    from cadenza.dtype_extensions import AudioArray
    df["Audio"] = AudioArray(df["AudioPath"])

The planner's ``plan_validator`` recognises a column as audio whenever
``str(series.dtype).lower()`` contains ``"audio"``, so merely wrapping
a path column is enough to unlock audio-operator routing.
"""
from cadenza.dtype_extensions.audio import AudioArray, AudioDtype

__all__ = ["AudioArray", "AudioDtype"]
