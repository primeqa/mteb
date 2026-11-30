"""mteb entries for ibm-granite/granite-embedding-748m-vision-r2.

The checkpoint is a sentence-transformers 6 ``MultiVectorEncoder`` with two heads:
- multi-vector (128-d tokens, MaxSim): mteb's generic ``MultiVectorWrapper`` loads it unchanged.
- single-vector (768-d CLS, cosine): ``SentenceTransformerEncoderWrapper`` cannot be used, because
  ``SentenceTransformer`` silently converts a MultiVectorEncoder checkpoint and drops its heads.
  ``GraniteNaflexSingleVectorWrapper`` loads it as a MultiVectorEncoder and returns
  ``sentence_embedding`` instead.

Pages reach the model as mteb's RGB PIL images and are passed through without another copy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.models.model_implementations.colpali_models import COLPALI_TRAINING_DATA
from mteb.models.model_implementations.ibm_granite_models import (
    GRANITE_R2_LANGUAGES,
    granite_multilingual_r2_training_data,
)
from mteb.models.model_implementations.visrag_models import VISRAG_RET_TRAINING_DATASETS
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import (
    MultiVectorWrapper,
    SentenceTransformerEncoderWrapper,
    _resolve_model_prompts,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    from sentence_transformers import MultiVectorEncoder

NAME = "ibm-granite/granite-embedding-748m-vision-r2"
REVISION = "0000000000000000000000000000000000000000"  # TODO: Hub commit after the 2026-11-30 release

GRANITE_VISION_R2_CITATION = """@misc{granite-embedding-748m-vision-r2,
      title={Granite Embedding Vision R2},
      author={IBM Granite Embedding Team},
      year={2026},
}"""

# Languages of the visual training data (the model card's list); queries also inherit the
# languages of the text encoder, granite-embedding-311m-multilingual-r2.
_VISUAL_LANGUAGES = [
    "ara-Arab",
    "ben-Beng",
    "deu-Latn",
    "eng-Latn",
    "spa-Latn",
    "fra-Latn",
    "guj-Gujr",
    "hin-Deva",
    "ita-Latn",
    "jpn-Jpan",
    "kan-Knda",
    "kor-Hang",
    "mal-Mlym",
    "mar-Deva",
    "ory-Orya",
    "pan-Guru",
    "por-Latn",
    "rus-Cyrl",
    "san-Deva",
    "tam-Taml",
    "tel-Telu",
    "tha-Thai",
    "zho-Hans",
]
GRANITE_VISION_R2_LANGUAGES = sorted(set(GRANITE_R2_LANGUAGES) | set(_VISUAL_LANGUAGES))

GRANITE_VISION_R2_TRAINING_DATA = (
    # Text retrieval data shared with granite-embedding-311m-multilingual-r2, which the text tower
    # is initialized from and merged back with.
    granite_multilingual_r2_training_data
    # vidore/colpali_train_set (DocVQA, InfoVQA, TAT-DQA, arXivQA train splits).
    | COLPALI_TRAINING_DATA
    # VisRAG retrieval training data, plus ChartQA, InfographicsVQA, PlotQA and DocVQA train
    # splits used for chart/table QA retrieval.
    | VISRAG_RET_TRAINING_DATASETS
    | {
        "JinaVDRChartQARetrieval",
        "JinaVDRPlotQARetrieval",
        "JinaVDRInfovqaRetrieval",
        "JinaVDRDocVQARetrieval",
        # JDocQA train split.
        "JinaVDRJDocQARetrieval",
        # MIRACL train split, as text and as rendered passage images.
        "MIRACLRetrievalHardNegatives.v2",
        "MIRACLVisionRetrieval",
        # T2Ranking (zh) and synthetic ArguAna queries in the text mix.
        "T2Retrieval",
        "ArguAna",
    }
)


class _SentenceEmbeddingView:
    """Exposes a MultiVectorEncoder's pooled CLS head through the SentenceTransformer encode API."""

    def __init__(self, model: MultiVectorEncoder) -> None:
        self._model = model
        self.prompts = getattr(model, "prompts", {})
        self.default_prompt_name = getattr(model, "default_prompt_name", None)

    def __getattr__(self, name: str) -> object:
        return getattr(self._model, name)

    @staticmethod
    def _pooled(
        fn: Callable[..., Any], inputs: list[Any], **kwargs: Any
    ) -> torch.Tensor:
        import torch

        for key in ("output_value", "convert_to_numpy", "convert_to_tensor"):
            kwargs.pop(key, None)
        feats = fn(inputs, output_value=None, **kwargs)
        if isinstance(feats, dict):  # a single input
            feats = [feats]
        return torch.stack([f["sentence_embedding"] for f in feats])

    def encode_query(self, inputs: list[Any], **kwargs: Any) -> torch.Tensor:
        return self._pooled(self._model.encode_query, inputs, **kwargs)

    def encode_document(self, inputs: list[Any], **kwargs: Any) -> torch.Tensor:
        return self._pooled(self._model.encode_document, inputs, **kwargs)

    def encode(self, inputs: list[Any], **kwargs: Any) -> torch.Tensor:
        return self._pooled(self._model.encode, inputs, **kwargs)

    @staticmethod
    def similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        import torch

        a = torch.nn.functional.normalize(torch.as_tensor(a).float(), dim=-1)
        b = torch.nn.functional.normalize(torch.as_tensor(b).float(), dim=-1)
        return a @ b.T


class GraniteNaflexSingleVectorWrapper(SentenceTransformerEncoderWrapper):
    """Single-vector (CLS) head of a MultiVectorEncoder checkpoint."""

    def __init__(
        self,
        model: str,
        revision: str | None = None,
        device: str | None = None,
        model_prompts: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        from sentence_transformers import MultiVectorEncoder

        mve = MultiVectorEncoder(model, revision=revision, device=device, **kwargs)
        # Not super().__init__: it would either load the path with SentenceTransformer (which
        # drops the heads) or derive a meta from SentenceTransformer-only attributes.
        self.model = _SentenceEmbeddingView(mve)
        self.model_prompts = _resolve_model_prompts(self.model, model_prompts)
        self.fps = self.max_frames = self.num_frames = None
        self.target_sampling_rate = self.max_samples = None
        self.mteb_model_meta = ModelMeta.create_empty(
            overwrites=dict(
                name=model,
                revision=revision,
                loader=type(self),
                similarity_fn_name=ScoringFunction.COSINE,
            )
        )


_COMMON = dict(
    loader_kwargs=dict(trust_remote_code=True, model_kwargs={"dtype": "bfloat16"}),
    revision=REVISION,
    release_date="2026-11-30",
    languages=GRANITE_VISION_R2_LANGUAGES,
    modalities=["image", "text"],
    n_parameters=748_282_224,
    n_embedding_parameters=201_332_736,
    memory_usage_mb=1427,
    max_tokens=2048,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch", "safetensors"],
    reference="https://huggingface.co/ibm-granite/granite-embedding-748m-vision-r2",
    use_instructions=False,
    training_datasets=GRANITE_VISION_R2_TRAINING_DATA,
    adapted_from="ibm-granite/granite-embedding-311m-multilingual-r2",
    citation=GRANITE_VISION_R2_CITATION,
    contacts=["aashka-trivedi", "pawasthy", "hansolosan"],
)

granite_naflex_mv = ModelMeta(
    loader=MultiVectorWrapper,
    name=NAME,
    model_type=["late-interaction"],
    embed_dim=128,
    similarity_fn_name=ScoringFunction.MAX_SIM,
    **_COMMON,
)

granite_naflex_sv = ModelMeta(
    loader=GraniteNaflexSingleVectorWrapper,
    name=NAME
    + "-cls",  # TODO: how upstream wants a second head of one checkpoint named
    model_type=["dense"],
    embed_dim=768,
    similarity_fn_name=ScoringFunction.COSINE,
    **_COMMON,
)
