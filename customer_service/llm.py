"""本地 BGE / Qwen 与 OpenAI 兼容接口（DeepSeek 等）的模型工厂。"""
from __future__ import annotations

import os
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from .config import Settings


def create_embeddings(settings: Settings) -> Embeddings:
    """BGE 中文小模型：输出归一化向量，供余弦相似度检索使用。"""
    settings.require_embedding_model()
    from langchain_huggingface import HuggingFaceEmbeddings

    device = settings.resolve_device()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    return HuggingFaceEmbeddings(
        model_name=str(settings.embedding_model),
        model_kwargs={"device": device, "local_files_only": True},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
        show_progress=False,
    )


def create_chat_model(settings: Settings) -> BaseChatModel:
    """默认加载本地 Qwen；将 CS_LLM_PROVIDER 设为 api 可切换 DeepSeek。"""
    settings.require_chat_model()
    if settings.llm_provider == "api":
        from langchain_openai import ChatOpenAI
        from pydantic import SecretStr

        return ChatOpenAI(
            model=settings.api_model,
            api_key=SecretStr(settings.api_key),
            base_url=settings.api_base_url,
            temperature=0,
            max_tokens=settings.max_new_tokens,
            timeout=90,
            max_retries=1,
        )
    return _create_local_chat_model(settings)


def _create_local_chat_model(settings: Settings) -> BaseChatModel:
    """使用 transformers pipeline 加载本地 Qwen2.5，并通过 ChatHuggingFace 套对话模板。"""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    device = settings.resolve_device()
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CS_DEVICE=cuda，但当前 PyTorch 无法使用 CUDA，请改为 auto 或 cpu")
    model_path = str(settings.local_model)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model_kwargs: dict[str, Any] = {
        "local_files_only": True,
        "dtype": torch.float16 if device == "cuda" else torch.float32,
        # transformers 5.x 默认会从 Hugging Face Hub 拉取可选 kernel；
        # 这里使用本地标准 PyTorch 实现，关闭它以支持完全离线运行。
        "use_kernels": False,
    }
    if device == "cuda":
        model_kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
    generate_pipeline = pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        device=None if device == "cuda" else -1,
        max_new_tokens=settings.max_new_tokens,
        do_sample=False,
        repetition_penalty=1.05,
        return_full_text=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    hf_llm = HuggingFacePipeline(pipeline=generate_pipeline)
    return ChatHuggingFace(llm=hf_llm, tokenizer=tokenizer)
