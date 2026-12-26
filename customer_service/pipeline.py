"""RAG 在线问答：向量检索 → 增强提示词 → 调用大模型 → 返回回答与可追溯引用。"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStore

from .config import Settings

SYSTEM_PROMPT = (
    "你是「星河优选」的智能客服小星，负责依据官方客服知识库回答用户咨询。\n"
    "请严格遵守：\n"
    "1. 只使用【参考资料】中的事实，不编造政策、时效、金额、前提条件或办理结果；资料不足时明确说明无法确认，并建议转人工客服。\n"
    "2. 先给直接结论，再只补充回答问题所必需的条件或步骤。不要罗列与问题无关的步骤，也不要添加资料没有提到的期限、前提条件或限制。\n"
    "3. 回答必须紧扣用户问到的每一个点；不要输出 [资料N] 等引用标记，页面会单独展示检索来源。\n"
    "4. 不要声称已经替用户查询订单、提交退款或完成任何操作；不要索要密码或短信验证码。"
)

FEW_SHOT_EXAMPLE = (
    "示例（仅演示回答格式）：\n"
    "资料：[资料1] 签收后 7 个自然日内，商品完好且不影响二次销售的，可申请七天无理由退货。\n"
    "问题：衣服不合适可以退吗？\n"
    "回答：可以，签收次日起 7 个自然日内且商品完好、不影响二次销售的，可申请七天无理由退货。\n\n"
)

HUMAN_PROMPT = (
    FEW_SHOT_EXAMPLE
    + "{history_block}"
    + "请回答下面的用户咨询：\n"
    "【参考资料】\n{context}\n"
    "【用户问题】{question}\n"
    "请紧扣问题直接回答，只写与问题直接相关的内容，不要添加资料未提及的条件。不要输出 [资料N] 引用标记。\n"
    "回答："
)

FALLBACK_ANSWER = (
    "抱歉，我暂时没有在星河优选知识库中找到足够依据来回答这个问题。"
    "您可以换个说法再问，或点击「转接人工」联系人工客服（每天 8:00–22:00）。"
)


@dataclass
class RetrievedChunk:
    rank: int
    score: float
    source: str
    title: str
    section: str
    chunk_id: str
    category: str
    content: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "score": self.score,
            "source": self.source,
            "title": self.title,
            "section": self.section,
            "chunk_id": self.chunk_id,
            "category": self.category,
            "content": self.content,
        }


@dataclass
class RAGAnswer:
    question: str
    answer: str
    hits: list[RetrievedChunk]
    prompt_messages: list[dict[str, str]]
    elapsed_seconds: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "hits": [hit.as_dict() for hit in self.hits],
            "prompt_messages": self.prompt_messages,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }


def format_context(hits: list[RetrievedChunk]) -> str:
    """把检索结果编号后注入提示词；编号同时用于最终回答的引用。"""
    blocks = []
    for hit in hits:
        blocks.append(
            f"[资料{hit.rank}] 来源：{hit.source}｜章节：{hit.section or '未分节'}"
            f"（{hit.chunk_id}，{hit.category}）\n{hit.content}"
        )
    return "\n\n".join(blocks)


def format_history_block(
    history: list[dict[str, str]] | None, max_chars_per_message: int = 220
) -> str:
    """将最近几轮对话压缩成背景提示；会话记录本身不是知识依据。"""
    if not history:
        return ""
    lines = ["【最近对话（仅用于理解指代，不是知识依据）】"]
    for item in history[-6:]:
        role = "用户" if item.get("role") == "user" else "客服"
        content = " ".join(str(item.get("content", "")).split())
        if len(content) > max_chars_per_message:
            content = content[: max_chars_per_message - 1] + "…"
        lines.append(f"{role}：{content}")
    return "\n".join(lines) + "\n\n"


class RAGPipeline:
    """检索增强生成流程。索引、生成模型和提示词模板都可以替换。"""

    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStore,
        llm: BaseChatModel,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_messages(
            [("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)]
        )

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        """执行 Top-K 余弦检索，并将余弦距离换算成相似度。"""
        pairs = self.vector_store.similarity_search_with_score(
            question, k=self.settings.top_k
        )
        hits: list[RetrievedChunk] = []
        for rank, (document, distance) in enumerate(pairs, 1):
            similarity = max(-1.0, min(1.0, 1.0 - float(distance)))
            hits.append(_to_hit(rank, document, similarity))
        return hits

    def build_prompt(
        self,
        question: str,
        hits: list[RetrievedChunk],
        history: list[dict[str, str]] | None = None,
    ) -> list[BaseMessage]:
        """把检索到的参考资料、近期对话与问题填入 ChatPromptTemplate。"""
        return self.prompt.format_messages(
            context=format_context(hits),
            question=question,
            history_block=format_history_block(history),
        )

    def ask(
        self, question: str, history: list[dict[str, str]] | None = None
    ) -> RAGAnswer:
        question = question.strip()
        if not question:
            raise ValueError("问题不能为空")
        started = time.perf_counter()
        all_hits = self.retrieve(question)
        hits = [
            hit for hit in all_hits if hit.score >= self.settings.min_similarity
        ]
        if not hits:
            return RAGAnswer(
                question=question,
                answer=FALLBACK_ANSWER,
                hits=[],
                prompt_messages=[],
                elapsed_seconds=time.perf_counter() - started,
            )
        messages = self.build_prompt(question, hits, history=history)
        response = self.llm.invoke(messages)
        answer = _clean_answer(_message_text(response).strip())
        if not answer:
            raise RuntimeError("模型返回了空回答，请检查模型文件或重试")
        prompt_messages = [
            {"role": _role_name(message), "content": _message_text(message)}
            for message in messages
        ]
        return RAGAnswer(
            question=question,
            answer=answer,
            hits=hits,
            prompt_messages=prompt_messages,
            elapsed_seconds=time.perf_counter() - started,
        )


def _clean_answer(answer: str) -> str:
    """清理小模型偶发的“回答：”标签与引用编号；来源由界面独立、准确展示。"""
    for prefix in ("回答：", "回答:"):
        if answer.startswith(prefix):
            answer = answer[len(prefix) :].lstrip()
            break
    # 小模型有时会给出错误的 [资料N] 编号；系统已把检索片段单独展示，
    # 这里移除编号，避免错误编号误导用户。
    answer = re.sub(r"\s*[\[【]\s*资料\s*\d+\s*[\]】]", "", answer)
    answer = re.sub(r"(?:根据|依据|参考|见)\s*资料\s*\d+(?:中的规定)?[，,：:、]?", "", answer)
    answer = re.sub(r"资料\s*\d+", "", answer)
    answer = re.sub(r"[ \t]{2,}", " ", answer)
    return answer.strip()


def _to_hit(rank: int, document: Document, score: float) -> RetrievedChunk:
    metadata = document.metadata
    return RetrievedChunk(
        rank=rank,
        score=round(float(score), 4),
        source=str(metadata.get("source", "未知来源")),
        title=str(metadata.get("title", "")),
        section=str(metadata.get("section", "")),
        chunk_id=str(metadata.get("chunk_id", "")),
        category=str(metadata.get("category", "客服知识")),
        content=document.page_content.strip(),
    )


def _message_text(message: BaseMessage | Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


def _role_name(message: BaseMessage) -> str:
    return {"system": "system", "human": "user", "ai": "assistant"}.get(
        message.type, message.type
    )
