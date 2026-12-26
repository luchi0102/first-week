from __future__ import annotations

import json

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from customer_service.history import ConversationStore
from customer_service.pipeline import (
    FALLBACK_ANSWER,
    RAGPipeline,
    RetrievedChunk,
    format_history_block,
)


def test_conversation_store_roundtrip(tmp_path):
    store = ConversationStore(tmp_path / "chat.sqlite3")
    conversation_id = store.create_conversation(conversation_id="test-conv")
    hits = [
        {
            "rank": 1,
            "score": 0.8123,
            "source": "03_退换货与退款.md",
            "section": "一、七天无理由退货",
            "chunk_id": "cs-010",
            "category": "退换退款",
            "content": "签收次日起 7 个自然日内可申请。",
        }
    ]
    store.append_turn(
        conversation_id,
        "衣服不合适，自签收次日起几天内可以申请无理由退货？",
        "自签收次日起 7 个自然日内可以申请。",
        hits,
        1.25,
    )
    store.append_turn(
        conversation_id,
        "退货运费谁出？",
        "质量问题由平台承担。",
        [],
        0.5,
    )

    listing = store.list_conversations()
    assert len(listing) == 1
    assert listing[0]["conversation_id"] == conversation_id
    assert listing[0]["turn_count"] == 2
    assert listing[0]["message_count"] == 4
    assert listing[0]["title"].startswith("衣服不合适")

    conversation = store.get_conversation(conversation_id)
    assert conversation is not None
    assert len(conversation["messages"]) == 4
    assistant = conversation["messages"][1]
    assert assistant["role"] == "assistant"
    assert assistant["elapsed_seconds"] == 1.25
    assert assistant["references"] == hits
    assert store.get_history(conversation_id, max_turns=1)[0]["role"] == "user"
    assert len(store.get_history(conversation_id, max_turns=3)) == 4

    stats = store.stats()
    assert stats == {"conversations": 1, "questions": 2}
    assert store.delete_conversation(conversation_id) is True
    assert store.list_conversations() == []
    assert store.stats() == {"conversations": 0, "questions": 0}


def test_history_is_persisted_across_store_instances(tmp_path):
    path = tmp_path / "chat.sqlite3"
    first = ConversationStore(path)
    conversation_id = first.create_conversation(conversation_id="persist-me")
    first.append_turn(conversation_id, "测试问题", "测试回答", [], 0.25)
    second = ConversationStore(path)
    conversation = second.get_conversation(conversation_id)
    assert conversation is not None
    assert [m["content"] for m in conversation["messages"]] == ["测试问题", "测试回答"]


class _FakeVectorStore:
    def __init__(self, distance: float) -> None:
        self.distance = distance

    def similarity_search_with_score(self, question: str, k: int = 4):
        document = Document(
            page_content="签收次日起 7 个自然日内，商品完好且不影响二次销售的，可申请七天无理由退货。",
            metadata={
                "source": "03_退换货与退款.md",
                "title": "星河优选客服知识库：退换货与退款",
                "section": "一、七天无理由退货",
                "chunk_id": "cs-010",
                "category": "退换退款",
            },
        )
        return [(document, self.distance)]


class _FakeLLM:
    def __init__(self) -> None:
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return AIMessage(
            content="回答：签收次日起 7 个自然日内可申请。[资料1]"
        )


def test_pipeline_builds_grounded_prompt_and_cleans_citations(settings):
    llm = _FakeLLM()
    pipeline = RAGPipeline(settings, _FakeVectorStore(distance=0.2), llm)
    answer = pipeline.ask(
        "衣服不合适可以退吗？",
        history=[
            {"role": "user", "content": "我买了一件衣服"},
            {"role": "assistant", "content": "请问有什么可以帮您？"},
        ],
    )
    assert answer.answer == "签收次日起 7 个自然日内可申请。"
    assert "资料1" not in answer.answer
    assert len(answer.hits) == 1
    assert answer.hits[0].score == 0.8
    assert answer.prompt_messages[0]["role"] == "system"
    prompt = answer.prompt_messages[1]["content"]
    assert "签收次日起 7 个自然日内" in prompt
    assert "衣服不合适可以退吗？" in prompt
    assert "最近对话" in prompt
    assert "我买了一件衣服" in prompt
    assert "不要输出 [资料N] 引用标记" in prompt


def test_pipeline_falls_back_without_confident_hit(settings):
    llm = _FakeLLM()
    pipeline = RAGPipeline(settings, _FakeVectorStore(distance=0.95), llm)
    answer = pipeline.ask("今天股票涨了吗？")
    assert answer.answer == FALLBACK_ANSWER
    assert answer.hits == []
    assert answer.prompt_messages == []
    assert llm.messages is None


def test_format_history_block_limits_context():
    history = [
        {"role": "user", "content": "问" * 260},
        {"role": "assistant", "content": "答" * 260},
    ]
    block = format_history_block(history)
    assert "仅用于理解指代，不是知识依据" in block
    assert "…" in block
    assert block.count("…") == 2
