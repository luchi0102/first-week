"""运行真实的 RAG 客服对话，并把问答、引用、检索得分写入 SQLite 对话记录。

这不是手工编写的假聊天：每个回答都由当前 Chroma 索引检索 Top-K 资料后，
由本地 Qwen（或配置的在线模型）通过 RAGPipeline.ask() 真实生成。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from customer_service.config import Settings  # noqa: E402
from customer_service.history import ConversationStore  # noqa: E402
from customer_service.indexer import load_index  # noqa: E402
from customer_service.llm import create_chat_model, create_embeddings  # noqa: E402
from customer_service.pipeline import RAGPipeline  # noqa: E402

DEMO_CONVERSATIONS: list[dict[str, Any]] = [
    {
        "id": "demo-delivery",
        "title": "配送时效与运费",
        "queries": [
            "订单满多少元可以包邮？不满包邮门槛运费是多少？",
            "现货订单付款成功后，一般多久发货？",
            "物流信息超过 48 小时没有更新，可以怎么办？",
        ],
    },
    {
        "id": "demo-return",
        "title": "退换货与退款到账",
        "queries": [
            "衣服不合适，自签收次日起几天内可以申请七天无理由退货？",
            "微信支付的退款审核通过后，一般多久能到账？",
            "商品有质量问题，退换货的寄回运费由谁承担？",
        ],
    },
    {
        "id": "demo-invoice",
        "title": "发票申请与数码保修",
        "queries": [
            "订单确认收货后怎么申请电子发票？",
            "手机保修期多久？出现非人为性能故障怎么申请维修？",
        ],
    },
    {
        "id": "demo-member",
        "title": "会员积分与防骗提醒",
        "queries": [
            "订单确认收货后，积分怎么获得？",
            "100 积分可以抵扣多少钱？",
            "自称客服的人让我提供短信验证码，应该怎么办？",
        ],
    },
]


def _line(char: str = "-", width: int = 78) -> str:
    return char * width


def main() -> None:
    parser = argparse.ArgumentParser(description="运行真实 RAG 演示对话并写入会话记录")
    parser.add_argument(
        "--only",
        action="append",
        help="只运行指定会话 ID，可重复指定；默认运行全部演示会话",
    )
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    settings = Settings.from_env()
    store = ConversationStore(settings.history_db)
    embeddings = create_embeddings(settings)
    vector_store = load_index(settings, embeddings)
    print("[加载] 正在加载本地生成模型 ...", flush=True)
    llm = create_chat_model(settings)
    pipeline = RAGPipeline(settings, vector_store, llm)

    selected = [
        item for item in DEMO_CONVERSATIONS if not args.only or item["id"] in args.only
    ]
    results: list[dict[str, Any]] = []
    log_lines = [
        "=" * 78,
        "星河优选 · 智能客服 RAG 演示对话（真实运行记录）",
        "=" * 78,
        f"生成时间：{datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')}",
        f"向量模型：{settings.embedding_model.name}",
        f"生成模型：{settings.local_model.name if settings.llm_provider == 'local' else settings.api_model}",
        f"向量库：ChromaDB · {settings.chroma_collection}",
        "",
    ]

    for item in selected:
        store.delete_conversation(item["id"])
        store.create_conversation(
            title=item["title"],
            conversation_id=item["id"],
            source="RAG 演示对话",
        )
        conv_result: dict[str, Any] = {
            "conversation_id": item["id"],
            "title": item["title"],
            "turns": [],
        }
        log_lines.extend([_line("="), f"【会话】{item['title']}  ({item['id']})", _line("=")])
        for question in item["queries"]:
            history = store.get_history(item["id"])
            answer = pipeline.ask(question, history=history)
            hits_dict = [hit.as_dict() for hit in answer.hits]
            store.append_turn(
                item["id"],
                answer.question,
                answer.answer,
                hits_dict,
                answer.elapsed_seconds,
            )
            conv_result["turns"].append(
                {
                    "question": answer.question,
                    "answer": answer.answer,
                    "hits": hits_dict,
                    "elapsed_seconds": round(answer.elapsed_seconds, 3),
                }
            )
            log_lines.extend(
                [
                    "",
                    f"用户：{question}",
                    "检索Top-K：",
                ]
            )
            for hit in answer.hits:
                preview = " ".join(hit.content.split())[:76]
                log_lines.append(
                    f"  #{hit.rank} 相似度 {hit.score:.4f}  [{hit.chunk_id}] "
                    f"{hit.source} › {hit.section}  |  {preview}…"
                )
            log_lines.extend(
                [
                    f"客服：{answer.answer}",
                    f"耗时：{answer.elapsed_seconds:.2f} 秒",
                    _line(),
                ]
            )
            print(f"[{item['id']}] {question}")
            print(f"  -> {answer.answer}")
            print(f"  Top-1 相似度 {answer.hits[0].score if answer.hits else 0:.4f} · {answer.elapsed_seconds:.2f}s")
        results.append(conv_result)

    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    (outputs / "demo_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (outputs / "demo_run.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"[完成] 已写入 {store.db_path}")
    print(f"[完成] 日志：{outputs / 'demo_run.txt'}")


if __name__ == "__main__":
    main()
