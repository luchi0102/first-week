"""星河优选 · 智能客服（Streamlit 前端 + RAG 知识库 + ChromaDB）。"""
from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from customer_service.config import Settings  # noqa: E402
from customer_service.history import ConversationStore  # noqa: E402
from customer_service.indexer import describe_knowledge_base  # noqa: E402
from customer_service.vector_admin import (  # noqa: E402
    ALL_FILTER,
    BUSINESS_FILTER,
    count_embedding_metadata,
    fetch_chunk_metadata,
    fetch_embedding_metadata,
    fetch_raw_embedding_metadata,
    metadata_keys,
    metadata_overview,
)

st.set_page_config(
    page_title="星河优选 · 智能客服",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_LABELS = {
    "chat": "💬  智能客服",
    "history": "🗂️  RAG 对话记录",
    "knowledge": "📚  知识库",
    "vector": "🧬  向量库数据",
}
LABEL_TO_CODE = {label: code for code, label in NAV_LABELS.items()}

CATEGORY_STYLE = {
    "订单支付": ("#2563eb", "#eaf2ff", "💳"),
    "配送物流": ("#0d9488", "#e5faf6", "🚚"),
    "退换退款": ("#d97706", "#fff6e5", "↩️"),
    "质量保修": ("#7c3aed", "#f3edff", "🛡️"),
    "会员权益": ("#db2777", "#fff0f7", "⭐"),
    "发票凭证": ("#0369a1", "#e7f6ff", "🧾"),
    "账户安全": ("#dc2626", "#fff0f0", "🔐"),
    "人工服务": ("#4d7c0f", "#f1fae2", "🎧"),
}

QUICK_QUESTIONS = [
    ("订单满多少元可以包邮？", "配送运费"),
    ("签收次日起几天内可无理由退货？", "退换货"),
    ("退款审核通过后一般多久能到账？", "退款时效"),
    ("订单确认收货后怎么申请电子发票？", "电子发票"),
]


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def _short(text: str, limit: int = 116) -> str:
    text = " ".join(str(text).replace("#", "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


@st.cache_resource(show_spinner=False)
def get_pipeline(_settings: Settings):
    """首次真正提问时才加载向量与生成模型；后续 rerun 复用缓存。"""
    from customer_service.indexer import load_index
    from customer_service.llm import create_chat_model, create_embeddings
    from customer_service.pipeline import RAGPipeline

    embeddings = create_embeddings(_settings)
    vector_store = load_index(_settings, embeddings)
    llm = create_chat_model(_settings)
    return RAGPipeline(_settings, vector_store, llm)


CSS = """
<style>
:root {
  --navy: #0b1f3a;
  --ink: #152a4a;
  --muted: #647896;
  --line: #e0e9f5;
  --blue: #2563eb;
  --teal: #0d9488;
}
html, body, [class*="css"], .stApp, button, input, textarea {
  font-family: "Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif;
}
.stApp {
  background:
    radial-gradient(circle at 93% 2%, rgba(37, 99, 235, .075), transparent 27rem),
    radial-gradient(circle at 47% 26%, rgba(13, 148, 136, .045), transparent 26rem),
    #f4f7fb;
}
[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stToolbar"] { display: none; }
[data-testid="stDecoration"] { display: none; }
[data-testid="stMainBlockContainer"], .block-container {
  max-width: 1290px;
  padding-top: 2.1rem;
  padding-bottom: 7.5rem;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
  width: 306px !important;
  min-width: 306px !important;
  background:
    radial-gradient(circle at 10% 0%, rgba(56, 189, 248, .24), transparent 18rem),
    linear-gradient(168deg, #0a1e3a 0%, #0f2a50 54%, #0b2746 100%);
  border-right: 1px solid rgba(255,255,255,.06);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
[data-testid="stSidebarUserContent"] { padding: 0.4rem 1.05rem 1.2rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { color: #dce8fa; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { margin-bottom: 0; }
.brand {
  display: flex; align-items: center; gap: 12px;
  padding: 4px 6px 25px 6px;
}
.brand-mark {
  width: 44px; height: 44px; border-radius: 14px; flex: 0 0 44px;
  display: flex; align-items: center; justify-content: center;
  background: linear-gradient(145deg, #4f8cff, #23cbb5);
  box-shadow: 0 10px 26px rgba(45, 160, 255, .28);
}
.brand-name { font-size: 20px; font-weight: 800; letter-spacing: -.4px; color: #fff !important; line-height: 1.15; }
.brand-sub { margin-top: 4px; font-size: 10px; letter-spacing: 2.2px; color: #8eaed5 !important; font-weight: 700; }
.nav-caption {
  padding: 2px 8px 10px 8px; color: #7798c2 !important;
  font-size: 11px; letter-spacing: 2px; font-weight: 700;
}
[data-testid="stSidebar"] [data-testid="stRadio"] > div > div { gap: 6px; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] {
  width: 100%; margin: 0; padding: 11px 14px;
  border-radius: 12px; transition: all .18s ease;
  border: 1px solid transparent;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover { background: rgba(255,255,255,.065); }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
  background: linear-gradient(100deg, rgba(74, 144, 255, .24), rgba(39, 194, 179, .13));
  border-color: rgba(134, 191, 255, .22);
  box-shadow: inset 3px 0 0 #57b7ff;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child { display: none; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] p {
  color: #bbd0ee !important; font-size: 15px; font-weight: 600; line-height: 1.35;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p { color: #ffffff !important; }
[data-testid="stSidebar"] .stButton > button {
  min-height: 46px; height: 46px; padding: 0 14px;
  border-radius: 13px; font-size: 14px; font-weight: 700;
  background: rgba(255,255,255,.06); color: #d4e4fa;
  border: 1px solid rgba(164, 202, 255, .18);
  box-shadow: none;
}
[data-testid="stSidebar"] .stButton > button:hover {
  background: rgba(255,255,255,.11); border-color: rgba(164, 202, 255, .4); color: #fff;
  transform: none;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: linear-gradient(100deg, #4b8cff, #21bfae); color: #061b35;
  border: 0; box-shadow: 0 10px 24px rgba(40, 157, 224, .23);
}
[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover { filter: brightness(1.06); color: #061b35; }
.side-status {
  margin: 18px 0 12px; padding: 17px 16px 15px;
  border-radius: 17px; background: rgba(255,255,255,.065);
  border: 1px solid rgba(184, 215, 255, .13);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.05);
}
.side-status-title { display: flex; align-items: center; gap: 8px; color: #f5faff !important; font-weight: 700; font-size: 14px; }
.status-dot { width: 8px; height: 8px; border-radius: 50%; background: #38e5b2; box-shadow: 0 0 0 4px rgba(56,229,178,.13); display: inline-block; }
.side-status .desc { margin-top: 7px; color: #93b2d9 !important; font-size: 12px; line-height: 1.6; }
.side-stats { margin-top: 14px; display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.side-stat { padding: 9px 10px; background: rgba(4, 20, 43, .26); border-radius: 10px; border: 1px solid rgba(175,209,255,.06); }
.side-stat b { display: block; font-size: 16px; color: #f5faff !important; line-height: 1.2; }
.side-stat span { display: block; font-size: 10px; color: #8dadcf !important; margin-top: 3px; }
.side-service { margin-top: 11px; font-size: 11px; color: #98b6dd !important; line-height: 1.65; }
.side-footer { margin-top: 27px; padding-top: 15px; border-top: 1px solid rgba(192,220,255,.1); color: #7899c4 !important; font-size: 10.5px; letter-spacing: .2px; line-height: 1.75; }

/* ---------- Common typographic pieces ---------- */
.eyebrow {
  display: inline-flex; align-items: center; gap: 8px;
  color: #2563eb; font-size: 11px; font-weight: 800; letter-spacing: 1.9px; text-transform: uppercase;
}
.eyebrow .pulse { width: 7px; height: 7px; border-radius: 50%; background: #17b98c; box-shadow: 0 0 0 4px rgba(23,185,140,.12); }
.hero {
  position: relative; overflow: hidden;
  padding: 38px 44px 36px; margin: 4px 0 19px 0;
  border-radius: 26px; border: 1px solid rgba(176, 203, 243, .58);
  background:
    linear-gradient(125deg, rgba(255,255,255,.9) 0%, rgba(231,242,255,.88) 49%, rgba(227,249,244,.9) 100%);
  box-shadow: 0 18px 48px rgba(29, 72, 140, .075), inset 0 1px 0 rgba(255,255,255,.8);
}
.hero::before {
  content: ""; position: absolute; width: 360px; height: 360px; right: -115px; top: -155px;
  border-radius: 50%; background: radial-gradient(circle, rgba(37,99,235,.23) 0%, rgba(37,99,235,0) 68%);
}
.hero::after {
  content: ""; position: absolute; width: 230px; height: 230px; right: 96px; bottom: -150px;
  border-radius: 50%; background: radial-gradient(circle, rgba(20,184,166,.22) 0%, rgba(20,184,166,0) 68%);
}
.hero > * { position: relative; z-index: 1; }
.hero h1 {
  margin: 17px 0 11px 0; font-size: 45px; line-height: 1.2; letter-spacing: -1.7px;
  color: #112751; font-weight: 850;
}
.hero h1 span {
  background: linear-gradient(93deg, #225cdb 0%, #10a39c 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero-desc {
  max-width: 820px; color: #486283; font-size: 16px; line-height: 1.85; margin: 0 0 20px 0;
}
.hero-tags { display: flex; flex-wrap: wrap; gap: 8px; }
.hero-tag {
  padding: 6px 12px; border-radius: 999px; background: rgba(255,255,255,.7);
  border: 1px solid rgba(128, 163, 219, .26); color: #31537f; font-size: 12px; font-weight: 650;
}

.kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin: 0 0 27px 0; }
.kpi-card {
  min-height: 105px; padding: 18px 20px;
  background: rgba(255,255,255,.9); border: 1px solid var(--line); border-radius: 18px;
  box-shadow: 0 8px 28px rgba(27, 55, 105, .045);
}
.kpi-top { display: flex; align-items: center; justify-content: space-between; }
.kpi-value { color: #11264a; font-weight: 820; font-size: 29px; line-height: 1.1; letter-spacing: -.6px; }
.kpi-icon { width: 31px; height: 31px; border-radius: 10px; background: #edf4ff; display: flex; align-items: center; justify-content: center; font-size: 15px; }
.kpi-label { color: #445f83; font-size: 13px; font-weight: 700; margin-top: 10px; }
.kpi-note { color: #8a9cb5; font-size: 11px; margin-top: 2px; }
.section-title-row { display: flex; align-items: end; justify-content: space-between; margin: 3px 0 14px; }
.section-title, .section-title span { color: #12284c; font-size: 22px !important; font-weight: 800 !important; letter-spacing: -.3px; margin: 0; line-height: 1.35 !important; }
.section-note { color: #7c90ad; font-size: 12.5px; margin: 0; }

/* ---------- Buttons and quick questions ---------- */
.main .stButton > button, .stButton > button {
  white-space: normal; min-height: 43px; border-radius: 13px;
  border: 1px solid #dce7f6; background: #fff; color: #213f69;
  font-weight: 650; font-size: 14px; line-height: 1.45; padding: 9px 15px;
  box-shadow: 0 4px 14px rgba(27, 55, 105, .035);
  transition: all .16s ease;
}
.stButton > button p { white-space: normal; text-align: left; line-height: 1.48; margin: 0; }
.stButton > button:hover { border-color: #80a8ff; color: #1d4fc2; background: #f9fbff; transform: translateY(-1px); box-shadow: 0 8px 22px rgba(37,99,235,.11); }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(100deg, #2f6df4, #179bb9); color: #fff; border: 0;
  box-shadow: 0 8px 20px rgba(37,99,235,.2);
}
.main .stButton > button { min-height: 82px; justify-content: flex-start; text-align: left; padding: 15px 16px; font-size: 14px; background: rgba(255,255,255,.94); }

/* ---------- Chat ---------- */
.chat-head { margin: 0 0 19px; }
.chat-head h1 { color: #112751; font-size: 30px; line-height: 1.28; margin: 8px 0 5px; letter-spacing: -.6px; font-weight: 820; }
.chat-head p { color: #7186a3; font-size: 13px; margin: 0; }
[data-testid="stChatMessage"] {
  padding: 15px 19px 12px 19px; margin-bottom: 12px;
  background: rgba(255,255,255,.94); border: 1px solid #e1eaf6;
  border-radius: 19px; box-shadow: 0 10px 28px rgba(25, 57, 110, .045);
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p { line-height: 1.72; }
[data-testid="stChatMessage"] [data-testid="stChatMessageAvatarCustom"] { border: 1px solid #dbe8fb; }
.evidence-strip {
  display: flex; flex-wrap: wrap; align-items: center; gap: 7px;
  margin: 12px 0 3px; padding-top: 11px; border-top: 1px dashed #d8e5f5;
}
.evidence-caption { color: #8195b1; font-size: 11px; font-weight: 700; letter-spacing: .5px; margin-right: 2px; }
.evidence-chip {
  display: inline-flex; align-items: center; gap: 6px; max-width: 100%;
  background: #f5f9ff; border: 1px solid #dbe8fb; border-radius: 8px;
  padding: 4px 8px 4px 5px; color: #3c5b85; font-size: 11.5px; line-height: 1.45;
}
.evidence-chip b { background: #e5f0ff; color: #245bc5; border-radius: 5px; padding: 1px 5px; font-size: 10.5px; white-space: nowrap; }
.evidence-chip .ev-score { color: #078977; font-weight: 700; font-size: 10.5px; white-space: nowrap; }
.evidence-more { color: #8093ae; font-size: 11px; padding-left: 2px; }

/* ---------- History page ---------- */
.page-head { margin: 3px 2px 24px 2px; }
.page-head h1 { margin: 8px 0 8px; color: #112751; font-size: 34px; letter-spacing: -.8px; line-height: 1.25; font-weight: 830; }
.page-head p { margin: 0; color: #6c82a0; font-size: 14px; line-height: 1.75; max-width: 840px; }
.panel-label { color: #486384; font-size: 13px; font-weight: 800; letter-spacing: .1px; margin: 3px 0 11px; display: flex; align-items: center; justify-content: space-between; }
.panel-label span { font-weight: 500; color: #8da0b9; font-size: 11.5px; }
.conv-item { padding: 2px 2px 0 2px; }
.conv-date { color: #8a9cb4; font-size: 10.5px; font-weight: 600; letter-spacing: .1px; margin-bottom: 5px; }
.conv-title { color: #1c3459; font-size: 14px; font-weight: 760; line-height: 1.45; margin-bottom: 9px; white-space: normal; word-break: break-word; }
.conv-preview { color: #6f84a1; font-size: 11.5px; line-height: 1.55; margin: -2px 0 8px; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color: #e2ebf7 !important; border-radius: 16px !important; background: rgba(255,255,255,.88); box-shadow: 0 6px 22px rgba(28,58,108,.035); }
[data-testid="stVerticalBlockBorderWrapper"]:has(.conv-item) { padding: 12px 11px 11px !important; }
[data-testid="stVerticalBlockBorderWrapper"]:has(.conv-item) .stButton > button { min-height: 34px; height: 34px; padding: 4px 10px; font-size: 12px; border-radius: 9px; text-align: center; justify-content: center; }
[data-testid="stVerticalBlockBorderWrapper"]:has(.conv-item) .stButton > button p { text-align: center; }
.history-meta { display: flex; flex-wrap: wrap; gap: 9px; align-items: center; margin: 0 0 17px 1px; }
.history-pill { padding: 5px 10px; border-radius: 999px; background: #eef5ff; color: #3563a6; font-size: 11.5px; font-weight: 650; }
.history-pill.green { background: #e7f8f4; color: #157b72; }
.history-conv-title { color: #112751; font-size: 25px; font-weight: 820; margin: 0 0 8px; letter-spacing: -.5px; line-height: 1.35; }
.history-divider { height: 1px; background: linear-gradient(90deg, #d5e2f3, rgba(213,226,243,0)); margin: 3px 0 18px; }
.history-empty { color: #7085a1; font-size: 13px; line-height: 1.8; padding: 24px 20px; border: 1px dashed #cddcef; border-radius: 16px; background: rgba(255,255,255,.55); }

/* ---------- Knowledge page ---------- */
.doc-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 13px; margin-top: 4px; }
.doc-card { background: rgba(255,255,255,.92); border: 1px solid #e0eaf7; border-radius: 17px; padding: 16px 18px 15px; box-shadow: 0 6px 20px rgba(25,56,108,.035); min-height: 142px; }
.doc-top { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
.doc-cat { display: inline-flex; gap: 5px; align-items: center; padding: 4px 9px; border-radius: 7px; font-size: 11px; font-weight: 750; }
.doc-md5 { color: #93a6bf; font-family: Consolas, monospace; font-size: 10px; }
.doc-card h3 { color: #1c3458; font-size: 15px; font-weight: 790; line-height: 1.5; margin: 11px 0 6px; }
.doc-meta { color: #788da9; font-size: 11.5px; line-height: 1.5; }
.settings-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-top: 5px; }
.setting-item { background: #f8fbff; border: 1px solid #e1ecfa; border-radius: 13px; padding: 12px 14px; }
.setting-item span { display: block; color: #8296b0; font-size: 10.5px; margin-bottom: 4px; }
.setting-item b { color: #274870; font-size: 13px; font-weight: 750; }

/* ---------- Vector data page ---------- */
.vector-note { display: flex; flex-wrap: wrap; gap: 8px; margin: -4px 0 17px; }
.vector-chip { border: 1px solid #dce8f6; background: rgba(255,255,255,.76); border-radius: 8px; padding: 5px 10px; color: #587494; font-size: 11.5px; font-family: Consolas, "Microsoft YaHei UI", monospace; }
.vector-chip b { color: #1858b7; }
.sql-caption { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin: 6px 0 7px; }
.sql-caption .table-name { color: #244873; font-weight: 800; font-size: 15px; }
.sql-caption .table-name code { background: #eaf2ff; color: #1d57c1; padding: 2px 6px; border-radius: 5px; font-size: 13px; }
.sql-caption .row-count { color: #8397b2; font-size: 11.5px; }
[data-testid="stCode"] { border-radius: 13px; border: 1px solid #dce8f6; }
[data-testid="stCode"] pre { background: #f7fbff !important; border: 0 !important; }
[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid #dce8f6; box-shadow: 0 7px 24px rgba(24,55,108,.04); }
.vector-foot { color: #899bb5; font-size: 11px; line-height: 1.7; margin-top: 11px; }

/* ---------- Chat input ---------- */
[data-testid="stBottom"] { background: linear-gradient(180deg, rgba(244,247,251,0) 0%, #f4f7fb 26%); }
[data-testid="stBottom"] > div { max-width: 1260px; margin: 0 auto; }
[data-testid="stBottomBlockContainer"] { padding-bottom: 19px; }
[data-testid="stChatInput"] {
  background: #fff !important; border: 1px solid #d6e3f5 !important; border-radius: 18px !important;
  box-shadow: 0 10px 36px rgba(28, 61, 114, .13) !important; padding: 5px 6px 5px 10px;
}
[data-testid="stChatInput"] textarea { font-size: 14px !important; }
[data-testid="stChatInput"] button { border-radius: 11px; }
[data-testid="stSpinner"] { color: #3e6ca8; }

@media (max-width: 1180px) {
  .hero { padding: 30px 28px; }
  .hero h1 { font-size: 36px; }
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .doc-grid { grid-template-columns: 1fr; }
  .settings-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
</style>
"""


def _style_evidence(hits: list[dict[str, Any]], inline_limit: int = 2) -> str:
    if not hits:
        return ""
    chips = []
    for hit in hits[:inline_limit]:
        source = _esc(hit.get("source", ""))
        section = _esc(hit.get("section", ""))
        rank = _esc(hit.get("rank", ""))
        score = float(hit.get("score", 0.0))
        chips.append(
            '<span class="evidence-chip">'
            f"<b>资料{rank}</b>"
            f"{source} · {section}"
            f'<span class="ev-score">{score:.4f}</span>'
            "</span>"
        )
    more = ""
    if len(hits) > inline_limit:
        more = f'<span class="evidence-more">另有 {len(hits) - inline_limit} 条依据</span>'
    return (
        '<div class="evidence-strip"><span class="evidence-caption">知识依据</span>'
        + "".join(chips)
        + more
        + "</div>"
    )


def _render_evidence_details(hits: list[dict[str, Any]]) -> None:
    if not hits:
        return
    with st.expander(f"查看 {len(hits)} 条检索片段与相似度", expanded=False):
        for hit in hits:
            st.markdown(
                f"**资料{hit.get('rank')}　{hit.get('source')} › {hit.get('section')}**"
            )
            st.caption(
                f"chunk_id={hit.get('chunk_id')}　·　余弦相似度 {float(hit.get('score', 0)):.4f}"
                f"　·　{hit.get('category', '')}"
            )
            st.markdown(f"> {_short(hit.get('content', ''), 420)}")
            st.write("")


def _render_chat_pair(
    question_msg: dict[str, Any],
    answer_msg: dict[str, Any] | None,
    *,
    show_detail: bool = True,
) -> None:
    with st.chat_message("user", avatar="🙋"):
        st.markdown(question_msg.get("content", ""))
    if answer_msg is None:
        return
    refs = answer_msg.get("references", []) or []
    with st.chat_message("assistant", avatar="✨"):
        st.markdown(answer_msg.get("content", ""))
        if refs:
            st.markdown(_style_evidence(refs, inline_limit=1), unsafe_allow_html=True)
            if show_detail:
                _render_evidence_details(refs)
        elapsed = answer_msg.get("elapsed_seconds")
        caption = "回答已保存"
        if elapsed is not None:
            caption = f"生成耗时 {float(elapsed):.2f} 秒 · 检索依据 {len(refs)} 条"
        st.caption(caption)


def _messages_to_pairs(messages: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    pairs: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    index = 0
    while index < len(messages):
        if messages[index]["role"] != "user":
            index += 1
            continue
        user = messages[index]
        assistant = None
        if index + 1 < len(messages) and messages[index + 1]["role"] == "assistant":
            assistant = messages[index + 1]
            index += 2
        else:
            index += 1
        pairs.append((user, assistant))
    return pairs


def _sidebar() -> str:
    settings = Settings.from_env()
    store = ConversationStore(settings.history_db)
    kb = describe_knowledge_base(settings)
    meta = metadata_overview(settings)
    chat_stats = store.stats()
    with st.sidebar:
        st.markdown(
            """
            <div class="brand">
              <div class="brand-mark">
                <svg width="29" height="29" viewBox="0 0 48 48" fill="none" aria-hidden="true">
                  <path d="M24 4.5l5.3 13.4L43 24l-13.7 6.1L24 43.5l-5.3-13.4L5 24l13.7-6.1L24 4.5z" fill="white" fill-opacity=".96"/>
                  <circle cx="24" cy="24" r="4.6" fill="#2f7fe8"/>
                </svg>
              </div>
              <div>
                <div class="brand-name">星河优选</div>
                <div class="brand-sub">SMART SERVICE HUB</div>
              </div>
            </div>
            <div class="nav-caption">工作台</div>
            """,
            unsafe_allow_html=True,
        )
        st.radio(
            "页面导航",
            list(NAV_LABELS.values()),
            label_visibility="collapsed",
            key="nav_page",
        )
        if st.button("＋  新建对话", type="primary", use_container_width=True, key="new_chat_sidebar"):
            st.session_state.pop("active_conversation_id", None)
            st.session_state.pop("pending_question", None)
            st.query_params["page"] = "chat"
            st.session_state.pop("_nav_query_seen", None)
            st.rerun()

        service_ok = meta.get("collection_exists", False) and kb["chunk_count"] > 0
        status_title = "智能客服在线" if service_ok else "知识库待初始化"
        status_desc = (
            "RAG 知识库已连接，可依据客服制度作答"
            if service_ok
            else "尚未发现向量索引，请先运行 build_index.py"
        )
        st.markdown(
            f"""
            <div class="side-status">
              <div class="side-status-title"><span class="status-dot"></span>{status_title}</div>
              <div class="desc">{status_desc}</div>
              <div class="side-stats">
                <div class="side-stat"><b>{kb['document_count']} 篇</b><span>知识文档</span></div>
                <div class="side-stat"><b>{kb['chunk_count']} 条</b><span>已索引文本块</span></div>
                <div class="side-stat"><b>{chat_stats['conversations']} 次</b><span>已保存对话</span></div>
                <div class="side-stat"><b>{meta.get('dimension', 512)} 维</b><span>语义向量</span></div>
              </div>
              <div class="side-service">🎧 人工客服：每天 8:00–22:00<br>📞 官方客服电话：400-800-2026</div>
            </div>
            <div class="side-footer">星河优选 · 客户体验中心<br>Streamlit · LangChain · ChromaDB · Qwen</div>
            """,
            unsafe_allow_html=True,
        )
    return st.session_state.get("nav_page", NAV_LABELS["chat"])


def _page_overview(settings: Settings, store: ConversationStore) -> None:
    kb = describe_knowledge_base(settings)
    chat_stats = store.stats()
    meta = metadata_overview(settings)
    st.markdown(
        f"""
        <section class="hero">
          <div class="eyebrow"><span class="pulse"></span>RAG 知识库已连接 · 7×24 小时在线</div>
          <h1>您好，我是<span>星河智能客服</span></h1>
          <p class="hero-desc">
            订单、配送、退换货、发票与会员问题，我都会先检索星河优选官方知识库，
            再为您提供简洁、可执行的回答，并附上可追溯的资料来源。
          </p>
          <div class="hero-tags">
            <span class="hero-tag">订单与支付</span>
            <span class="hero-tag">配送与物流</span>
            <span class="hero-tag">退换货与退款</span>
            <span class="hero-tag">会员权益</span>
            <span class="hero-tag">发票与保修</span>
          </div>
        </section>
        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-top"><div class="kpi-value">{kb['document_count']}</div><div class="kpi-icon">📚</div></div>
            <div class="kpi-label">官方知识文档</div><div class="kpi-note">覆盖 8 大客服主题</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-top"><div class="kpi-value">{kb['chunk_count']}</div><div class="kpi-icon">🧩</div></div>
            <div class="kpi-label">已索引知识片段</div><div class="kpi-note">Chunk + 多字段元数据</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-top"><div class="kpi-value">{meta.get('dimension', 512)}<span style="font-size:15px;font-weight:700"> 维</span></div><div class="kpi-icon">🧬</div></div>
            <div class="kpi-label">中文语义向量</div><div class="kpi-note">bge-small-zh-v1.5 · 余弦检索</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-top"><div class="kpi-value">{chat_stats['conversations']}<span style="font-size:15px;font-weight:700"> 次</span></div><div class="kpi-icon">💬</div></div>
            <div class="kpi-label">已归档 RAG 对话</div><div class="kpi-note">{chat_stats['questions']} 个真实提问 · 全程留痕</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_chat_page(settings: Settings, store: ConversationStore) -> None:
    active_id = st.session_state.get("active_conversation_id")
    conv = store.get_conversation(active_id) if active_id else None
    if conv is None:
        st.session_state.pop("active_conversation_id", None)
        active_id = None
        _page_overview(settings, store)
        st.markdown(
            """
            <div class="section-title-row">
              <h2 class="section-title">你可以这样问</h2>
              <p class="section-note">点击问题即可体验一次真实的 RAG 知识库检索</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        cols = st.columns(4, gap="small")
        for col, (question, label) in zip(cols, QUICK_QUESTIONS):
            with col:
                st.button(
                    question,
                    key=f"suggest_{label}",
                    use_container_width=True,
                    on_click=_quick_question_callback,
                    args=(question,),
                )
    else:
        st.markdown(
            f"""
            <div class="chat-head">
              <div class="eyebrow"><span class="pulse"></span>Streamlit 在线客服</div>
              <h1>{_esc(conv['title'])}</h1>
              <p>对话已自动保存到 RAG 知识库对话记录 · 每一轮回答均附有检索依据</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for question_msg, answer_msg in _messages_to_pairs(conv["messages"]):
            _render_chat_pair(question_msg, answer_msg, show_detail=True)
        st.markdown(
            '<div class="section-note" style="margin: 6px 0 0 4px">继续提问，或点击左侧「新建对话」开始新会话。</div>',
            unsafe_allow_html=True,
        )

    # 布局完成后才读取输入；st.chat_input 会固定在主区域底部。
    prompt = st.chat_input("请输入您的问题，例如：订单满多少元包邮？")
    if prompt:
        st.session_state["pending_question"] = prompt
        st.rerun()


def _render_history_page(settings: Settings, store: ConversationStore) -> None:
    conversations = store.list_conversations()
    st.markdown(
        "<style>[data-testid='stMainBlockContainer'], .block-container { padding-bottom: 2.1rem !important; }</style>",
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="page-head">
          <div class="eyebrow">RAG KNOWLEDGE BASE · CONVERSATION LOG</div>
          <h1>RAG 知识库对话记录</h1>
          <p>每一次提问、回答与引用都持久化保存在 SQLite 中。下方记录来自真实运行的 RAG 流程，可回看原始问题、客服回答、检索来源与余弦相似度。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not conversations:
        st.markdown(
            '<div class="history-empty">还没有对话记录。请先到「智能客服」提出一个问题，或运行 scripts/run_demo.py 生成演示对话。</div>',
            unsafe_allow_html=True,
        )
        return

    ids = {item["conversation_id"] for item in conversations}
    query_conversation = st.query_params.get("conversation")
    if (
        query_conversation in ids
        and st.session_state.get("_history_query_seen") != query_conversation
    ):
        st.session_state["selected_conversation"] = query_conversation
        st.session_state["_history_query_seen"] = query_conversation
    if st.session_state.get("selected_conversation") not in ids:
        st.session_state["selected_conversation"] = conversations[0]["conversation_id"]
    selected_id = st.session_state["selected_conversation"]

    left, right = st.columns([0.29, 0.71], gap="large")
    with left:
        st.markdown(
            f'<div class="panel-label">会话列表 <span>共 {len(conversations)} 条记录</span></div>',
            unsafe_allow_html=True,
        )
        for index, item in enumerate(conversations):
            selected = item["conversation_id"] == selected_id
            with st.container(border=True):
                last = _short(item.get("last_message") or "暂无回答", 42)
                source = _esc(item.get("source") or "Streamlit 智能客服")
                st.markdown(
                    f"""
                    <div class="conv-item">
                      <div class="conv-date">🗓 {_esc(str(item['updated_at'])[:16])}　·　{int(item['turn_count'] or 0)} 轮对话</div>
                      <div class="conv-title">{_esc(item['title'])}</div>
                      <div class="conv-preview">{_esc(last)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(
                    "正在查看" if selected else "查看对话",
                    key=f"history_pick_{item['conversation_id']}_{index}",
                    type="primary" if selected else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["selected_conversation"] = item["conversation_id"]
                    st.session_state["_history_query_seen"] = item["conversation_id"]
                    st.query_params["conversation"] = item["conversation_id"]
                    st.rerun()
        st.markdown(
            '<div class="section-note" style="margin-top: 12px; line-height: 1.7">会话按最近更新时间排序。<br>新提问会自动出现在这里。</div>',
            unsafe_allow_html=True,
        )

    with right:
        conv = store.get_conversation(selected_id)
        if conv is None:
            st.warning("所选对话不存在，请刷新页面。")
            return
        messages = conv["messages"]
        pairs = _messages_to_pairs(messages)
        refs_count = sum(
            len(message.get("references") or [])
            for message in messages
            if message["role"] == "assistant"
        )
        st.markdown(
            f"""
            <div class="history-conv-title">{_esc(conv['title'])}</div>
            <div class="history-meta">
              <span class="history-pill">🗂 {_esc(conv['conversation_id'])}</span>
              <span class="history-pill">💬 {len(pairs)} 轮对话</span>
              <span class="history-pill green">📎 {refs_count} 条检索引用</span>
              <span class="history-pill">🕘 {_esc(conv['updated_at'])}</span>
            </div>
            <div class="history-divider"></div>
            """,
            unsafe_allow_html=True,
        )
        for question_msg, answer_msg in pairs:
            _render_chat_pair(question_msg, answer_msg, show_detail=False)
        st.markdown(
            '<div class="section-note" style="margin-top: 8px">以上为持久化保存的真实对话记录。切换到「智能客服」可继续体验在线问答。</div>',
            unsafe_allow_html=True,
        )


def _render_knowledge_page(settings: Settings) -> None:
    kb = describe_knowledge_base(settings)
    meta = metadata_overview(settings)
    st.markdown(
        "<style>[data-testid='stMainBlockContainer'], .block-container { padding-bottom: 2.1rem !important; }</style>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="page-head">
          <div class="eyebrow">KNOWLEDGE BASE · OFFLINE INDEX</div>
          <h1>星河优选 · 客服知识库</h1>
          <p>知识库由 {kb['document_count']} 篇 Markdown 客服制度组成，覆盖订单、配送、退换、保修、会员、发票、账户安全与人工服务。文档先按标题分节，再按 {settings.chunk_size} 字递归切割并保留 {settings.chunk_overlap} 字重叠。</p>
        </div>
        <div class="kpi-grid">
          <div class="kpi-card"><div class="kpi-top"><div class="kpi-value">{kb['document_count']}</div><div class="kpi-icon">📚</div></div><div class="kpi-label">知识文档</div><div class="kpi-note">Markdown · 8 大客服主题</div></div>
          <div class="kpi-card"><div class="kpi-top"><div class="kpi-value">{kb['chunk_count']}</div><div class="kpi-icon">🧩</div></div><div class="kpi-label">文本块</div><div class="kpi-note">标题分节 + 递归字符切割</div></div>
          <div class="kpi-card"><div class="kpi-top"><div class="kpi-value">{meta.get('metadata_rows', 0)}</div><div class="kpi-icon">🗂</div></div><div class="kpi-label">embedding_metadata 行</div><div class="kpi-note">来源 / 章节 / 哈希 / 时间</div></div>
          <div class="kpi-card"><div class="kpi-top"><div class="kpi-value">{meta.get('dimension', 512)}<span style="font-size:15px;font-weight:700"> 维</span></div><div class="kpi-icon">🧬</div></div><div class="kpi-label">向量维度</div><div class="kpi-note">BGE 中文语义模型</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-title-row"><h2 class="section-title">文档清单</h2><p class="section-note">每篇文档均已进入 Chroma 向量库</p></div>',
        unsafe_allow_html=True,
    )
    doc_grid = ['<div class="doc-grid">']
    for doc in kb["documents"]:
        color, bg, icon = CATEGORY_STYLE.get(doc["category"], ("#2563eb", "#eef4ff", "📄"))
        title = doc["title"].replace("星河优选客服知识库：", "")
        doc_grid.append(
            f'<div class="doc-card">'
            f'<div class="doc-top">'
            f'<span class="doc-cat" style="color:{color};background:{bg}">{icon} {_esc(doc["category"])}</span>'
            f'<span class="doc-md5">MD5 {_esc(doc["md5"])}</span>'
            f'</div>'
            f'<h3>{_esc(title)}</h3>'
            f'<div class="doc-meta">{_esc(doc["source"])}　·　{int(doc["characters"]):,} 字　·　{int(doc["chunks"])} 个文本块</div>'
            f'</div>'
        )
    doc_grid.append("</div>")
    st.markdown("".join(doc_grid), unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title-row" style="margin-top: 27px"><h2 class="section-title">索引参数</h2><p class="section-note">与 data/index_manifest.json 保持一致</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="settings-grid">
          <div class="setting-item"><span>切块大小</span><b>{settings.chunk_size} 字符</b></div>
          <div class="setting-item"><span>块间重叠</span><b>{settings.chunk_overlap} 字符</b></div>
          <div class="setting-item"><span>向量检索 Top-K</span><b>{settings.top_k} 条</b></div>
          <div class="setting-item"><span>最低相似度阈值</span><b>{settings.min_similarity:.2f}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-title-row" style="margin-top: 27px"><h2 class="section-title">浏览文档原文</h2><p class="section-note">选择文档即可查看知识库原文</p></div>',
        unsafe_allow_html=True,
    )
    titles = {doc["source"]: doc["title"].replace("星河优选客服知识库：", "") for doc in kb["documents"]}
    source = st.selectbox(
        "选择知识文档",
        list(titles),
        format_func=lambda value: f"{titles[value]}  ·  {value}",
        label_visibility="collapsed",
    )
    raw = (settings.knowledge_dir / source).read_text(encoding="utf-8")
    with st.container(border=True):
        st.markdown(raw)


def _render_vector_page(settings: Settings) -> None:
    meta = metadata_overview(settings)
    keys = metadata_keys(settings)
    st.markdown(
        "<style>[data-testid='stMainBlockContainer'], .block-container { padding-bottom: 2.1rem !important; }</style>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="page-head">
          <div class="eyebrow">VECTOR STORE · CHROMA SQLITE</div>
          <h1>向量知识库数据</h1>
          <p>只读查看 ChromaDB 持久化库中的 <code>embedding_metadata</code> 表。每一行记录了一个文本块在入库时写入的业务元数据；下面显示的数据直接查询自 data/chroma/chroma.sqlite3，而非静态示意图。</p>
        </div>
        <div class="kpi-grid">
          <div class="kpi-card"><div class="kpi-top"><div class="kpi-value">{meta.get('vectors', 0)}</div><div class="kpi-icon">🔢</div></div><div class="kpi-label">已向量化文本块</div><div class="kpi-note">collection · {_esc(settings.chroma_collection)}</div></div>
          <div class="kpi-card"><div class="kpi-top"><div class="kpi-value">{meta.get('metadata_rows', 0)}</div><div class="kpi-icon">🗃️</div></div><div class="kpi-label">embedding_metadata 行数</div><div class="kpi-note">{meta.get('metadata_keys', 0)} 个不同元数据字段</div></div>
          <div class="kpi-card"><div class="kpi-top"><div class="kpi-value">{meta.get('dimension', 0)}<span style="font-size:15px;font-weight:700"> 维</span></div><div class="kpi-icon">🧬</div></div><div class="kpi-label">向量维度</div><div class="kpi-note">bge-small-zh-v1.5 · 归一化</div></div>
          <div class="kpi-card"><div class="kpi-top"><div class="kpi-value">{meta.get('db_size_kb', 0):.0f}<span style="font-size:15px;font-weight:700"> KB</span></div><div class="kpi-icon">💾</div></div><div class="kpi-label">Chroma 持久化大小</div><div class="kpi-note">本地磁盘 · 重启不丢失</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="vector-note">
          <span class="vector-chip">database: <b>data/chroma/chroma.sqlite3</b></span>
          <span class="vector-chip">table: <b>embedding_metadata</b></span>
          <span class="vector-chip">collection: <b>{_esc(settings.chroma_collection)}</b></span>
          <span class="vector-chip">mode: <b>read-only</b></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right, third = st.columns([1.35, 0.95, 0.55], gap="small")
    filter_options = {
        "业务元数据（默认，不含正文）": BUSINESS_FILTER,
        "全部字段（含 chroma:document）": ALL_FILTER,
    }
    for key in keys:
        if key != "chroma:document":
            filter_options[f"仅字段：{key}"] = key
    with left:
        filter_label = st.selectbox(
            "元数据范围",
            list(filter_options),
            key="metadata_filter_label",
        )
    with right:
        view_label = st.selectbox(
            "显示方式",
            ["键值视图（推荐）", "原始六列结构"],
            key="metadata_view_label",
        )
    with third:
        limit = st.selectbox("显示行数", [24, 40, 60, 100], index=1, key="metadata_limit")
    key_filter = filter_options[filter_label]
    total = count_embedding_metadata(settings, key_filter)

    if view_label.startswith("键值"):
        sql = (
            "SELECT id, key, COALESCE(string_value, CAST(int_value AS TEXT),\n"
            "       CAST(float_value AS TEXT), CAST(bool_value AS TEXT)) AS value\n"
            "FROM embedding_metadata\n"
            "WHERE key <> 'chroma:document'   -- 默认仅看业务元数据\n"
            "ORDER BY id, key;"
        )
        st.markdown(
            f"""
            <div class="sql-caption">
              <span class="table-name">表 <code>embedding_metadata</code> · 键值视图</span>
              <span class="row-count">查询命中 {total:,} 行 · 当前显示前 {min(limit, total):,} 行</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.code(sql, language="sql")
        rows = fetch_embedding_metadata(
            settings, key_filter=key_filter, limit=limit, offset=0
        )
        frame = pd.DataFrame(rows).rename(
            columns={
                "embedding_id": "id",
                "metadata_key": "key",
                "metadata_value": "value",
                "value_type": "type",
            }
        )
        st.dataframe(
            frame,
            hide_index=True,
            use_container_width=True,
            height=535,
            column_config={
                "id": st.column_config.NumberColumn("id", width="small"),
                "key": st.column_config.TextColumn("key", width="medium"),
                "value": st.column_config.TextColumn("value", width="large"),
                "type": st.column_config.TextColumn("type", width="small"),
            },
        )
    else:
        sql = (
            "SELECT id, key, string_value, int_value, float_value, bool_value\n"
            "FROM embedding_metadata\n"
            "ORDER BY id, key;"
        )
        st.markdown(
            f"""
            <div class="sql-caption">
              <span class="table-name">表 <code>embedding_metadata</code> · 原始六列</span>
              <span class="row-count">查询命中 {total:,} 行 · 当前显示前 {min(limit, total):,} 行</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.code(sql, language="sql")
        rows = fetch_raw_embedding_metadata(settings, key_filter=key_filter, limit=limit)
        frame = pd.DataFrame(rows)
        st.dataframe(frame, hide_index=True, use_container_width=True, height=535)

    st.markdown(
        '<div class="vector-foot">数据来源：ChromaDB SQLite 内部表 embedding_metadata（与 embeddings / segments / collections 关联查询）。当前库文件：data/chroma/chroma.sqlite3 · 以上内容为实时只读查询结果。</div>',
        unsafe_allow_html=True,
    )
    with st.expander("按文本块透视查看业务元数据（代码校验视图）", expanded=False):
        chunk_rows = fetch_chunk_metadata(settings, limit=80)
        if chunk_rows:
            st.dataframe(pd.DataFrame(chunk_rows), hide_index=True, use_container_width=True)


def _handle_question(settings: Settings, store: ConversationStore, question: str) -> None:
    question = question.strip()
    if not question:
        return
    active_id = st.session_state.get("active_conversation_id")
    history = store.get_history(active_id) if active_id else []
    try:
        with st.spinner("小星正在翻阅星河优选知识库，请稍候…"):
            pipeline = get_pipeline(settings)
            answer = pipeline.ask(question, history=history)
    except Exception as exc:  # noqa: BLE001 - 在界面上给出可操作提示
        st.error(f"处理失败：{exc}")
        return
    if not active_id or store.get_conversation(active_id) is None:
        active_id = store.create_conversation(source="Streamlit 智能客服")
    store.append_turn(
        active_id,
        answer.question,
        answer.answer,
        [hit.as_dict() for hit in answer.hits],
        answer.elapsed_seconds,
    )
    st.session_state["active_conversation_id"] = active_id
    st.rerun()


def _quick_question_callback(question: str) -> None:
    st.session_state["pending_question"] = question


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    settings = Settings.from_env()
    store = ConversationStore(settings.history_db)
    try:
        describe_knowledge_base(settings)
    except Exception as exc:  # noqa: BLE001
        st.error(f"知识库读取失败：{exc}")
        st.stop()

    # URL ?page=... 可直达页面；导航切换后同步回 URL，便于复现和截图。
    requested_page = st.query_params.get("page", "chat")
    if requested_page not in NAV_LABELS:
        requested_page = "chat"
    if st.session_state.get("_nav_query_seen") != requested_page:
        st.session_state["nav_page"] = NAV_LABELS[requested_page]
        st.session_state["_nav_query_seen"] = requested_page

    nav_label = _sidebar()
    page = LABEL_TO_CODE.get(nav_label, "chat")
    if st.query_params.get("page") != page:
        st.query_params["page"] = page
        st.session_state["_nav_query_seen"] = page

    if page == "chat":
        _render_chat_page(settings, store)
        pending = st.session_state.pop("pending_question", None)
        if pending:
            _handle_question(settings, store, pending)
    elif page == "history":
        _render_history_page(settings, store)
    elif page == "knowledge":
        _render_knowledge_page(settings)
    else:
        _render_vector_page(settings)
if __name__ == "__main__":
    main()
