# ============================================================
# STREAMLIT UI — Academic City RAG Chatbot
# RAG System for Academic City Chatbot
# Author: HENRY-LLOYD ANKORA | Index: 10211100382
#
# Run: streamlit run app.py
# ============================================================

import json
import os
import sys
import time
from pathlib import Path

import streamlit as st

# ── Load API key from Streamlit Cloud secrets if available ─
try:
    if "OPENAI_API_KEY" in st.secrets:
        os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
except Exception:
    pass  # running locally — key comes from environment variable

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Ghana Elections Chatbot",
    page_icon="🇬🇭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a3a5c 0%, #2d6a4f 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .chunk-card {
        background: #f0f4f8;
        border-left: 4px solid #2d6a4f;
        padding: 0.8rem 1rem;
        border-radius: 4px;
        margin: 0.5rem 0;
        font-size: 0.87rem;
        color: #1a1a1a;
    }
    .score-high   { color: #1a6b3c; font-weight: 600; }
    .score-medium { color: #b35900; font-weight: 600; }
    .score-low    { color: #c0392b; font-weight: 600; }
    .stage-header {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #444;
        margin-top: 1rem;
    }
    .failure-badge {
        background: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 6px;
        padding: 0.4rem 0.8rem;
        font-size: 0.82rem;
        color: #5a3e00;
    }
    .response-box {
        background: #f8f9fa;
        border-left: 4px solid #2d6a4f;
        padding: 1rem 1.2rem;
        border-radius: 6px;
        margin: 0.5rem 0;
        color: #1a1a1a;
        font-size: 1rem;
        line-height: 1.6;
    }
    div[data-testid="stChatMessage"] { max-width: 100% !important; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# PIPELINE LOADER  (cached so it only loads once per session)
# ============================================================

@st.cache_resource(show_spinner="Loading RAG pipeline …")
def load_pipeline():
    """Load and return a ready RAGPipeline instance."""
    try:
        from part_d_pipeline import RAGPipeline
        p = RAGPipeline()
        p.setup()
        return p
    except FileNotFoundError as e:
        return str(e)
    except Exception as e:
        return str(e)


# ============================================================
# HELPER RENDERERS
# ============================================================

def score_class(score: float) -> str:
    if score >= 0.60:
        return "score-high"
    elif score >= 0.35:
        return "score-medium"
    return "score-low"


def render_retrieved_chunks(chunks: list[dict]) -> None:
    """Render the retrieved chunks panel."""
    st.markdown('<p class="stage-header">📄 Stage 2 — Retrieved Chunks</p>',
                unsafe_allow_html=True)
    for chunk in chunks:
        score  = chunk.get("fused_score", chunk.get("similarity_score", 0))
        source = chunk.get("source", "unknown")
        cid    = chunk.get("chunk_id", "?")
        pages  = chunk.get("pages", "")
        page_s = f" · pages {pages}" if pages else ""
        text   = chunk.get("full_text", chunk.get("text_preview", ""))[:300]
        sc     = score_class(score)

        st.markdown(f"""
        <div class="chunk-card">
            <strong>{cid}</strong> &nbsp;·&nbsp; {source}{page_s}
            &nbsp;|&nbsp; <span class="{sc}">score: {score:.3f}</span>
            <br><small style="color:#555">{text}…</small>
        </div>
        """, unsafe_allow_html=True)


def render_context(context_text: str, used: list[dict]) -> None:
    """Render the context selection panel."""
    st.markdown('<p class="stage-header">✂️ Stage 3 — Context Selection</p>',
                unsafe_allow_html=True)
    st.caption(f"{len(used)} chunk(s) passed to prompt · "
               f"~{int(len(context_text.split())/0.75)} tokens")
    with st.expander("View full context injected into prompt", expanded=False):
        st.text(context_text)


def render_prompt(prompt: str) -> None:
    """Render the final prompt panel."""
    st.markdown('<p class="stage-header">🧩 Stage 4 — Final Prompt Sent to LLM</p>',
                unsafe_allow_html=True)
    with st.expander(f"View full prompt ({len(prompt.split())} words)", expanded=False):
        st.code(prompt, language=None)


def render_response(result: dict) -> None:
    """Render the LLM response with metadata."""
    st.markdown('<p class="stage-header">🤖 Stage 5 — LLM Response</p>',
                unsafe_allow_html=True)

    if result.get("failure"):
        ftype = result["failure"].get("type", "")
        fix   = result["failure"].get("fix", "")
        st.markdown(
            f'<div class="failure-badge">⚠ {ftype} — {fix}</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="response-box">{result["response"].replace(chr(10), "<br>")}</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model",        result.get("pipeline_log", {})
                                .get("stages", {})
                                .get("stage_5", {})
                                .get("model", "gemini-1.5-flash"))
    col2.metric("Input tokens",  result.get("input_tokens",  "—"))
    col3.metric("Output tokens", result.get("output_tokens", "—"))
    col4.metric("Latency",       f"{result.get('latency_s','—')}s")


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar() -> dict:
    """Render sidebar controls and return settings dict."""
    st.sidebar.markdown("## ⚙️ Settings")

    source = st.sidebar.selectbox(
        "Knowledge base",
        ["Auto (both)", "Budget PDF only", "Election CSV only"],
        help="Filter retrieval to a specific dataset",
    )
    source_map = {
        "Auto (both)"       : None,
        "Budget PDF only"   : "pdf",
        "Election CSV only" : "csv",
    }

    top_k = st.sidebar.slider("Top-k chunks", min_value=1, max_value=8, value=5)
    prompt_v = st.sidebar.radio("Prompt version", [1, 2, 3], index=2,
                                help="v1=naive, v2=structured, v3=role-aware+failure")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Quick queries")
    quick = st.sidebar.selectbox("Load example query", [
        "— select —",
        "What is Ghana's total revenue target for 2025?",
        "What is the fiscal deficit target in the 2025 budget?",
        "What are the key tax measures in the 2025 budget?",
        "What were the NDC votes in the Volta region in 2020?",
        "Who won the most votes in Greater Accra region?",
        "Compare NPP and NDC votes in the Ashanti region",
        "What were the NPP votes in Brong Ahafo region?",
        "What is Ghana's GDP growth target for 2025?",
        "What are Ghana's expenditure targets for 2025?",
        "Which party won the 2020 presidential election?",
    ])

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📁 Pipeline logs")
    if st.sidebar.button("View last pipeline run"):
        log_path = Path("logs/pipeline_runs.json")
        if log_path.exists():
            with open(log_path) as f:
                runs = json.load(f)
            if runs:
                st.sidebar.json(runs[-1], expanded=False)
        else:
            st.sidebar.info("No pipeline runs yet.")

    return {
        "source_filter" : source_map[source],
        "top_k"         : top_k,
        "prompt_version": prompt_v,
        "quick_query"   : quick if quick != "— select —" else None,
    }


# ============================================================
# MAIN APP
# ============================================================

def main():
    # ── Header ───────────────────────────────────────────────
    st.markdown("""
    <div class="main-header">
    <h2 style="margin:0"><span style="display:inline-block;width:30px;height:20px;vertical-align:middle;margin-right:8px;background:linear-gradient(to bottom,#CE1126 33%,#FCD116 33%,#FCD116 66%,#006B3F 66%);border-radius:2px;position:relative;"><span style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);color:#000;font-size:12px;line-height:1;">★</span></span>Ghana Elections Chatbot</h2>
        <p style="margin:0.3rem 0 0; opacity:0.85; font-size:0.9rem">
            Powered by Ghana 2025 Budget Statement &amp; Ghana Election Results
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ──────────────────────────────────────────────
    settings = render_sidebar()

    # ── Load pipeline ─────────────────────────────────────────
    pipeline = load_pipeline()
    if isinstance(pipeline, str):
        st.error(f"Pipeline failed to load: {pipeline}")
        st.info("Make sure you have run:\n"
                "1. `python part_a_data_engineering.py`\n"
                "2. `python part_b_retrieval.py`\n"
                "3. Set `GEMINI_API_KEY` in your environment or Streamlit secrets")
        st.stop()

    # ── Session state ─────────────────────────────────────────
    if "history" not in st.session_state:
        st.session_state.history = []   # list of {query, result}

    # ── Chat input ────────────────────────────────────────────
    prefill = settings["quick_query"] or ""
    user_query = st.chat_input(
        "Ask about Ghana's 2025 Budget or Election Results …",
        key="chat_input",
    )

    # Handle quick query button from sidebar
    if prefill and not user_query:
        user_query = prefill

    # ── Process query ─────────────────────────────────────────
    if user_query:
        # Show user message
        with st.chat_message("user"):
            st.write(user_query)

        # Run pipeline with spinner
        with st.chat_message("assistant"):
            with st.spinner("Retrieving and generating …"):
                result = pipeline.run(
                    query          = user_query,
                    source_filter  = settings["source_filter"],
                    prompt_version = settings["prompt_version"],
                    top_k          = settings["top_k"],
                )

            # ── Stage display tabs ────────────────────────────
            tab1, tab2, tab3, tab4 = st.tabs([
                "💬 Response",
                "📄 Retrieved Chunks",
                "✂️ Context & Prompt",
                "📋 Full Pipeline Log",
            ])

            with tab1:
                render_response(result)

            with tab2:
                render_retrieved_chunks(result["retrieved_chunks"])

            with tab3:
                render_context(result["context_text"], result["used_chunks"])
                render_prompt(result["full_prompt"])

            with tab4:
                st.caption(f"Run ID: `{result['run_id']}`")
                # Show stage-by-stage summary
                log_data = result.get("pipeline_log", {})
                for stage_key, stage_data in log_data.get("stages", {}).items():
                    with st.expander(
                        f"Stage {stage_data['stage']}: {stage_data['name']} "
                        f"(+{stage_data['elapsed_s']}s)",
                        expanded=False,
                    ):
                        display = {
                            k: v for k, v in stage_data.items()
                            if k not in ("full_prompt", "context_text", "response")
                        }
                        st.json(display)

        # Add to history
        st.session_state.history.append({"query": user_query, "result": result})

    # ── Chat history ──────────────────────────────────────────
    if st.session_state.history:
        st.markdown("---")
        st.markdown("### 🕓 Conversation history")
        for i, item in enumerate(reversed(st.session_state.history[:-1]), 1):
            with st.expander(f"Q{len(st.session_state.history)-i}: {item['query'][:70]}"):
                st.write(item["result"]["response"])

    # ── Footer ────────────────────────────────────────────────
    st.markdown("---")


if __name__ == "__main__":
    main()
