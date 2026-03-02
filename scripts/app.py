"""
Streamlit UI for the Bug Localization pipeline.

Run:
    streamlit run scripts/app.py
"""

import sys
import json
import time
from pathlib import Path

import streamlit as st
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from code_parser import CodeParser
from neo4j_loader import Neo4jKnowledgeGraph
from llm_cypher import generate_cypher_from_bug, regenerate_cypher_with_error
from query_validator import validate_cypher, run_cypher_safe
from ranker import rank_candidates

PROJECT_ROOT = Path(__file__).parent.parent
SRC_DIR = PROJECT_ROOT / "aspectj" / "weaver"
PARSED_FILE = PROJECT_ROOT / "outputs" / "json" / "code_structure.json"
BUG_REPORTS_DIR = PROJECT_ROOT / "bug_reports"
MAX_SELF_HEAL_RETRIES = 1

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Bug Localizer",
    page_icon="🐞",
    layout="wide",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .block-container { padding-top: 2rem; }
    .stMetric { background: #f8f9fa; border-radius: 8px; padding: 12px; }
    div[data-testid="stMetric"] {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 15px;
    }
    .score-high { color: #d63384; font-weight: 700; }
    .score-mid  { color: #fd7e14; font-weight: 600; }
    .score-low  { color: #6c757d; }
</style>
""", unsafe_allow_html=True)

# ── Session state helpers ────────────────────────────────────────────────────

def get_kg() -> Neo4jKnowledgeGraph:
    if "kg" not in st.session_state or st.session_state.kg is None:
        st.session_state.kg = None
    return st.session_state.kg


def set_kg(kg: Neo4jKnowledgeGraph):
    st.session_state.kg = kg


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("Bug Localizer")
    st.caption("KG + LLM + BM25 + Graph Ranking")

    st.divider()
    st.subheader("1. Knowledge Graph")

    col_a, col_b = st.columns(2)
    with col_a:
        neo4j_connected = get_kg() is not None and get_kg().driver is not None
        if neo4j_connected:
            st.success("Neo4j connected", icon="✅")
        else:
            st.warning("Not connected", icon="⚠️")

    with col_b:
        if st.button("Connect & Load KG", use_container_width=True):
            with st.spinner("Connecting to Neo4j..."):
                try:
                    kg = Neo4jKnowledgeGraph()
                    if not kg.driver:
                        st.error("Could not connect to Neo4j. Is it running?")
                    else:
                        if not PARSED_FILE.exists():
                            with st.spinner("Parsing Java source..."):
                                parser = CodeParser(str(SRC_DIR))
                                parsed = parser.parse_directory()
                                PARSED_FILE.parent.mkdir(parents=True, exist_ok=True)
                                PARSED_FILE.write_text(json.dumps(parsed, indent=2))

                        with open(PARSED_FILE, encoding="utf-8") as f:
                            parsed_data = json.load(f)

                        with st.spinner("Loading into Neo4j..."):
                            kg.clear_database()
                            kg.create_indexes()
                            kg.load_parsed_data(parsed_data)

                        set_kg(kg)
                        st.success("Knowledge graph loaded!")
                        st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")

    if neo4j_connected:
        stats = get_kg().graph_stats()
        st.markdown(
            f"**Nodes:** {stats.get('total_nodes', '?')} &nbsp;|&nbsp; "
            f"**Edges:** {stats.get('total_edges', '?')} &nbsp;|&nbsp; "
            f"**Classes:** {stats.get('classes', '?')}"
        )

    st.divider()
    st.subheader("2. Scoring Weights")
    alpha = st.slider("α (BM25 weight)", 0.0, 1.0, 0.7, 0.05)
    beta = round(1.0 - alpha, 2)
    st.markdown(f"β (Graph weight) = **{beta}**")

    st.divider()
    st.subheader("3. Settings")
    top_n = st.slider("Show top N results", 5, 50, 15)

# ── Main area ────────────────────────────────────────────────────────────────

st.header("Bug Report Analysis")

tab_file, tab_paste = st.tabs(["Load from file", "Paste bug report"])

bug_text = ""

with tab_file:
    bug_files = sorted(BUG_REPORTS_DIR.glob("*.txt")) if BUG_REPORTS_DIR.exists() else []
    if bug_files:
        selected_file = st.selectbox(
            "Select a bug report",
            bug_files,
            format_func=lambda f: f.stem,
        )
        if selected_file:
            bug_text = selected_file.read_text(encoding="utf-8")
            with st.expander("Bug report content", expanded=False):
                st.text(bug_text)
    else:
        st.info(f"No .txt files found in `{BUG_REPORTS_DIR}`")

with tab_paste:
    pasted = st.text_area(
        "Paste your bug report here",
        height=250,
        placeholder="Bug ID: ...\nSummary: ...\nStack Trace: ...",
    )
    if pasted.strip():
        bug_text = pasted.strip()

st.divider()

# ── Run localization ─────────────────────────────────────────────────────────

if st.button("Localize Bug", type="primary", use_container_width=True, disabled=not bug_text):
    kg = get_kg()
    if kg is None or kg.driver is None:
        st.error("Connect to Neo4j first (sidebar).")
        st.stop()

    progress = st.progress(0, text="Generating Cypher via LLM...")
    log_area = st.expander("Pipeline log", expanded=True)
    logs = []

    def log(msg: str):
        logs.append(msg)
        log_area.code("\n".join(logs), language="text")

    # Step 1: LLM Cypher generation
    cypher, params = "", {}
    cypher_ok = False
    try:
        cypher, params = generate_cypher_from_bug(bug_text)
        log(f"[LLM] Generated Cypher:\n{cypher}")
        if params:
            log(f"[LLM] Params: {params}")
        cypher_ok = True
    except Exception as e:
        log(f"[LLM] Failed: {e}")

    progress.progress(25, text="Validating query...")

    # Step 2: Validate + execute (with self-heal)
    records = []
    if cypher_ok:
        is_valid, val_err = validate_cypher(cypher)
        if not is_valid:
            log(f"[Validator] Rejected: {val_err}")
            cypher_ok = False
        else:
            log("[Validator] Passed schema & safety checks")

    if cypher_ok:
        recs, err = run_cypher_safe(kg.driver, cypher, params)
        if err:
            log(f"[Neo4j] Error: {err}")
            log("[Self-heal] Asking LLM to fix...")
            try:
                cypher, params = regenerate_cypher_with_error(bug_text, cypher, err)
                log(f"[Self-heal] Regenerated Cypher:\n{cypher}")
                recs, err = run_cypher_safe(kg.driver, cypher, params)
                if err:
                    log(f"[Neo4j] Still failed: {err}")
                else:
                    records = [dict(r) for r in recs]
                    log(f"[Neo4j] Returned {len(records)} row(s) after self-heal")
            except Exception as e:
                log(f"[Self-heal] Failed: {e}")
        else:
            records = [dict(r) for r in recs]
            log(f"[Neo4j] Returned {len(records)} row(s)")

    progress.progress(50, text="Ranking candidates...")

    # Step 3: Fallback if needed
    if not records:
        log("[Fallback] Using all classes as candidates")
        docs = kg.get_all_class_documents()
        records = [{"class_name": d["full_name"], "file_path": d["file_path"]} for d in docs]

    # Step 4: Rank
    ranked = rank_candidates(bug_text, records, kg, alpha=alpha, beta=beta)
    log(f"[Ranker] Scored {len(ranked)} candidates (α={alpha}, β={beta})")

    progress.progress(100, text="Done!")
    time.sleep(0.3)
    progress.empty()

    st.session_state["ranked"] = ranked
    st.session_state["cypher_used"] = cypher
    st.session_state["top_n"] = top_n

# ── Results ──────────────────────────────────────────────────────────────────

if "ranked" in st.session_state and st.session_state["ranked"]:
    ranked = st.session_state["ranked"]
    top_n_display = st.session_state.get("top_n", 15)

    st.divider()
    st.subheader("Results")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total candidates", len(ranked))
    col2.metric("Top score", ranked[0]["score"] if ranked else 0)
    col3.metric("Top class", ranked[0]["class_name"].split(".")[-1] if ranked else "-")

    st.markdown("")

    # Table
    df = pd.DataFrame(ranked[:top_n_display])
    df.index = range(1, len(df) + 1)
    df.index.name = "Rank"
    df.columns = ["Class", "File Path", "Score", "BM25", "Graph"]

    st.dataframe(
        df.style.background_gradient(subset=["Score"], cmap="RdYlGn_r")
        .format({"Score": "{:.4f}", "BM25": "{:.4f}", "Graph": "{:.4f}"}),
        use_container_width=True,
        height=min(40 * len(df) + 50, 650),
    )

    # Score breakdown chart
    st.subheader("Score Breakdown (top 10)")
    chart_data = pd.DataFrame(ranked[:10])
    chart_data["short_name"] = chart_data["class_name"].apply(lambda x: x.split(".")[-1])
    chart_df = chart_data.set_index("short_name")[["bm25_norm", "graph_norm"]].rename(
        columns={"bm25_norm": "BM25", "graph_norm": "Graph"}
    )
    st.bar_chart(chart_df)

    # Cypher used
    if st.session_state.get("cypher_used"):
        with st.expander("Generated Cypher query"):
            st.code(st.session_state["cypher_used"], language="cypher")
