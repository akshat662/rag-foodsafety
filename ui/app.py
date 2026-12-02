"""Streamlit demo UI for the FSSAI RAG QA system.

A thin front end over the existing pipeline: retrieval goes through
eval.run_generation._retrieve (the same arm dispatch the API and the frozen
evaluations use) and generation through src.generate.generate. No retrieval
or generation logic lives here.

Run from the repo root:
    venv/bin/python -m streamlit run ui/app.py
"""

import os
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)  # store and log paths in the pipeline are relative to the repo root
sys.path.insert(0, str(ROOT))


def _load_dotenv(path: Path) -> None:
    """Put KEY=value lines from .env into os.environ (existing values win)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")

from eval.run_generation import _retrieve  # noqa: E402
from scripts.recall_at_k_large import get_large_collection  # noqa: E402
from src.config import GENERATOR_OPENAI_GPT4O_MINI  # noqa: E402
from src.generate import generate  # noqa: E402
from src.retrieval import rerank  # noqa: E402

# ---------------------------------------------------------------- settings

ARMS = {
    "Hybrid (keyword + meaning)": "B",
    "Dense (meaning only)": "A",
    "Hybrid + reranker": "C",
}
# Only GPT-4o-mini: Groq returned 404 "model does not exist" for the original
# Qwen generator (GENERATOR) on 3 Dec 2026. GPT-4o-mini is the generator the
# v2 evaluation already used, so the demo matches the latest recorded results.
GENERATORS = {
    "GPT-4o-mini via OpenAI": GENERATOR_OPENAI_GPT4O_MINI,
}
CORPORA = {
    "Large: 9 chapters, 263 clauses": "large",
    "Small: 3 chapters, 124 clauses": "small",
}
EXAMPLES = {
    "Simple lookup": "What is the maximum amount of water permitted in wheat flour (atta) before it is considered out of specification?",
    "Cross-reference (Khoa → ghee)": "What Reichert Meissl value and Polenske value must the fat extracted from Khoa meet?",
    "Comparison (cloves vs cocoa)": "Which has the stricter (lower) maximum acid-insoluble-ash limit: powdered cloves or cocoa powder?",
    "Out of scope (should refuse)": "What certification requirements must a product meet to be legally labelled 'organic' under FSSAI rules?",
}

st.set_page_config(page_title="FSSAI Food Safety Q&A", page_icon="🧪", layout="wide")


@st.cache_resource(show_spinner="Loading search index and models (first run only)...")
def load_collection(corpus: str):
    """Return the Chroma collection for `corpus` and warm up every model once.

    The same collection object must be reused across queries: the BM25 index
    is cached per collection object.
    """
    collection = get_large_collection() if corpus == "large" else None
    pool = _retrieve("B", "warmup query", collection)
    rerank.rerank("warmup query", pool, k=1)
    return collection


def run(question: str, arm: str, corpus: str, generator) -> dict:
    """Retrieve then generate, timing each stage. Errors are returned, not raised."""
    collection = load_collection(corpus)
    t0 = time.monotonic()
    chunks = _retrieve(arm, question, collection)
    t1 = time.monotonic()
    out = {"chunks": chunks, "retrieval_ms": (t1 - t0) * 1000, "result": None, "error": None}
    try:
        out["result"] = generate(question, chunks, generator)
    except Exception as exc:  # noqa: BLE001 -- show provider errors (e.g. 429) in the UI
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["generation_ms"] = (time.monotonic() - t1) * 1000
    return out


def show_answer(out: dict) -> None:
    if out["error"]:
        st.error(f"Answer generation failed: {out['error']}")
        return
    result = out["result"]
    if result.abstained:
        st.warning(
            "**No answer.** The retrieved clauses don't contain enough information, "
            "so the system refused instead of guessing."
        )
    else:
        st.success(result.answer)
        if result.citations:
            st.markdown("**Cited clauses:** " + "  ".join(f"`{c}`" for c in result.citations))


def show_evidence(chunks, expanded: bool = False) -> None:
    for i, c in enumerate(chunks, 1):
        with st.expander(f"#{i}  Clause {c.clause}: {c.heading}  (Chapter {c.chapter}, page {c.page})", expanded=expanded):
            st.text(c.text)


def example_buttons(key: str) -> None:
    cols = st.columns(len(EXAMPLES))
    for col, (label, q) in zip(cols, EXAMPLES.items()):
        if col.button(label, key=f"{key}-{label}", use_container_width=True):
            st.session_state[key] = q


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("Settings")
    corpus = CORPORA[st.selectbox("Regulation corpus", list(CORPORA))]
    generator = GENERATORS[st.selectbox("Answer model", list(GENERATORS))]
    st.divider()
    st.caption(
        "Source: FSSAI Food Products Standards and Food Additives Regulations, "
        "split clause by clause. Answers use only the 3 retrieved clauses. "
        "Search runs locally; only answer writing calls an external model."
    )

st.title("FSSAI Food Safety Q&A")
st.caption("Ask about Indian food product standards. Every answer cites its clause, or the system refuses.")

tab_ask, tab_compare, tab_eval = st.tabs(["Ask", "Compare search methods", "Evaluation"])

# ---------------------------------------------------------------- Ask

with tab_ask:
    example_buttons("ask_q")
    question = st.text_area("Your question", key="ask_q", height=80)
    arm_label = st.radio("Search method", list(ARMS), horizontal=True)
    if st.button("Ask", type="primary", disabled=len(question.strip()) < 3):
        with st.spinner("Searching the regulations and writing the answer..."):
            out = run(question.strip(), ARMS[arm_label], corpus, generator)
        show_answer(out)
        m1, m2 = st.columns(2)
        m1.metric("Search time", f"{out['retrieval_ms']:,.0f} ms")
        m2.metric("Answer time", f"{out['generation_ms']:,.0f} ms")
        st.subheader("Evidence: the 3 clauses the answer was allowed to use")
        show_evidence(out["chunks"])

# ---------------------------------------------------------------- Compare

with tab_compare:
    st.write("Run one question through all three search methods and compare what each finds.")
    example_buttons("cmp_q")
    cq = st.text_area("Question", key="cmp_q", height=80)
    if st.button("Compare", type="primary", disabled=len(cq.strip()) < 3):
        cols = st.columns(3)
        for col, (label, arm) in zip(cols, ARMS.items()):
            with col:
                st.subheader(label)
                with st.spinner("Running..."):
                    out = run(cq.strip(), arm, corpus, generator)
                st.metric("Search time", f"{out['retrieval_ms']:,.0f} ms")
                st.markdown("**Retrieved:** " + ", ".join(f"`{c.clause}`" for c in out["chunks"]))
                show_answer(out)
                show_evidence(out["chunks"])

# ---------------------------------------------------------------- Evaluation

with tab_eval:
    st.write(
        "Questions and their correct clauses were written and **frozen in git before any method was run**, "
        "so the results could not be tuned to the test. Full reports are in `reports/`."
    )
    st.subheader("Finding the right clause (40 questions, 263 clauses)")
    st.table({
        "Method": ["Dense (meaning only)", "Hybrid (keyword + meaning)", "Hybrid + reranker"],
        "Right clause ranked 1st": ["87.5%", "97.5%", "85.0%"],
        "Right clause in top 3": ["92.5%", "100%", "100%"],
        "Correct refusals (out of 10)": ["10", "9", "9"],
    })
    st.subheader("Speed under load (10 users, CPU, search only, 124-clause corpus)")
    st.table({
        "Method": ["Dense (meaning only)", "Hybrid (keyword + meaning)", "Hybrid + reranker"],
        "Median time": ["120 ms", "140 ms", "9,800 ms"],
        "Requests per second": ["81.2", "69.9", "0.9"],
    })
    st.info(
        "Decision: **Hybrid is the default.** It finds the right clause in the top 3 every time, "
        "and the reranker adds about 70x latency under load. The reranker also caused the worst "
        "failure (cloves vs cocoa: confident answer about the wrong product)."
    )
    st.caption("Sources: reports/v2_evaluation_report.md, reports/recall_v2_large_corpus.json, loadtest/results.md")
