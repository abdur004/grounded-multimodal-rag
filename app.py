"""Interactive explorer and PDF QA UI for the DocVQA N=250 multimodal RAG study.

Run locally:
    python -m streamlit run app.py
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
import re
import string
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

try:
    import fitz  # PyMuPDF
    HAS_PYMUPDF = True
except ImportError:
    HAS_PYMUPDF = False

try:
    from rank_bm25 import BM25Okapi, BM25Plus
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


st.set_page_config(
    page_title="Grounded Multimodal RAG",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
FIGURES_DIR = ROOT_DIR / "figures"
LOW_TEXT_WORD_THRESHOLD = 20

COLORS = {
    "A": "#3B6FA0",
    "B": "#D97706",
    "C": "#0F766E",
}

TAG_ORDER = [
    "wrong_answer_on_gold_page",
    "wrong_retrieved_doc_cited",
    "rrf_evicted_or_demoted",
    "out_of_context_cite",
    "retrieval_miss",
    "ocr_text_corruption",
]

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1240px; }
    .card {
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.75rem;
        background: #FFFFFF;
    }
    .metric-box {
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
        background: #F8FAFC;
    }
    .metric-label { font-size: 0.75rem; color: #475569; text-transform: uppercase; letter-spacing: 0.03em; }
    .metric-value { font-size: 1.4rem; font-weight: 600; color: #0F172A; margin: 0.1rem 0; }
    .metric-sub { font-size: 0.8rem; color: #334155; }
    .chip {
        display: inline-block;
        padding: 0.12rem 0.48rem;
        border-radius: 4px;
        font-size: 0.74rem;
        font-weight: 500;
        margin-right: 0.25rem;
    }
    .chip-ok { background: #DCFCE7; color: #166534; }
    .chip-bad { background: #FEE2E2; color: #991B1B; }
    .chip-warn { background: #FEF3C7; color: #92400E; }
    .chip-neutral { background: #E2E8F0; color: #1E293B; }
    .note-box {
        border-left: 3px solid #475569;
        background: #F8FAFC;
        padding: 0.7rem 0.95rem;
        font-size: 0.9rem;
        color: #1E293B;
        margin: 0.6rem 0 0.9rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_csv(path_str: str) -> Optional[pd.DataFrame]:
    p = Path(path_str)
    return pd.read_csv(p) if p.exists() else None


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def normalize_text(text: str) -> str:
    s = (text or "").lower().strip()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def token_overlap_ratio(quote: str, page_text: str) -> float:
    q_toks = [t for t in normalize_text(quote).split() if len(t) > 1]
    if not q_toks:
        return 0.0
    p_set = set(normalize_text(page_text).split())
    return sum(1 for t in q_toks if t in p_set) / len(q_toks)


def cosine_tfidf_scores(query: str, docs: List[str]) -> List[float]:
    n = len(docs)
    q_toks = tokenize(query)
    if n == 0 or not q_toks:
        return [0.0] * n
    doc_toks = [tokenize(d) for d in docs]
    df: Counter[str] = Counter()
    for toks in doc_toks:
        df.update(set(toks))
    idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}

    def vec(toks: List[str]) -> Dict[str, float]:
        return {t: (1.0 + math.log(cnt)) * idf.get(t, 1.0) for t, cnt in Counter(toks).items()}

    qv = vec(q_toks)
    qn = math.sqrt(sum(v * v for v in qv.values())) or 1e-9
    out = []
    for toks in doc_toks:
        dv = vec(toks)
        dn = math.sqrt(sum(v * v for v in dv.values())) or 1e-9
        dot = sum(val * dv.get(t, 0.0) for t, val in qv.items())
        out.append(dot / (qn * dn))
    return out


def rank_pages(
    query: str,
    pages: List[Dict[str, Any]],
    w_bm25: float = 1.0,
    w_tfidf: float = 1.0,
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    texts = [p["text"] if p["text"].strip() else "" for p in pages]
    has_any_text = any(tokenize(t) for t in texts)

    if has_any_text and HAS_BM25:
        tokenized = [tokenize(t) if t else ["_empty_"] for t in texts]
        # BM25Okapi IDF is 0 when df=N/2 (e.g., 1 of 2 pages); BM25Plus stays positive on tiny PDFs.
        bm25_cls = BM25Plus if len(pages) < 5 else BM25Okapi
        bm25 = bm25_cls(tokenized)
        bm25_scores = [float(s) for s in bm25.get_scores(tokenize(query))]
    elif has_any_text:
        q_set = set(tokenize(query))
        bm25_scores = [float(sum(1 for t in tokenize(t) if t in q_set)) for t in texts]
    else:
        bm25_scores = [0.0] * len(pages)

    tfidf_scores = cosine_tfidf_scores(query, texts) if has_any_text else [0.0] * len(pages)

    b_rank = {int(idx): r + 1 for r, idx in enumerate(np.argsort(-np.array(bm25_scores)))}
    t_rank = {int(idx): r + 1 for r, idx in enumerate(np.argsort(-np.array(tfidf_scores)))}

    ranked = []
    for i, page in enumerate(pages):
        rrf = (w_bm25 / (rrf_k + b_rank[i])) + (w_tfidf / (rrf_k + t_rank[i]))
        ranked.append({
            **page,
            "bm25_score": bm25_scores[i],
            "tfidf_score": tfidf_scores[i],
            "bm25_rank": b_rank[i],
            "tfidf_rank": t_rank[i],
            "rrf_score": float(rrf),
        })
    ranked.sort(key=lambda x: (-x["rrf_score"], -(x["bm25_score"] + x["tfidf_score"]), x["page_id"]))
    return ranked


def extract_pages(uploaded_files: Sequence[Any], dpi: int = 130, max_pages: int = 30) -> List[Dict[str, Any]]:
    pages: List[Dict[str, Any]] = []
    seen_ids: Counter[str] = Counter()
    for up in uploaded_files:
        raw = up.getvalue()
        stem = Path(up.name).stem
        if up.name.lower().endswith(".pdf"):
            if not HAS_PYMUPDF:
                st.error("PyMuPDF is missing. Install it with `pip install PyMuPDF`.")
                return []
            doc = fitz.open(stream=raw, filetype="pdf")
            for p_idx in range(min(len(doc), max_pages - len(pages))):
                page = doc[p_idx]
                pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72.0, dpi / 72.0), alpha=False)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                text = " ".join(page.get_text("text").split())
                base_id = f"{stem}_p{p_idx + 1}"
                seen_ids[base_id] += 1
                page_id = base_id if seen_ids[base_id] == 1 else f"{base_id}_{seen_ids[base_id]}"
                pages.append({
                    "page_id": page_id,
                    "source_file": up.name,
                    "page_num": p_idx + 1,
                    "image": img,
                    "text": text,
                    "word_count": len(text.split()),
                    "is_low_text": len(text.split()) < LOW_TEXT_WORD_THRESHOLD,
                })
            doc.close()
        else:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            seen_ids[stem] += 1
            page_id = stem if seen_ids[stem] == 1 else f"{stem}_{seen_ids[stem]}"
            pages.append({
                "page_id": page_id,
                "source_file": up.name,
                "page_num": 1,
                "image": img,
                "text": "",
                "word_count": 0,
                "is_low_text": True,
            })
        if len(pages) >= max_pages:
            break
    return pages


def img_to_b64_jpeg(img: Image.Image, max_side: int = 1024, quality: int = 85) -> str:
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def match_doc_id(raw_cited: str, retrieved_ids: Sequence[str]) -> str:
    """Clean cited ID and avoid substring collisions (e.g., doc_1 inside doc_13493_p13)."""
    cleaned = raw_cited.strip("[]'\" `.,;")
    if cleaned in retrieved_ids:
        return cleaned
    for d_id in sorted(retrieved_ids, key=len, reverse=True):
        pattern = rf"(?<![A-Za-z0-9_]){re.escape(d_id)}(?![A-Za-z0-9_])"
        if re.search(pattern, cleaned):
            return d_id
    return cleaned


def parse_json_response(raw_text: str, retrieved_ids: Sequence[str]) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.MULTILINE).strip()
    parsed = None
    json_valid = False
    candidates = [cleaned]
    m = re.search(r"\{[^{}]*\}", cleaned, flags=re.DOTALL)
    if m:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                parsed = obj
                json_valid = True
                break
        except Exception:
            continue

    if parsed is not None:
        answer = str(parsed.get("answer", "")).strip()
        raw_cited = str(parsed.get("cited_doc_id", parsed.get("doc_id", ""))).strip()
        evidence = str(parsed.get("evidence", "")).strip()
    else:
        answer = cleaned[:250]
        raw_cited = ""
        for d_id in sorted(retrieved_ids, key=len, reverse=True):
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(d_id)}(?![A-Za-z0-9_])", cleaned):
                raw_cited = d_id
                break
        evidence = ""

    cited = match_doc_id(raw_cited, retrieved_ids)
    return {
        "answer": answer,
        "cited_doc_id": cited,
        "evidence": evidence,
        "json_valid": json_valid,
        "in_context": cited in set(retrieved_ids),
        "raw_output": text,
    }


def call_vlm_endpoint(
    base_url: str,
    api_key: str,
    model_name: str,
    question: str,
    top_pages: List[Dict[str, Any]],
    include_text: bool = True,
) -> Tuple[str, float]:
    content: List[Dict[str, Any]] = []
    for rank, pg in enumerate(top_pages, start=1):
        label = f"[Rank {rank} | doc_id: {pg['page_id']}]"
        if include_text and pg["text"]:
            label += f"\nText excerpt: {pg['text'][:600]}"
        content.append({"type": "text", "text": label})
        b64 = img_to_b64_jpeg(pg["image"])
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    content.append({
        "type": "text",
        "text": (
            f"Question: {question}\n"
            "Use the document pages above to answer. Respond with one JSON object containing: "
            '"answer" (concise phrase), "cited_doc_id" (exact doc_id), '
            'and "evidence" (short quote under 15 words or visual location).'
        ),
    })

    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 220,
        "temperature": 0.0,
    }
    t0 = time.perf_counter()
    resp = requests.post(url, headers=headers, json=payload, timeout=90)
    elapsed = time.perf_counter() - t0
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"], elapsed


def format_snippet(text: str, query: str, max_chars: int = 340) -> str:
    if not text.strip():
        return "_No embedded text on this page (scanned image, chart, or handwriting)._"
    q_terms = [t for t in set(tokenize(query)) if len(t) > 2]
    low = text.lower()
    start = 0
    for term in q_terms:
        idx = low.find(term)
        if idx != -1:
            start = max(0, idx - 80)
            break
    snippet = text[start:start + max_chars]
    if start > 0:
        snippet = "..." + snippet
    if start + max_chars < len(text):
        snippet += "..."
    # Escape $ so dollar amounts do not trigger Streamlit's LaTeX math parser
    snippet = snippet.replace("$", r"\$")
    for term in q_terms:
        snippet = re.sub(rf"\b({re.escape(term)})\b", r"**\1**", snippet, flags=re.IGNORECASE)
    return snippet


def find_pipeline_row(df: pd.DataFrame, prefix: str) -> pd.Series:
    matches = df[df["Pipeline"].str.startswith(prefix, na=False)]
    if matches.empty:
        raise ValueError(f"Expected pipeline starting with '{prefix}' in benchmark_summary.csv")
    return matches.iloc[0]


summary_df = load_csv(str(DATA_DIR / "benchmark_summary.csv"))
ablation_df = load_csv(str(DATA_DIR / "ablation_retrieval.csv"))
failure_df = load_csv(str(ROOT_DIR / "failure_cases_annotated.csv"))


with st.sidebar:
    st.markdown("### Settings")
    backend_mode = st.radio(
        "PDF QA backend",
        ["Local CPU retrieval only", "OpenAI-compatible VLM API"],
        index=0,
        help=(
            "Local mode runs PyMuPDF rendering plus BM25/TF-IDF retrieval on CPU with no API key. "
            "API mode sends rendered PDF page images to a vision-capable endpoint."
        ),
    )

    api_base_url = ""
    api_key = ""
    api_model = ""
    include_text_in_vlm = True
    if backend_mode == "OpenAI-compatible VLM API":
        api_base_url = st.text_input("Base URL", value="https://api.openai.com/v1")
        api_key = st.text_input("API key (session only)", type="password")
        api_model = st.text_input("Model", value="gpt-4o-mini")
        include_text_in_vlm = st.checkbox("Include extracted text excerpts", value=True)
        st.caption("Keys stay in memory for this session and are not stored.")

    st.divider()
    st.markdown("**Open-weights GPU demo**")
    st.caption(
        "For `vidore/colSmol-256M` + 4-bit `Qwen2-VL-2B-Instruct` without an API key, "
        "run `demo_gradio_colab.ipynb` on a Colab T4."
    )

    st.divider()
    st.markdown("**Logged run**")
    st.markdown(
        "- Dataset: DocVQA validation\n"
        "- Subset: 250 QA / 166 unique pages\n"
        "- Seed: 42, Top-k: 3\n"
        "- Retriever: ColSmol-256M (FP16)\n"
        "- Generators: Qwen2.5-1.5B / Qwen2-VL-2B (4-bit NF4)\n"
        "- Hardware: Tesla T4 (14.56 GB VRAM)"
    )


st.title("Grounded Multimodal RAG")
st.caption(
    "Controlled comparison of OCR text RAG, ColSmol-256M + Qwen2-VL-2B visual RAG, "
    "and hybrid RRF on DocVQA (N=250), with an interactive PDF upload and citation-check tab."
)

tab_pdf, tab_bench, tab_ablation, tab_failures = st.tabs([
    "PDF QA",
    "Benchmark (N=250)",
    "RRF Ablation",
    "Failure Cases",
])


with tab_pdf:
    col_up, col_ctrl = st.columns([2.2, 1.2], gap="large")
    with col_up:
        uploaded_files = st.file_uploader(
            "Upload PDF(s) or page images",
            type=["pdf", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
            help="Renders up to 30 pages locally via PyMuPDF.",
        )
        question = st.text_input(
            "Question",
            placeholder="e.g., What is the basic earnings per share for the previous year?",
        )

    with col_ctrl:
        top_k = st.slider("Top-k pages", min_value=1, max_value=5, value=3)
        render_dpi = st.slider("Render DPI", min_value=96, max_value=200, value=130, step=16)
        w1, w2 = st.columns(2)
        with w1:
            w_bm25 = st.slider("BM25 weight", 0.0, 3.0, 1.0, 0.25)
        with w2:
            w_tfidf = st.slider("TF-IDF weight", 0.0, 3.0, 1.0, 0.25)
        rrf_k = st.number_input("RRF k", min_value=1, max_value=120, value=60, step=5)

    if not uploaded_files:
        st.markdown(
            '<div class="note-box">'
            "Upload a multi-page PDF to render pages, flag low-text/scanned pages "
            f"(&lt; {LOW_TEXT_WORD_THRESHOLD} embedded words), and test weighted BM25 + TF-IDF ranking. "
            "Enable the OpenAI-compatible VLM API in the sidebar to send page images for grounded answers "
            "and citation checks. Note: this CPU app does not run ColSmol-256M or Qwen2-VL locally; "
            "use <code>demo_gradio_colab.ipynb</code> for the T4 GPU pipeline."
            "</div>",
            unsafe_allow_html=True,
        )
        preview_img = FIGURES_DIR / "sample_documents_preview.jpg"
        if preview_img.exists():
            st.image(str(preview_img), caption="Three pages from the N=250 DocVQA subset", width="stretch")
    else:
        with st.spinner("Rendering pages..."):
            pages = extract_pages(uploaded_files, dpi=render_dpi, max_pages=30)

        if pages:
            low_text_count = sum(1 for p in pages if p["is_low_text"])
            total_words = sum(p["word_count"] for p in pages)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Pages loaded", len(pages))
            c2.metric("Embedded words", f"{total_words:,}")
            c3.metric("Low-text pages", low_text_count)
            c4.metric("Backend", "VLM API" if backend_mode.startswith("OpenAI") else "CPU lexical")

            if total_words == 0:
                st.warning(
                    "No embedded text found in the uploaded file(s). "
                    "Local BM25/TF-IDF retrieval cannot rank pure image pages meaningfully; "
                    "use the Colab T4 notebook (`demo_gradio_colab.ipynb`) for visual retrieval."
                )
            elif low_text_count > 0:
                st.info(
                    f"{low_text_count} of {len(pages)} page(s) have fewer than {LOW_TEXT_WORD_THRESHOLD} embedded words "
                    "and may be scanned, chart-heavy, or image-only."
                )

            run_clicked = st.button("Run", type="primary", disabled=not bool(question.strip()))
            if run_clicked and question.strip():
                t0 = time.perf_counter()
                ranked = rank_pages(question, pages, w_bm25=w_bm25, w_tfidf=w_tfidf, rrf_k=int(rrf_k))
                retr_ms = (time.perf_counter() - t0) * 1000.0
                top_pages = ranked[: min(top_k, len(ranked))]
                top_ids = [p["page_id"] for p in top_pages]

                if backend_mode.startswith("OpenAI"):
                    if not HAS_REQUESTS:
                        st.error("Install `requests` to call an external endpoint.")
                    elif not api_base_url.strip() or not api_model.strip():
                        st.error("Enter a base URL and model name in the sidebar.")
                    else:
                        with st.spinner(f"Calling {api_model}..."):
                            try:
                                raw_out, gen_s = call_vlm_endpoint(
                                    api_base_url, api_key, api_model, question, top_pages, include_text=include_text_in_vlm
                                )
                                parsed = parse_json_response(raw_out, top_ids)
                                cited_pg = next((p for p in top_pages if p["page_id"] == parsed["cited_doc_id"]), None)
                                overlap = (
                                    token_overlap_ratio(parsed["evidence"], cited_pg["text"])
                                    if (cited_pg and parsed["evidence"] and cited_pg["text"])
                                    else None
                                )

                                col_ans, col_audit = st.columns([1.4, 1.0])
                                with col_ans:
                                    esc_ans = html.escape(parsed["answer"] or "(empty)")
                                    esc_cite = html.escape(parsed["cited_doc_id"] or "none")
                                    esc_ev = html.escape(parsed["evidence"]) if parsed["evidence"] else "<em>not provided</em>"
                                    st.markdown(
                                        f'<div class="card">'
                                        f'<div class="metric-label">Answer</div>'
                                        f'<div style="font-size:1.2rem;font-weight:600;margin:0.25rem 0;">{esc_ans}</div>'
                                        f'<div style="font-size:0.88rem;"><strong>Cited page:</strong> <code>{esc_cite}</code></div>'
                                        f'<div style="font-size:0.86rem;color:#334155;margin-top:0.25rem;"><strong>Evidence:</strong> {esc_ev}</div>'
                                        f'<div style="font-size:0.78rem;color:#64748B;margin-top:0.4rem;">Retrieval {retr_ms:.1f} ms | Generation {gen_s:.2f} s</div>'
                                        f'</div>',
                                        unsafe_allow_html=True,
                                    )
                                with col_audit:
                                    in_ctx_chip = (
                                        '<span class="chip chip-ok">Pass</span>'
                                        if parsed["in_context"]
                                        else '<span class="chip chip-bad">Out of context</span>'
                                    )
                                    json_chip = (
                                        '<span class="chip chip-ok">Valid JSON</span>'
                                        if parsed["json_valid"]
                                        else '<span class="chip chip-warn">Fallback parsed</span>'
                                    )
                                    if overlap is None:
                                        ev_chip = '<span class="chip chip-neutral">No text to check</span>'
                                    elif overlap >= 0.5:
                                        ev_chip = f'<span class="chip chip-ok">{overlap:.0%} token match</span>'
                                    else:
                                        ev_chip = f'<span class="chip chip-warn">{overlap:.0%} token match</span>'
                                    st.markdown(
                                        f'<div class="card">'
                                        f'<div class="metric-label" style="margin-bottom:0.45rem;">Citation checks</div>'
                                        f'<div style="margin-bottom:0.35rem;">In-context ID: {in_ctx_chip}</div>'
                                        f'<div style="margin-bottom:0.35rem;">Evidence overlap: {ev_chip}</div>'
                                        f'<div>Format: {json_chip}</div>'
                                        f'</div>',
                                        unsafe_allow_html=True,
                                    )
                                with st.expander("Raw model output"):
                                    st.code(parsed["raw_output"], language="json")
                            except Exception as exc:
                                st.error(f"Endpoint error: {exc}")
                else:
                    st.caption(f"Ranked {len(pages)} pages on CPU in {retr_ms:.1f} ms (BM25 + TF-IDF RRF).")

                st.subheader(f"Top {len(top_pages)} retrieved pages")
                cols = st.columns(min(len(top_pages), 3))
                for i, pg in enumerate(top_pages):
                    with cols[i % len(cols)]:
                        st.image(pg["image"], width="stretch")
                        flag = " (low text)" if pg["is_low_text"] else ""
                        st.markdown(
                            f"**#{i + 1} `{pg['page_id']}`**{flag}\n\n"
                            f"`RRF {pg['rrf_score']:.4f}` | `BM25 #{pg['bm25_rank']} ({pg['bm25_score']:.2f})` | "
                            f"`TF-IDF #{pg['tfidf_rank']} ({pg['tfidf_score']:.2f})`"
                        )
                        st.caption(format_snippet(pg["text"], question))

                with st.expander("Full ranking table"):
                    rank_df = pd.DataFrame([
                        {
                            "Rank": i + 1,
                            "Page ID": p["page_id"],
                            "Words": p["word_count"],
                            "BM25 Rank": p["bm25_rank"],
                            "BM25": round(p["bm25_score"], 3),
                            "TF-IDF Rank": p["tfidf_rank"],
                            "TF-IDF": round(p["tfidf_score"], 3),
                            "RRF": round(p["rrf_score"], 5),
                        }
                        for i, p in enumerate(ranked)
                    ])
                    st.dataframe(rank_df, width="stretch", hide_index=True)
            else:
                with st.expander("Preview uploaded pages", expanded=False):
                    prev_cols = st.columns(min(4, len(pages)))
                    for i, pg in enumerate(pages[:8]):
                        with prev_cols[i % len(prev_cols)]:
                            st.image(pg["image"], width="stretch")
                            st.caption(f"`{pg['page_id']}` ({pg['word_count']} words)")


with tab_bench:
    if summary_df is None:
        st.warning("Missing `data/benchmark_summary.csv`.")
    else:
        row_a = find_pipeline_row(summary_df, "Baseline A")
        row_b = find_pipeline_row(summary_df, "Baseline B")
        row_c = find_pipeline_row(summary_df, "Method C")
        ooc_b = 1.0 - float(row_b["In-Context Cite Rate"])
        ooc_c = max(1e-9, 1.0 - float(row_c["In-Context Cite Rate"]))

        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(
            f'<div class="metric-box"><div class="metric-label">Recall@1 (B)</div>'
            f'<div class="metric-value">{row_b["Recall@1"]:.3f}</div>'
            f'<div class="metric-sub">+{(row_b["Recall@1"] - row_a["Recall@1"]) * 100:.1f} pts vs. A</div></div>',
            unsafe_allow_html=True,
        )
        k2.markdown(
            f'<div class="metric-box"><div class="metric-label">Token F1 (B)</div>'
            f'<div class="metric-value">{row_b["Token F1"]:.3f}</div>'
            f'<div class="metric-sub">+{(row_b["Token F1"] - row_a["Token F1"]) * 100:.1f} pts vs. A</div></div>',
            unsafe_allow_html=True,
        )
        k3.markdown(
            f'<div class="metric-box"><div class="metric-label">In-context cite (C)</div>'
            f'<div class="metric-value">{row_c["In-Context Cite Rate"]:.3f}</div>'
            f'<div class="metric-sub">Out-of-context {ooc_b * 100:.1f}% to {ooc_c * 100:.1f}% ({ooc_b / ooc_c:.1f}x lower than B)</div></div>',
            unsafe_allow_html=True,
        )
        k4.markdown(
            f'<div class="metric-box"><div class="metric-label">Max peak VRAM</div>'
            f'<div class="metric-value">{row_c["Max Peak VRAM (GB)"]:.2f} GB</div>'
            f'<div class="metric-sub">Isolated stages on 14.56 GB T4</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown("")
        all_metrics = [
            "Recall@1", "Recall@3", "MRR@3", "Exact Match",
            "Token F1", "ANLS", "Citation Acc", "In-Context Cite Rate", "JSON Valid Rate",
        ]
        selected_metrics = st.multiselect(
            "Metrics",
            all_metrics,
            default=["Recall@1", "Recall@3", "Exact Match", "Token F1", "ANLS", "Citation Acc"],
        )

        ordered_rows = [row_a, row_b, row_c]
        short_names = ["A: OCR + Text", "B: Vision + VLM", "C: Hybrid RRF"]
        if selected_metrics:
            fig_q = go.Figure()
            for r, sname, clr in zip(ordered_rows, short_names, [COLORS["A"], COLORS["B"], COLORS["C"]]):
                vals = [float(r[m]) for m in selected_metrics]
                fig_q.add_trace(go.Bar(
                    name=sname, x=selected_metrics, y=vals, marker_color=clr,
                    text=[f"{v:.2f}" for v in vals], textposition="outside",
                ))
            fig_q.update_layout(
                barmode="group",
                yaxis=dict(range=[0, 1.12], title="Score"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                margin=dict(t=40, b=30, l=40, r=20),
                height=400,
                template="plotly_white",
            )
            st.plotly_chart(fig_q, width="stretch")

        ec1, ec2 = st.columns(2)
        with ec1:
            st.markdown("**Total latency vs. Token F1 (bubble = peak VRAM)**")
            eff_df = pd.DataFrame(ordered_rows).copy()
            eff_df["Short"] = short_names
            fig_sc = px.scatter(
                eff_df, x="Avg Total Lat (s)", y="Token F1", size="Max Peak VRAM (GB)",
                color="Short", text="Short",
                color_discrete_map={s: COLORS[k] for s, k in zip(short_names, ["A", "B", "C"])},
                size_max=40, template="plotly_white",
            )
            fig_sc.update_traces(textposition="top center")
            fig_sc.update_layout(
                showlegend=False, yaxis=dict(range=[0.18, 0.56]), xaxis=dict(range=[1.5, 7.6]),
                height=330, margin=dict(t=20, b=30, l=40, r=20),
            )
            st.plotly_chart(fig_sc, width="stretch")

        with ec2:
            st.markdown("**Average latency breakdown**")
            fig_lat = go.Figure()
            fig_lat.add_trace(go.Bar(name="Retrieval", x=short_names, y=[r["Avg Retr Lat (s)"] for r in ordered_rows], marker_color="#64748B"))
            fig_lat.add_trace(go.Bar(
                name="Generation", x=short_names, y=[r["Avg Gen Lat (s)"] for r in ordered_rows],
                marker_color="#DC2626", text=[f"{r['Avg Total Lat (s)']:.2f}s" for r in ordered_rows],
                textposition="outside",
            ))
            fig_lat.update_layout(
                barmode="stack", yaxis=dict(title="Seconds / query", range=[0, 7.8]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                height=330, margin=dict(t=30, b=30, l=40, r=20), template="plotly_white",
            )
            st.plotly_chart(fig_lat, width="stretch")

        st.dataframe(summary_df, width="stretch", hide_index=True)
        st.caption(
            "Baseline A uses Qwen2.5-1.5B-Instruct (up to 1,200 OCR chars/page); B and C use Qwen2-VL-2B-Instruct "
            "(C includes up to 400 OCR chars/page and an evidence field). Worst-case 95% CI at N=250 is +/-6.2 pts."
        )
        st.download_button(
            "Download benchmark_summary.csv",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name="benchmark_summary.csv",
            mime="text/csv",
        )


with tab_ablation:
    if ablation_df is None:
        st.warning("Missing `data/ablation_retrieval.csv`.")
    else:
        st.markdown(
            '<div class="note-box">'
            "Equal weights <code>(1, 1, 1)</code> give BM25 and FAISS two-thirds of the vote combined "
            "even though their standalone Recall@1 (0.416 and 0.340) trails ColSmol-256M (0.716). "
            "Increasing visual weight moves Recall@1 from 0.528 to 0.592 and Recall@3 from 0.652 to 0.756, "
            "but none of the rank-only RRF weights tested here beat vision-only retrieval."
            "</div>",
            unsafe_allow_html=True,
        )

        fig_ab = go.Figure()
        fig_ab.add_trace(go.Bar(
            name="Recall@1", y=ablation_df["Method"], x=ablation_df["recall_at_1"],
            orientation="h", marker_color=COLORS["A"],
            text=[f"{v:.3f}" for v in ablation_df["recall_at_1"]], textposition="outside",
        ))
        fig_ab.add_trace(go.Bar(
            name="Recall@3", y=ablation_df["Method"], x=ablation_df["recall_at_3"],
            orientation="h", marker_color=COLORS["C"],
            text=[f"{v:.3f}" for v in ablation_df["recall_at_3"]], textposition="outside",
        ))
        fig_ab.update_layout(
            barmode="group", xaxis=dict(range=[0, 0.96], title="Recall"), yaxis=dict(autorange="reversed"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            height=460, margin=dict(t=40, b=30, l=20, r=40), template="plotly_white",
        )
        st.plotly_chart(fig_ab, width="stretch")

        hyb = ablation_df[ablation_df["w_vision"] != "-"].copy()
        if not hyb.empty:
            for col in ("w_bm25", "w_dense", "w_vision"):
                hyb[col] = hyb[col].astype(float)
            hyb["Vision share (%)"] = 100.0 * hyb["w_vision"] / (hyb["w_bm25"] + hyb["w_dense"] + hyb["w_vision"])
            hyb_3 = hyb[(hyb["w_bm25"] > 0) & (hyb["w_dense"] > 0)].sort_values("Vision share (%)")
            hyb_2 = hyb[(hyb["w_bm25"] == 0) | (hyb["w_dense"] == 0)]

            vis_rows = ablation_df[ablation_df["Method"].str.contains("Vision only", case=False, na=False)]
            vis_r1 = float(vis_rows["recall_at_1"].iloc[0]) if not vis_rows.empty else 0.716

            fig_ws = go.Figure()
            fig_ws.add_trace(go.Scatter(
                x=hyb_3["Vision share (%)"], y=hyb_3["recall_at_1"],
                mode="lines+markers+text", name="Recall@1 (3-signal)",
                text=hyb_3["Method"].str.replace("Hybrid RRF ", "").str.replace("C: ", "").str.replace(" [default]", ""),
                textposition="top center", line=dict(color=COLORS["A"], width=2.2), marker=dict(size=8),
            ))
            fig_ws.add_trace(go.Scatter(
                x=hyb_3["Vision share (%)"], y=hyb_3["recall_at_3"],
                mode="lines+markers", name="Recall@3 (3-signal)",
                line=dict(color=COLORS["C"], width=2.2), marker=dict(size=8),
            ))
            if not hyb_2.empty:
                fig_ws.add_trace(go.Scatter(
                    x=hyb_2["Vision share (%)"], y=hyb_2["recall_at_1"],
                    mode="markers+text", name="Recall@1 (2-signal)",
                    text=hyb_2["Method"].str.extract(r"\[(.*?)\]")[0].fillna(""),
                    textposition="bottom center", marker=dict(size=10, symbol="diamond", color=COLORS["A"]),
                ))
                fig_ws.add_trace(go.Scatter(
                    x=hyb_2["Vision share (%)"], y=hyb_2["recall_at_3"],
                    mode="markers", name="Recall@3 (2-signal)",
                    marker=dict(size=10, symbol="diamond", color=COLORS["C"]),
                ))
            fig_ws.add_hline(y=vis_r1, line_dash="dash", line_color=COLORS["B"], annotation_text=f"Vision only R@1 ({vis_r1:.3f})")
            fig_ws.update_layout(
                title="Visual weight share vs. retrieval recall",
                xaxis=dict(title="Vision weight share (%)", range=[28, 74]),
                yaxis=dict(title="Recall", range=[0.46, 0.82]),
                height=370, template="plotly_white",
            )
            st.plotly_chart(fig_ws, width="stretch")

        st.dataframe(ablation_df, width="stretch", hide_index=True)
        st.download_button(
            "Download ablation_retrieval.csv",
            data=ablation_df.to_csv(index=False).encode("utf-8"),
            file_name="ablation_retrieval.csv",
            mime="text/csv",
        )


with tab_failures:
    if failure_df is None:
        st.warning("Missing `failure_cases_annotated.csv`.")
    else:
        st.caption(
            "15 rows sampled by citation disagreement across A, B, and C, then lowest mean F1. "
            "Because this is a purposive slice (not random), do not treat counts as corpus-wide error rates. "
            "Tags are assigned directly from the exported CSV fields; only Q#9297 was visually verified in the preview image."
        )

        ca = Counter(failure_df["tag_A"])
        cb = Counter(failure_df["tag_B"])
        cc = Counter(failure_df["tag_C"])
        fig_tax = go.Figure()
        fig_tax.add_trace(go.Bar(name="A: OCR + Text", x=TAG_ORDER, y=[ca[t] for t in TAG_ORDER], marker_color=COLORS["A"]))
        fig_tax.add_trace(go.Bar(name="B: Vision + VLM", x=TAG_ORDER, y=[cb[t] for t in TAG_ORDER], marker_color=COLORS["B"]))
        fig_tax.add_trace(go.Bar(name="C: Hybrid RRF", x=TAG_ORDER, y=[cc[t] for t in TAG_ORDER], marker_color=COLORS["C"]))
        fig_tax.update_layout(
            barmode="group", yaxis=dict(title="Cases (out of 15)", dtick=2),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            height=340, margin=dict(t=35, b=40, l=40, r=20), template="plotly_white",
        )
        st.plotly_chart(fig_tax, width="stretch")

        fc1, fc2, fc3 = st.columns([1.5, 1.5, 1.0])
        with fc1:
            selected_tags = st.multiselect("Filter by tag", TAG_ORDER, default=[])
        with fc2:
            search_q = st.text_input("Search", placeholder="e.g., 249, Journal, handwritten")
        with fc3:
            only_key = st.checkbox("Only 64549, 61776, 56305", value=False)

        filtered = failure_df.copy()
        if only_key:
            filtered = filtered[filtered["question_id"].astype(str).isin({"64549", "61776", "56305"})]
        if selected_tags:
            filtered = filtered[
                filtered["tag_A"].isin(selected_tags)
                | filtered["tag_B"].isin(selected_tags)
                | filtered["tag_C"].isin(selected_tags)
            ]
        if search_q.strip():
            s = search_q.strip().lower()
            blob = filtered.astype(str).agg(" ".join, axis=1).str.lower()
            filtered = filtered[blob.str.contains(re.escape(s), na=False)]

        st.caption(f"Showing {len(filtered)} of {len(failure_df)} cases.")
        for _, row in filtered.iterrows():
            qid = str(row["question_id"])
            gold_doc = str(row["image_id"])

            def cite_chip(cite: str) -> str:
                esc = html.escape(str(cite))
                cls = "chip-ok" if str(cite) == gold_doc else "chip-bad"
                return f'<span class="chip {cls}">{esc}</span>'

            st.markdown(
                f'<div class="card">'
                f'<strong>Q#{html.escape(qid)}</strong> | Gold: <code>{html.escape(gold_doc)}</code>'
                f'<div style="font-size:0.98rem;font-weight:600;margin:0.2rem 0;">{html.escape(str(row["question"]))}</div>'
                f'<div style="font-size:0.86rem;color:#334155;margin-bottom:0.45rem;"><strong>Ground truth:</strong> {html.escape(str(row["ground_truth"]))}</div>'
                f'<table style="width:100%;font-size:0.84rem;border-collapse:collapse;">'
                f'<tr style="border-top:1px solid #E2E8F0;"><td style="padding:0.3rem 0;width:12%;"><strong>A</strong></td>'
                f'<td style="width:36%;">{html.escape(str(row["pred_A"]))}</td><td style="width:24%;">{cite_chip(row["cite_A"])}</td>'
                f'<td><span class="chip chip-neutral">{html.escape(str(row["tag_A"]))}</span></td></tr>'
                f'<tr style="border-top:1px solid #E2E8F0;"><td style="padding:0.3rem 0;"><strong>B</strong></td>'
                f'<td>{html.escape(str(row["pred_B"]))}</td><td>{cite_chip(row["cite_B"])}</td>'
                f'<td><span class="chip chip-neutral">{html.escape(str(row["tag_B"]))}</span></td></tr>'
                f'<tr style="border-top:1px solid #E2E8F0;"><td style="padding:0.3rem 0;"><strong>C</strong></td>'
                f'<td>{html.escape(str(row["pred_C"]))}</td><td>{cite_chip(row["cite_C"])}</td>'
                f'<td><span class="chip chip-neutral">{html.escape(str(row["tag_C"]))}</span></td></tr>'
                f'</table>'
                f'<div style="font-size:0.82rem;color:#475569;margin-top:0.4rem;">{html.escape(str(row["analyst_notes"]))}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            with st.expander(f"Raw retrieval & evidence for Q#{qid}"):
                st.markdown(f"- **A top-3:** `{row['retr_A_top3']}`")
                st.markdown(f"- **B top-3:** `{row['retr_B_top3']}`")
                st.markdown(f"- **C top-3:** `{row['retr_C_top3']}`")
                st.markdown(f"- **C `evidence_C`:** {row['evidence_C']}")

        st.download_button(
            "Download failure_cases_annotated.csv",
            data=failure_df.to_csv(index=False).encode("utf-8"),
            file_name="failure_cases_annotated.csv",
            mime="text/csv",
        )
