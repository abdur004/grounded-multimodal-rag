# Grounded Multimodal RAG

Comparison of OCR text RAG, vision-only late-interaction RAG (`ColSmol-256M` + `Qwen2-VL-2B`), and hybrid Reciprocal Rank Fusion (RRF) with page-level citation output on a 250-question DocVQA subset, sized to run on a free Google Colab Tesla T4 GPU.

A ChartQA loader is included in `grounded_multimodal_rag.ipynb`, though only DocVQA has been benchmarked so far.

## Motivation

Flattening scanned PDFs through OCR drops layout, table column structure, plot axes, and handwriting before a retriever or LLM ever sees the document. Direct page-image retrieval avoids that bottleneck, but pure visual pipelines can still confuse similar pages when asked to emit page IDs without text anchors. This repo measures those tradeoffs on the same deduplicated page corpus (`N = 250` QA pairs, `166` unique pages) and logs latency, peak VRAM, retrieval recall, QA accuracy, and citation behavior.

## Pipelines

All three pipelines share `dataset_manifest.json` (`SEED = 42`, `TOP_K = 3`).

```mermaid
flowchart LR
    Q["Question"] --> TR["BM25 + FAISS (Tesseract OCR)"]
    Q --> VR["ColSmol-256M (MaxSim)"]
    TR --> A["Baseline A: Qwen2.5-1.5B (4-bit, OCR text)"]
    VR --> B["Baseline B: Qwen2-VL-2B (4-bit, images)"]
    TR --> RRF["Weighted RRF (k=60)"]
    VR --> RRF
    RRF --> C["Method C: Qwen2-VL-2B (4-bit, images + OCR + evidence)"]
```

| Pipeline | Retrieval | Generator | Generator input | Output fields |
| :--- | :--- | :--- | :--- | :--- |
| Baseline A | BM25 + `all-MiniLM-L6-v2` (FAISS `IndexFlatIP`), internal RRF | `Qwen/Qwen2.5-1.5B-Instruct` (4-bit NF4) | Top-3 OCR excerpts (up to 1,200 chars/page) | `answer`, `cited_doc_id` |
| Baseline B | `vidore/colSmol-256M` (`ColIdefics3` MaxSim, FP16) | `Qwen/Qwen2-VL-2B-Instruct` (4-bit NF4) | Top-3 page images (`max_pixels = 512 * 28 * 28`) | `answer`, `cited_doc_id` |
| Method C | Weighted RRF over BM25, FAISS, and ColSmol-256M (`k = 60`, `w = (1, 1, 1)`) | `Qwen/Qwen2-VL-2B-Instruct` (4-bit NF4) | Top-3 images + OCR excerpts (up to 400 chars/page) | `answer`, `cited_doc_id`, `evidence` |

## Setup & Precision Details

Recorded environment from the executed Colab run:

- GPU: Tesla T4 (`14.56 GB` VRAM, compute capability `7.5`), so `float16` compute is used instead of `bfloat16`.
- Software: Python `3.13.18`, PyTorch `2.13.0+cu130`, `transformers 5.24.1`, `accelerate 1.16.0`, `bitsandbytes 0.51.0`, `peft 0.20.0`, `colpali-engine 0.3.18`, `qwen-vl-utils 0.0.14`, `sentence-transformers 5.7.0`, `faiss-cpu 1.16.1`, `rank-bm25 0.2.2`, `pytesseract 0.3.13`, `datasets 5.0.1`, `Pillow 13.0.0`.
- Memory isolation: multi-vector page embeddings are trimmed of padding and moved to CPU in FP16. Models are deleted and `gc.collect()` + `torch.cuda.empty_cache()` are called between stages (`0.01 GB` residual after Baseline A's LLM, `0.17 GB` after ColSmol/Qwen2-VL).
- Dataset: `lmms-lab-encoder/DocVQA`, config `DocVQA`, `validation` split (`streaming=True`, shuffle seed `42`). Across `250` QA pairs there are `166` unique pages (`57` pages with more than one question). Mean Tesseract OCR length is `215.3` words/page (`0` empty pages).

## Results (DocVQA Validation, N = 250)

Exact numbers copied from `data/benchmark_summary.csv` and `data/ablation_retrieval.csv` (originally saved to Google Drive under `docvqa_n250_seed42/`).

### Main comparison

| Pipeline | Recall@1 | Recall@3 | MRR@3 | EM | Token F1 | ANLS | Citation Acc | In-Context Cite | JSON Valid | Retr Lat (s) | Gen Lat (s) | Total Lat (s) | Retr VRAM (GB) | Gen VRAM (GB) | Max VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline A (OCR + Text RAG) | 0.4240 | 0.5600 | 0.4867 | 0.2080 | 0.2593 | 0.2540 | 0.3920 | 0.9760 | 0.9920 | 0.0118 | 2.4905 | 2.5023 | 0.2355 | 1.6233 | 1.6233 |
| Baseline B (Vision-Only + VLM) | 0.7160 | 0.8280 | 0.7647 | 0.4200 | 0.4840 | 0.4733 | 0.5480 | 0.8440 | 0.9920 | 0.1805 | 3.6509 | 3.8315 | 1.3396 | 2.0376 | 2.0376 |
| Method C (Hybrid RRF + Grounded VLM) | 0.5280 | 0.6520 | 0.5807 | 0.3160 | 0.3712 | 0.3503 | 0.4480 | 0.9480 | 0.9360 | 0.1925 | 6.3185 | 6.5110 | 1.3396 | 2.3219 | 2.3219 |

`RRF` formulation used for Method C:

$$\text{RRF}(d) = \frac{w_{\text{bm25}}}{k + r_{\text{bm25}}(d)} + \frac{w_{\text{dense}}}{k + r_{\text{dense}}(d)} + \frac{w_{\text{vision}}}{k + r_{\text{vision}}(d)}$$

### Retrieval and RRF weight ablation

| Method | `w_bm25` | `w_dense` | `w_vision` | Recall@1 | Recall@3 | MRR@3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 only | - | - | - | 0.4160 | 0.5240 | 0.4633 |
| FAISS dense only | - | - | - | 0.3400 | 0.4880 | 0.4040 |
| A: Text RRF (BM25 + FAISS) | - | - | - | 0.4240 | 0.5600 | 0.4867 |
| B: Vision only (ColSmol-256M) | - | - | - | 0.7160 | 0.8280 | 0.7647 |
| C: Hybrid RRF (1, 1, 1) [default] | 1.0 | 1.0 | 1.0 | 0.5280 | 0.6520 | 0.5807 |
| Hybrid RRF (1, 1, 2) | 1.0 | 1.0 | 2.0 | 0.5560 | 0.7000 | 0.6200 |
| Hybrid RRF (0.5, 0.5, 2) | 0.5 | 0.5 | 2.0 | 0.5920 | 0.7560 | 0.6633 |
| Hybrid RRF (0.5, 1, 1.5) | 0.5 | 1.0 | 1.5 | 0.5560 | 0.6960 | 0.6200 |
| Hybrid RRF (1, 0, 1) [BM25 + Vis] | 1.0 | 0.0 | 1.0 | 0.5560 | 0.6680 | 0.6060 |
| Hybrid RRF (0, 1, 1) [Dense + Vis] | 0.0 | 1.0 | 1.0 | 0.5160 | 0.6600 | 0.5820 |

### What the numbers show

1. **Vision-only retrieval beats OCR retrieval by a wide margin.** Baseline B raises Recall@1 from `0.424` to `0.716` (+29.2 pts), Recall@3 from `0.560` to `0.828` (+26.8 pts), Exact Match from `0.208` to `0.420` (+21.2 pts), Token F1 from `0.259` to `0.484` (+22.5 pts), ANLS from `0.254` to `0.473` (+21.9 pts), and Citation Accuracy from `0.392` to `0.548` (+15.6 pts), at `2.04 GB` peak VRAM.
2. **Equal-weight RRF `(1, 1, 1)` hurts retrieval here.** Combining two weaker text rankers (`0.416` and `0.340` Recall@1) with one stronger visual ranker (`0.716`) gives text 2/3 of the vote. That drops Recall@1 from `0.716` to `0.528`. Shifting weight toward vision recovers part of the loss (`0.592` Recall@1 and `0.756` Recall@3 at `(0.5, 0.5, 2)`), though none of the rank-only RRF configs beat vision-only retrieval.
3. **Method C lowers out-of-context citations relative to Baseline B.** In-context citation rate increases from `0.844` to `0.948` (cutting out-of-context citations from `39/250 = 15.6%` to `13/250 = 5.2%`), at the cost of higher generation latency (`3.65s` to `6.32s`) and more JSON parse fallbacks (`0.992` to `0.936` valid JSON at `max_new_tokens=160`).
4. **Follow-up direction:** keep visual retrieval (or calibrated score-level fusion / reranking) separate from prompt grounding so `0.716 / 0.828` recall is preserved while testing the shorter OCR + evidence prompt with a larger token cap (`max_new_tokens=220`) and higher VLM pixel budget (`768 * 28 * 28` or above, since peak VRAM stays below `2.4 GB` of `14.56 GB`).

### Plots

![Metrics comparison across A, B, and C](figures/metrics_comparison.png)

![Retrieval and RRF weight ablation](figures/rrf_ablation.png)

![Query latency and isolated peak VRAM](figures/efficiency_comparison.png)

![Sample DocVQA pages](figures/sample_documents_preview.jpg)

## Error Analysis (15 Disagreement Cases)

`failure_cases_annotated.csv` keeps all raw exported columns (`retrieved_doc_ids`, `cited_doc_id`, `evidence_C`, predictions, `em`, `f1`) for 15 rows selected by sorting on citation disagreement across A, B, and C, then lowest mean F1. Because this slice is purposive rather than random, counts should not be read as population error rates (across all 250 questions, Baseline B missed the gold page in top-3 on 43 queries, `1 - 0.828`).

Tags below are assigned strictly from what can be verified in the exported CSV fields (plus `doc_3499_p7` in `sample_documents_preview.jpg`), rather than guessing font size or layout issues on uninspected page images:

| Tag | A | B | C | Rule / example |
| :--- | :---: | :---: | :---: | :--- |
| `wrong_answer_on_gold_page` | 4 | 12 | 6 | Gold page retrieved and cited, wrong answer. Example: `Q#9297` (`doc_3499_p7`, handwritten `785311`), B read `7Y5311`. |
| `wrong_retrieved_doc_cited` | 6 | 3 | 5 | Gold page was in top-3, but a different retrieved page was cited. Example: `Q#61776` (`doc_7886_p10`), C quoted `H. Wechsler and M. McFadden` in `evidence_C` yet cited `doc_13493_p13`. |
| `rrf_evicted_or_demoted` | 0 | 0 | 3 | Gold page was in B's top-3 (or rank 1) and dropped/demoted by RRF (`Q#55031`, `Q#56305`, `Q#54962`). |
| `out_of_context_cite` | 2 | 0 | 0 | Cited ID not in top-3 (`Q#46737`, `Q#46758`): A cited `doc_1` while gold `doc_13493_p13` was rank 1. |
| `retrieval_miss` | 2 | 0 | 0 | Gold page absent from top-3 (`Q#55031`, `Q#56305`). |
| `ocr_text_corruption` | 1 | 0 | 1 | Garbled OCR directly observed: `Q#9297` (A read `DY S3u` for handwritten `785311`) and `Q#64549` (C's `evidence_C` contains `(2h9=100%)` instead of `(249=100%)`, answering `257` out of `506`). |
| **Total** | **15** | **15** | **15** | Full raw rows in `failure_cases_annotated.csv`. |

Three concrete failure patterns stand out directly from the exported logs:

- **OCR noise leaks into multimodal generation (`Q#64549`):** Even with the page image in context, Tesseract corrupted `(249=100%)` to `(2h9=100%)` inside the excerpt passed to Method C, and C returned `257` (the complementary count in `506 = 249 + 257`).
- **Evidence quote and cited page ID can disagree (`Q#61776`):** Method C quoted `"H. Wechsler and M. McFadden"` from `doc_7886_p10` inside `evidence_C`, yet returned `Journal of Studies on Alcohol` and cited distractor `doc_13493_p13`.
- **RRF drops valid visual hits (`Q#55031`, `Q#56305`, `Q#54962`):** Baseline B had the gold page in top-3 for all three (rank 1 on `56305` and `54962`), while equal-weight RRF evicted `55031` and `56305` out of C's top-3 and demoted `54962` below `doc_2775_p7`.

## Limitations & Threats to Validity

1. **Generator mismatch (A vs. B):** Baseline A uses `Qwen2.5-1.5B-Instruct` while B and C use `Qwen2-VL-2B-Instruct`. Retrieval metrics (`0.424` vs. `0.716` Recall@1) are independent of the generator, but EM/F1 differences mix retrieval, modality, and parameter count. A cleaner control would run `Qwen2-VL-2B` on OCR text only vs. images only, plus a gold-page upper bound.
2. **Confounded changes (B vs. C) and OCR budget asymmetry:** From B to C both retrieval (Vision vs. RRF) and prompting (simple JSON vs. OCR excerpt + `evidence`) change, and Method C receives only 400 OCR chars/page vs. 1,200 chars/page in Baseline A (mean OCR length is 215.3 words/page). A `2 x 2` ablation (`{Vision, RRF} x {Simple, Grounded OCR+Evidence}`) with matched token caps is needed to isolate each factor.
3. **Citation metric scope:** In the benchmark, `Citation Acc` checks exact `doc_id` string equality and `In-Context Cite` checks membership in top-3. Neither checks entailment between the quoted evidence and the cited page (as `Q#61776` demonstrates). The interactive demos add token-overlap checking; stronger verification would require an NLI model or VLM judge.
4. **Text normalization quirk:** `normalize_text` strips `string.punctuation`, matching standard SQuAD conventions but collapsing decimals and colons (e.g., `12.5` becomes `125`). The official DocVQA metric (`ANLS`, which keeps punctuation) is reported alongside EM and F1. The notebook logic is left matching the logged `N=250` run; `parse_structured_response` received a minor word-boundary fix afterward so short IDs like `doc_1` cannot match inside `doc_13493_p13`.
5. **Sample size and scaling:** Results come from one seed (`42`), `N = 250` queries (worst-case 95% CI around `+/-6.2 pts` for `p = 0.5`), and `166` pages. Small differences such as BM25 (`0.416`) vs. Text RRF (`0.424`) sit within sampling noise and need paired tests (e.g., McNemar's test or bootstrap CIs). Brute-force `MaxSim` scales linearly with corpus size without quantized late-interaction indexing (e.g., PLAID or Qdrant).
6. **Raw artifacts kept on Google Drive:** Only summary CSVs, plots, and the 15 annotated failure cases are committed here; full `predictions_{a,b,c}.json`, `predictions_all.csv`, `dataset_manifest.json`, and `cache/ocr_docvqa.json` live in Drive under `docvqa_n250_seed42/`.

## Repository Structure

```text
grounded-multimodal-rag/
├── LICENSE                         # MIT license
├── .gitattributes                  # Line-ending and binary file attributes
├── app.py                          # Streamlit explorer + PDF upload (CPU retrieval / optional VLM API)
├── demo_gradio_colab.ipynb         # Colab T4 Gradio app (ColSmol-256M + 4-bit Qwen2-VL-2B)
├── grounded_multimodal_rag.ipynb   # Reproducible benchmark notebook (NUM_SAMPLES=10 dry-run default)
├── requirements.txt                # CPU dependencies for app.py / Streamlit Community Cloud
├── requirements_colab.txt          # Pinned Colab T4 benchmark dependencies
├── data/
│   ├── benchmark_summary.csv       # N=250 DocVQA metrics
│   └── ablation_retrieval.csv      # 10-config retrieval and RRF sweep
├── failure_cases_annotated.csv     # 15 disagreement rows with full raw columns and CSV-verifiable tags
└── figures/
    ├── metrics_comparison.png
    ├── rrf_ablation.png
    ├── efficiency_comparison.png
    └── sample_documents_preview.jpg
```

## Running Locally & On Colab

**Streamlit explorer (`app.py`):**

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

On CPU, the PDF QA tab performs PyMuPDF rendering and weighted BM25 + TF-IDF ranking (and warns if pages contain fewer than 20 embedded words or are pure images). Entering an OpenAI-compatible vision endpoint and key in the sidebar sends rendered page images for grounded QA and citation checks.

**Live GPU PDF demo (`demo_gradio_colab.ipynb`):**

Upload `demo_gradio_colab.ipynb` to Google Colab with a **T4 GPU**, run Cells 1-4, and open the printed `gradio.live` link. In this interactive app, Baseline A reuses the already-loaded 4-bit `Qwen2-VL-2B` on OCR text only (no images) to avoid reloading a separate `Qwen2.5-1.5B`.

**Reproducing the benchmark (`grounded_multimodal_rag.ipynb`):**

1. Upload `grounded_multimodal_rag.ipynb` to Google Colab and select **T4 GPU**.
2. Run Sections 1-10 once with the default `NUM_SAMPLES = 10` to verify memory and dependencies (restart the session after Cell 3 if `peft`/`transformers` changes).
3. In Section 2, set `NUM_SAMPLES = 250` and `USE_GOOGLE_DRIVE = True`, then run all cells. Outputs are written to `MyDrive/grounded_multimodal_rag/docvqa_n250_seed42/`.

## References

- Mathew, M., Karatzas, D., & Jawahar, C. V. (2021). *DocVQA: A Dataset for VQA on Document Images.* WACV 2021.
- Biten, A. F., Tito, R., Mafla, A., Gómez, L., Rusiñol, M., Valveny, E., Jawahar, C. V., & Karatzas, D. (2019). *Scene Text Visual Question Answering.* ICCV 2019 (introduces ANLS).
- Masry, A., Long, D. X., Tan, J. Q., Joty, S., & Hoque, E. (2022). *ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning.* Findings of ACL 2022.
- Faysse, M., Sibille, H., Wu, T., Omrani, B., Viaud, G., Hudelot, C., & Colombo, P. (2024). *ColPali: Efficient Document Retrieval with Vision Language Models.* arXiv:2407.01449.
- Wang, P., Bai, S., Tan, S., Wang, S., et al. (2024). *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution.* arXiv:2409.12191.
- Qwen Team (2024). *Qwen2.5 Technical Report.* arXiv:2412.15115.
- Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR 2009.
- Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval.

## License

Released under the [MIT License](LICENSE).
