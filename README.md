# Two-Layer Cascade Email Security & Routing DSS

A hybrid classical-ML + deep-learning email security and inbox routing system designed to catch modern AI-generated phishing while keeping false positives on legitimate work emails minimal.

## Architecture (Cascade V6)

1. **Layer 1 — Fast Gate (`Linear SVM + TF-IDF`):**
   - Trained on **37,374 emails** combining classic Enron/SpamAssassin corpora with modern ham/graymail (`promotions`, `updates`, `social_media`).
   - Tuned linear SVM (`C=0.5`, `ngram_range=(1, 2)`, `max_features=15,000`, `class_weight="balanced"`) with calibrated probability routing:
     - `p < 0.05`: Fast-path **Ham** -> sent to Branch 2 Inbox Sorter.
     - `p >= 0.85`: High-confidence **Spam**.
     - `0.05 <= p < 0.85`: Ambiguous **Gray Zone** -> escalated to Layer 2 Deep Learning.
2. **Layer 2 — Semantic Deep Learning & Hard-Negative Mining:**
   - Constructed a deduplicated **72,864-sample balanced training corpus** (`65,557` train / `5,570` unique validation split to eliminate leakage) with **3x gray-zone hard-negative oversampling**.
   - Fine-tuned **DistilBERT** (`99.47%` unique validation F1) and benchmarked against **DeBERTa-v3-Large** and **4-bit QLoRA LLaMA-3-8B** (`unsloth/llama-3-8b-Instruct-bnb-4bit` on RTX 4070 12GB).
3. **Branch 2 & Runtime Operations:**
   - **Inbox Sorter:** `TF-IDF + Logistic Regression` routes clean emails into `promotions`, `updates`, and `social_media`.
   - **Decoupled Worker + UI:** `12_Worker.py` polls IMAP inboxes and runs inference asynchronously, communicating with `11_App_Streamlit.py` via SQLite (`email_database_v6_pure.db`), supporting **Human-in-the-Loop Force-L2 escalation**, label feedback logging, and optional Telegram alerts.

## Evaluation Highlights

### Independent Holdout Benchmark (`showdown_report_200.md`)
Evaluated across two 200-email holdout suites: **Modern AI-Generated Phishing** (120 Ham / 80 Spam) and **Real Human Enron Spam** (100 Ham / 100 Spam):

| Model (Layer 2) | AI Phishing Acc / F1 | AI Phishing FP | Human Enron Acc / F1 | Enron FP | Inference Time (200 emails) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DistilBERT (V6)** | **98.50% / 98.09%** | **0 / 120** | 97.50% / 97.46% | 1 / 100 | **0.27s – 0.77s** |
| **LLaMA-3-8B (4-bit QLoRA)** | 97.50% / 96.77% | **0 / 120** | **100.00% / 100.00%** | **0 / 100** | 6.91s – 15.83s |
| **DeBERTa-v3-Large** | 71.00% / 43.14% | 0 / 120 | 83.50% / 80.24% | 0 / 100 | 1.79s – 5.03s |

### Out-of-Distribution (OOD) Diagnosis (`analysis_results.md`, `walkthrough.md`)
- Audited vocabulary shift between historical spam (Enron/SA) and modern wild phishing (**51.4% vocabulary overlap**, **17.5% TF-IDF feature coverage**, `0.04%` text overlap leakage check).
- Tested a behavioral **Numerical Feature Extractor** for Layer 1 on wild office ham (`wild_test`), cutting false positives from **30.21%** (TF-IDF Random Forest) down to **3.37%**.

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the training & evaluation notebooks (`00_Data_Prep_Enron.ipynb` through `10_Full_System_Evaluation.ipynb` or `run_pipeline.py`) to populate local `models/` and `saved_model_layer2_distilbert_v6/` artifacts (excluded from Git due to size).
3. Configure environment variables (optional Telegram alerts):
   ```bash
   cp .env.example .env
   # Set TELEGRAM_BOT_TOKEN in your environment
   ```
4. Launch the UI & background worker:
   ```bash
   run_all.bat
   ```
   *(Or run `python 12_Worker.py` and `streamlit run 11_App_Streamlit.py` in separate terminals.)*
