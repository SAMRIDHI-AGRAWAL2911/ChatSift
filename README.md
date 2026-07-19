# Semantic Chat De-Clutter & Analysis Pipeline

An unsupervised Natural Language Processing (NLP) pipeline designed to parse unstructured, noisy group chat logs (such as WhatsApp exports), programmatically compress semantic redundancies (like repetitive greetings or confirmations), track contributor attribution, and automatically highlight high-priority operational milestones.

---

## Key Features

* **Multi-Platform Parsing:** Utilizes robust Regular Expressions (`re`) to dynamically auto-detect and ingest both Android and iOS-styled chat logs, filtering out system notifications cleanly.
* **Context-Aware Hybrid Chunking:** Segments linear chat streams into micro-conversations by combining a temporal gap filter (20-minute threshold) with continuous local semantic similarity tracking.
* **Semantic Contextual Vectorization:** Leverages the `all-MiniLM-L6-v2` Sentence Transformer model to encode messages into 384-dimensional dense vector spaces based on contextual meaning rather than literal keyword matches.
* **Density-Based Unsupervised Clustering:** Implements `DBSCAN` over a precomputed Cosine Distance matrix to group separate conversation blocks together without needing to pre-define the number of topics ($K$).
* **High-Precision Float Stability:** Uses `np.clip` array bounding on the computed distance matrix to prevent floating-point precision leakage and eliminate mathematical runtime errors in `scikit-learn`.
* **Contributor Attribution & Time Mapping:** Collapses duplicate message loops into a single representative entry while keeping a non-redundant historical map of all original senders and the precise time span of the chatter.
* **Upgraded Multi-Factor Priority Engine:** Employs an aggressive priority filter mapping **four distinct components** (Core Urgency Keywords, Real-Time Immediacy/Temporal Expressions, Action/Coordination Verbs, and Domain-Specific Semantic Anchors) to isolate high-stakes operational events (e.g., infrastructure outages, code freezes, and urgent meetings).

---

## Project Architecture & Workflow

1. **Ingestion & Parsing:** Reads raw `.txt` chat files using emoji-safe `utf-8` formatting and leverages optimized regex patterns to extract structured schemas: `Timestamp`, `Sender`, and `Message`.
2. **Hybrid Chunking:** Groups consecutive messages into discrete context blocks if they fall within the 20-minute window and remain semantically aligned.
3. **Embedding Generation:** Sentence Transformer converts consolidated message texts into vector coordinates.
4. **Algorithmic Grouping:** DBSCAN groups nearby coordinates together based on global semantic proximity using precomputed distance profiles.
5. **Consolidation & Metadata Extraction:** De-duplicates identical concepts, aggregates the senders list, and extracts the global time frame.
6. **Heuristic Evaluation:** Scans for operational keywords, immediacy factors, and anchor similarities to compute an empirical priority score (0–9+).
7. **Reporting:** Generates and exports a clean, highly compressed digest report to an external text file, calling out urgent events with distinct markers (`🚨 [IMPORTANT HIGHLIGHT]`).

---

## Prerequisites & Installation

Ensure you have Python 3.8+ installed. You can install the necessary machine learning, vector processing, and distance metric libraries using `pip`:

```bash
pip install sentence-transformers scikit-learn numpy
