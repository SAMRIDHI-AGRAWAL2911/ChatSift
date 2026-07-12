# Semantic Chat De-Clutter & Analysis Pipeline

An unsupervised Natural Language Processing (NLP) pipeline designed to parse unstructured, noisy group chat logs (such as WhatsApp exports), programmatically compress semantic redundancies (like repetitive greetings or confirmations), track contributor attribution, and automatically highlight high-priority operational milestones.

## Key Features
* **Multi-Platform Parsing:** Utilizes robust Regular Expressions (`re`) to dynamically auto-detect and ingest both Android and iOS-styled chat logs, filtering out system notifications cleanly.
* **Semantic Contextual Vectorization:** Leverages the `all-MiniLM-L6-v2` Sentence Transformer model to encode short text messages into 384-dimensional dense vector spaces based on contextual meaning rather than literal keyword matches.
* **Density-Based Unsupervised Clustering:** Implements `DBSCAN` with a precomputed `Cosine Distance` matrix to group similar messages together without needing to pre-define the number of topics ($K$).
* **Contributor Attribution & Time Mapping:** Collapses duplicate message loops into a single representative entry while keeping a non-redundant historical map of all original senders and the precise time span of the chatter.
* **Actionable Highlight Engine:** Applies a deterministic heuristic filter to detect and flag high-priority coordination items (e.g., meetings, syncs, deadlines, Zoom links) with clear visibility alerts (`🚨`).

## Project Architecture & Workflow
1. **Ingestion:** Reads raw `.txt` chat files using emoji-safe `utf-8` formatting.
2. **Text Parsing:** Regex breaks down strings into structured schemas: `Timestamp`, `Sender`, and `Message`.
3. **Embedding Generation:** Sentence Transformer converts sentences into vector coordinates.
4. **Algorithmic Grouping:** DBSCAN groups nearby coordinates together based on semantic proximity.
5. **Consolidation & Metadata Extraction:** De-duplicates identical concepts, aggregates the senders list, and extracts the time frame.
6. **Heuristic Evaluation:** Scans for operational keywords to assign an importance flag.
7. **Reporting:** Exports a neat, compressed digest report to an external text file.

## Prerequisites & Installation

Ensure you have Python 3.8+ installed. Install the necessary machine learning and text-processing libraries using pip:

```bash
pip install sentence-transformers scikit-learn numpy
