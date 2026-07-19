import os
import re
from datetime import datetime
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. INITIALIZATION & CONFIGURATION
# ==========================================
MODEL_NAME = "all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)

# Expanded heuristic lists to capture infrastructure failures and escalation phrases
URGENCY_KEYWORDS = {
    "urgent", "important", "asap", "immediately", "deadline", "mandatory", 
    "reminder", "emergency", "down", "critical", "freeze"
}

ACTION_VERBS = {
    "submit", "register", "complete", "fill", "attend", "report", "apply", "upload",
    "meeting", "sync", "call", "zoom", "join", "link", "teams", "review", "deploy"
}

# Broader reference anchors to capture critical technical disruptions and sudden requests
IMPORTANCE_ANCHORS = [
    "The deadline is tomorrow.",
    "Attendance is mandatory.",
    "Please submit the form immediately.",
    "Applications close tonight.",
    "The server or production environment is down, emergency response needed.",
    "Can everyone join the urgent call right now?",
    "Critical production code freeze updates."
]
ANCHOR_EMBEDDINGS = model.encode(IMPORTANCE_ANCHORS)

# ==========================================
# 2. CONTEXT-AWARE CONVERSATION GROUPING
# ==========================================
def parse_chat_to_messages(raw_lines):
    """
    Parses Android/iOS lines into structured dictionaries with datetime objects.
    """
    parsed_messages = []
    # Android pattern: "12/07/2026, 09:01 - Sender: Message"
    android_pattern = re.compile(r"^(\d{2}/\d{2}/\d{4}),\s(\d{2}:\d{2})\s-\s([^:]+):\s(.*)$")
    # iOS pattern: "[12/07/2026, 09:01:23] Sender: Message"
    ios_pattern = re.compile(r"^\[(\d{2}/\d{2}/\d{4}),\s(\d{2}:\d{2})(?::\d{2})?\]\s([^:]+):\s(.*)$")

    for line in raw_lines:
        line = line.strip()
        match = android_pattern.match(line) or ios_pattern.match(line)
        if not match:
            continue
        
        date_str, time_str, sender, text = match.groups()
        try:
            timestamp = datetime.strptime(f"{date_str} {time_str}", "%d/%m/%Y %H:%M")
            parsed_messages.append({
                "timestamp": timestamp,
                "sender": sender.strip(),
                "text": text.strip()
            })
        except ValueError:
            continue
            
    return parsed_messages

def build_conversation_blocks(messages, time_threshold_mins=20, similarity_threshold=0.40):
    """
    Segments single linear messages into semantic context blocks using 
    hybrid temporal gaps and continuous vector similarity tracking.
    """
    if not messages:
        return []

    blocks = []
    current_block_messages = [messages[0]]
    current_block_text = messages[0]["text"]
    current_block_embedding = model.encode([current_block_text])[0]

    for i in range(1, len(messages)):
        msg = messages[i]
        prev_msg = messages[i-1]
        
        # Condition A: Check Time Gap
        time_gap = (msg["timestamp"] - prev_msg["timestamp"]).total_seconds() / 60.0
        
        if time_gap > time_threshold_mins:
            blocks.append(current_block_messages)
            current_block_messages = [msg]
            current_block_text = msg["text"]
            current_block_embedding = model.encode([current_block_text])[0]
            continue

        # Condition B: Compute Semantic Proximity check
        msg_embedding = model.encode([msg["text"]])[0]
        similarity = cosine_similarity(
            current_block_embedding.reshape(1, -1), 
            msg_embedding.reshape(1, -1)
        )[0][0]

        if similarity < similarity_threshold:
            blocks.append(current_block_messages)
            current_block_messages = [msg]
            current_block_text = msg["text"]
            current_block_embedding = msg_embedding
        else:
            current_block_messages.append(msg)
            current_block_text += " " + msg["text"]
            current_block_embedding = model.encode([current_block_text])[0]

    if current_block_messages:
        blocks.append(current_block_messages)
        
    return blocks

# ==========================================
# 3. UPGRADED MULTI-FACTOR PRIORITY ENGINE
# ==========================================
def calculate_priority_score(block_text):
    """
    Computes an optimized priority metric with broader regex hooks and tuned thresholds.
    """
    score = 0
    text_lower = block_text.lower()
    
    # Factor 1: Urgency Core Keywords (+2)
    if any(kw in text_lower for kw in URGENCY_KEYWORDS):
        score += 2
        
    # Factor 2: Expanded Temporal & Immediacy Expressions (+3)
    temporal_regex = r"\b(today|tonight|tomorrow|now|right now|asap|midnight|morning|by \d{1,2}\s?(am|pm)|before \b(monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b"
    if re.search(temporal_regex, text_lower):
        score += 3
        
    # Factor 3: Action & Coordination Language (+2)
    if any(verb in text_lower for verb in ACTION_VERBS):
        score += 2
        
    # Factor 4: Vector Semantic Anchor Similarity Mapping (+2)
    block_embedding = model.encode([block_text])[0]
    similarities = cosine_similarity(block_embedding.reshape(1, -1), ANCHOR_EMBEDDINGS)[0]
    max_sim = np.max(similarities)
    
    if max_sim > 0.60: # Threshold adjusted for semantic mapping alignment
        score += 2
        
    # Optimized Threshold Boundaries: 0-1 Normal, 2-4 Medium, 5+ High
    if score >= 5:
        return score, "🔴 HIGH"
    elif 2 <= score <= 4:
        return score, "🟡 MEDIUM"
    else:
        return score, "🟢 NORMAL"

# ==========================================
# 4. TUNING, CLUSTERING & PIPELINE RUNNER
# ==========================================
def run_pipeline(input_file, output_file, eps=0.4, min_samples=2):
    print(f"--- Running Pipeline Optimization Setup [Model: {MODEL_NAME} | eps: {eps} | min_samples: {min_samples}] ---")
    
    if not os.path.exists(input_file):
        print(f"Error: Target text input file '{input_file}' not found.")
        return

    with open(input_file, "r", encoding="utf-8") as f:
        raw_lines = f.readlines()
    
    original_total_lines = len(raw_lines)
    
    # Step A: Parse Raw Text
    messages = parse_chat_to_messages(raw_lines)
    if not messages:
        print("No valid message footprints extracted.")
        return
        
    # Step B: Semantic Chronological Chunking
    blocks = build_conversation_blocks(messages)
    print(f"Consolidated raw rows into {len(blocks)} Context-Aware Conversation Blocks.")
    
    # Step C: Aggregate Block Strings for Vector Clustering Matrix
    block_strings = []
    block_metadata = []
    
    for idx, blk in enumerate(blocks):
        full_text = " ".join([m["text"] for m in blk])
        senders = list(set([m["sender"] for m in blk]))
        start_time = blk[0]["timestamp"].strftime("%d/%m/%Y, %H:%M")
        end_time = blk[-1]["timestamp"].strftime("%d/%m/%Y, %H:%M")
        
        score, label = calculate_priority_score(full_text)
        
        block_strings.append(full_text)
        block_metadata.append({
            "index": idx,
            "senders": senders,
            "time_window": f"{start_time} to {end_time}" if start_time != end_time else start_time,
            "priority_score": score,
            "priority_label": label
        })

    # Step D: Vectorize Blocks & Execute Target Clustering Grid
    embeddings = model.encode(block_strings)
    
    # Fixed precision clipping to ensure compliance with sklearn metrics rules
    cosine_dist_matrix = np.clip(1 - cosine_similarity(embeddings), 0, None)
    
    dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed")
    labels = dbscan.fit_predict(cosine_dist_matrix)
    
    # Step E: Consolidated Digest Output Generation
    processed_clusters = {}
    for i, label_id in enumerate(labels):
        if label_id == -1:
            key = f"Noise_Point_Block_{i}"
        else:
            key = f"Cluster_{label_id}"
            
        if key not in processed_clusters:
            processed_clusters[key] = {
                "text": block_strings[i],
                "senders": set(block_metadata[i]["senders"]),
                "time_windows": [block_metadata[i]["time_window"]],
                "max_score": block_metadata[i]["priority_score"],
                "priority_label": block_metadata[i]["priority_label"]
            }
        else:
            processed_clusters[key]["senders"].update(block_metadata[i]["senders"])
            processed_clusters[key]["time_windows"].append(block_metadata[i]["time_window"])
            if block_metadata[i]["priority_score"] > processed_clusters[key]["max_score"]:
                processed_clusters[key]["max_score"] = block_metadata[i]["priority_score"]
                processed_clusters[key]["priority_label"] = block_metadata[i]["priority_label"]

    # Step F: Write Structured Analytics Report to File
    with open(output_file, "w", encoding="utf-8") as out:
        out.write("=== DE-CLUTTERED CHAT HISTORY REPORT ===\n")
        out.write(f"Original Total Lines: {original_total_lines}\n")
        out.write(f"Cleaned Total Core Conversations: {len(processed_clusters)}\n")
        out.write("=" * 60 + "\n\n")
        
        counter = 1
        for cluster_key, data in processed_clusters.items():
            priority_flag = "🚨 [IMPORTANT HIGHLIGHT]" if data["max_score"] >= 5 else "[ROUTINE]"
            
            if priority_flag == "🚨 [IMPORTANT HIGHLIGHT]":
                out.write(f"{priority_flag}\n")
            
            out.write(f"[{counter}] [Time: {data['time_windows'][0]}]\n")
            out.write(f"    Senders: {', '.join(data['senders'])}\n")
            out.write(f"    Priority status: {data['priority_label']} (Score: {data['max_score']})\n")
            out.write(f"    Message: {data['text']}\n")
            out.write("-" * 60 + "\n")
            counter += 1

    print(f"🎉 Pipeline process completed successfully. Output saved to '{output_file}'.")

# ==========================================
# 5. PIPELINE EXECUTION HARNESS
# ==========================================
if __name__ == "__main__":
    input_filename = "whatsapp_chat.txt"
    output_filename = "cleaned_chat_output.txt"
    
    run_pipeline(input_filename, output_filename, eps=0.4, min_samples=2)