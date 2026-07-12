import re
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

class ChatDeClutterPipeline:
    def __init__(self, similarity_threshold=0.75):
        """Initializes the NLP models, regular expressions, and configurations."""
        self.similarity_threshold = similarity_threshold
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Regex for WhatsApp logs
        self.android_regex = re.compile(r'^([\d/:,\s\u202f\u00a0]+(?:AM|PM|am|pm)?)\s-\s([^:]+):\s(.*)$')
        self.ios_regex = re.compile(r'^\[([\d/:,\s\u202f\u00a0]+(?:AM|PM|am|pm)?)\]\s([^:]+):\s(.*)$')
        
        # New Regex to identify actionable/important event keywords (case-insensitive)
        # Matches words like meeting, sync, call, deadline, schedule, or time formats like "4 PM" / "16:00"
        self.importance_regex = re.compile(
            r'\b(meeting|sync|call|zoom|teams|deadline|schedule|discuss|join)\b|\b\d{1,2}\s*(?:AM|PM|am|pm)\b', 
            re.IGNORECASE
        )

    def parse_logs(self, raw_lines):
        """Step 1: Parse raw chat logs into structured dictionaries."""
        structured_data = []
        for line in raw_lines:
            line_str = line.strip()
            
            android_match = self.android_regex.match(line_str)
            if android_match:
                timestamp, sender, message = android_match.groups()
                structured_data.append({"timestamp": timestamp.strip(), "sender": sender.strip(), "message": message.strip()})
                continue
                
            ios_match = self.ios_regex.match(line_str)
            if ios_match:
                timestamp, sender, message = ios_match.groups()
                structured_data.append({"timestamp": timestamp.strip(), "sender": sender.strip(), "message": message.strip()})
                continue
                
        return structured_data

    def is_important(self, text):
        """Helper method: Checks if a message contains high-priority coordination context."""
        return bool(self.importance_regex.search(text))

    def process(self, raw_lines):
        """Step 2 & 3: Vectorize text, cluster by meaning, and flag high-priority messages."""
        data = self.parse_logs(raw_lines)
        if not data:
            return []

        messages = [item['message'] for item in data]
        embeddings = self.model.encode(messages, convert_to_numpy=True)
        
        similarity_matrix = cosine_similarity(embeddings)
        distance_matrix = np.clip(1 - similarity_matrix, 0, 1)
        eps_distance = 1 - self.similarity_threshold
        
        dbscan = DBSCAN(eps=eps_distance, min_samples=1, metric='precomputed')
        labels = dbscan.fit_predict(distance_matrix)
        
        unique_chat = {}
        for idx, cluster_id in enumerate(labels):
            item = data[idx]
            if cluster_id not in unique_chat:
                unique_chat[cluster_id] = {
                    "message": item["message"],
                    "senders": {item["sender"]},
                    "timestamps": [item["timestamp"]]
                }
            else:
                unique_chat[cluster_id]["senders"].add(item["sender"])
                unique_chat[cluster_id]["timestamps"].append(item["timestamp"])
        
        formatted_output = []
        for val in unique_chat.values():
            ts_list = val["timestamps"]
            time_window = ts_list[0] if len(ts_list) == 1 else f"{ts_list[0]} to {ts_list[-1]}"
            
            # Run the importance check on the representative message
            important_flag = self.is_important(val["message"])
            
            formatted_output.append({
                "message": val["message"],
                "contributors": sorted(list(val["senders"])),
                "time_window": time_window,
                "is_important": important_flag
            })
            
        return formatted_output

# ==========================================
# Execution Block: Exporting Reports with Highlights
# ==========================================
if __name__ == "__main__":
    file_path = "whatsapp_chat.txt" 
    output_file_path = "cleaned_chat_output.txt"
    
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            raw_chat_log = file.readlines()
            
        print(f"Successfully loaded {len(raw_chat_log)} raw lines from '{file_path}'.")
        
        pipeline = ChatDeClutterPipeline(similarity_threshold=0.70)
        cleaned_results = pipeline.process(raw_chat_log)

        with open(output_file_path, "w", encoding="utf-8") as out_file:
            out_file.write(f"=== DE-CLUTTERED CHAT HISTORY REPORT ===\n")
            out_file.write(f"Original Total Lines: {len(raw_chat_log)}\n")
            out_file.write(f"Cleaned Total Messages: {len(cleaned_results)}\n")
            out_file.write("=" * 60 + "\n\n")
            
            for idx, record in enumerate(cleaned_results, 1):
                senders_list = ", ".join(record['contributors'])
                
                # If marked as important, wrap it visually to pop out in the text file
                if record["is_important"]:
                    out_file.write(f"🚨 [IMPORTANT HIGHLIGHT]\n")
                    
                out_file.write(f"[{idx}] [Time: {record['time_window']}]\n")
                out_file.write(f"    Senders: {senders_list}\n")
                out_file.write(f"    Message: {record['message']}\n")
                out_file.write("-" * 60 + "\n")
                
        print(f"\n🎉 Success! Cleaned chat with highlighted alerts exported to: '{output_file_path}'")

    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")