import pandas as pd
import builtins
from gitsource import GithubRepositoryDataReader
from evaluation_utils import evaluate, text_search, vector_search, hybrid_search
from transformers import GPT2TokenizerFast

# Load lesson documents
reader = GithubRepositoryDataReader(
    repo_owner="DataTalksClub",
    repo_name="llm-zoomcamp",
    commit_id="8c1834d",
    allowed_extensions={"md"},
    filename_filter=lambda path: "/lessons/" in path,
)
documents = [file.parse() for file in reader.read()]

# Chunk documents
def chunk_document(doc, chunk_size=200, overlap=50):
    text = doc["content"]
    filename = doc["filename"]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end]
        chunks.append({"filename": filename, "content": chunk_text})
        start += chunk_size - overlap
    return chunks

all_chunks = []
for doc in documents:
    all_chunks.extend(chunk_document(doc))

# Make all_chunks globally visible
builtins.all_chunks = all_chunks

print(f"Total chunks created: {len(all_chunks)}")

# Load ground truth
ground_truth = pd.read_csv("ground-truth.csv")
print(f"Loaded {len(ground_truth)} ground truth questions")

# Q1: average input tokens for first 3 lesson pages
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
first_three_docs = documents[:3]
token_counts = [len(tokenizer.encode(doc["content"])) for doc in first_three_docs]
avg_tokens = sum(token_counts) / len(token_counts)

if avg_tokens < 1000:
    q1_choice = "140"
elif avg_tokens < 10000:
    q1_choice = "1400"
elif avg_tokens < 100000:
    q1_choice = "14000"
else:
    q1_choice = "140000"

# Q2: filename from text_search for the first ground truth question
first_question = ground_truth.iloc[0]["question"]
q2_results = text_search(first_question, chunks=all_chunks, k=1)
q2_choice = q2_results[0]["filename"] if q2_results else None

# Q3: filename from vector_search for the same question
q3_results = vector_search(first_question, chunks=all_chunks, k=1)
q3_choice = q3_results[0]["filename"] if q3_results else None

# Q4: Hit Rate from text_search evaluation
metrics_text = evaluate(text_search, ground_truth)
q4_choice = min([0.55, 0.66, 0.76, 0.88], key=lambda opt: abs(metrics_text["hit_rate"] - opt))

# Q5: MRR from vector_search evaluation
metrics_vector = evaluate(vector_search, ground_truth)
q5_choice = min([0.35, 0.45, 0.55, 0.65], key=lambda opt: abs(metrics_vector["mrr"] - opt))

# Q6: Best k for hybrid_search
best_k = None
best_mrr = 0
for k in [1, 50, 100, 200]:
    metrics_hybrid = evaluate(lambda q, chunks=all_chunks, k=k: hybrid_search(q, chunks, k=k), ground_truth)
    if metrics_hybrid["mrr"] > best_mrr:
        best_mrr = metrics_hybrid["mrr"]
        best_k = k
q6_choice = str(best_k)

# Print answers
print("\nHomework 4 Answers (Multiple Choice):")
print("Q1:", q1_choice)
print("Q2:", q2_choice)
print("Q3:", q3_choice)
print("Q4:", q4_choice)
print("Q5:", q5_choice)
print("Q6:", q6_choice)

