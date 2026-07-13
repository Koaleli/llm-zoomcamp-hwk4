from typing import List
from transformers import GPT2TokenizerFast
import numpy as np

#import numpy as np

def text_search(query, chunks, k=5):
    results = []
    for chunk in chunks:
        if query.lower() in chunk["content"].lower():
            results.append((1, chunk))
    # fallback: if no matches, return first k chunks
    if not results:
        results = [(0, chunk) for chunk in chunks[:k]]
    results.sort(key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in results[:k]]


tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

def embed_text(text, dim=256):
    tokens = tokenizer.encode(text)
    vec = tokens[:dim] if len(tokens) >= dim else tokens + [0] * (dim - len(tokens))
    return np.array(vec, dtype=float)

def vector_search(query, chunks, k=5):
    query_vec = embed_text(query)
    scores = []
    for chunk in chunks:
        chunk_vec = embed_text(chunk["content"])
        denom = np.linalg.norm(query_vec) * np.linalg.norm(chunk_vec)
        score = np.dot(query_vec, chunk_vec) / denom if denom != 0 else 0
        scores.append((score, chunk))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in scores[:k]]

def hybrid_search(query, chunks, k=5):
    text_results = text_search(query, chunks, k)
    vector_results = vector_search(query, chunks, k)

    combined_scores = {}
    for i, chunk in enumerate(text_results):
        combined_scores[chunk["filename"]] = combined_scores.get(chunk["filename"], 0) + (k - i)
    for i, chunk in enumerate(vector_results):
        combined_scores[chunk["filename"]] = combined_scores.get(chunk["filename"], 0) + (k - i)

    sorted_files = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
    return [{"filename": f} for f, _ in sorted_files[:k]]


def evaluate(search_fn, ground_truth):
    hits = 0
    ranks = []
    for _, row in ground_truth.iterrows():
        results = search_fn(row["question"], chunks=all_chunks, k=5)
        filenames = [r["filename"] for r in results]
        if row["filename"] in filenames:
            hits += 1
            ranks.append(filenames.index(row["filename"]) + 1)
    hit_rate = hits / len(ground_truth)
    mrr = sum(1.0 / r for r in ranks) / len(ranks) if ranks else 0
    return {"hit_rate": hit_rate, "mrr": mrr, "num_queries": len(ground_truth)}

