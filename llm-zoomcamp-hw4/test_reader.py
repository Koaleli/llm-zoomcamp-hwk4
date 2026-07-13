from gitsource import GithubRepositoryDataReader

# Step 1: Load documents
reader = GithubRepositoryDataReader(
    repo_owner="DataTalksClub",
    repo_name="llm-zoomcamp",
    commit_id="8c1834d",
    allowed_extensions={"md"},
    filename_filter=lambda path: "/lessons/" in path,
)

documents = [file.parse() for file in reader.read()]

print(f"Loaded {len(documents)} lesson files")
print("First file:", documents[0]["filename"])
print("First file text preview:", documents[0]["content"][:200], "...")

# Step 2: Define chunking function
def chunk_document(doc, chunk_size=200, overlap=50):
    text = doc["content"]
    filename = doc["filename"]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end]
        chunks.append({
            "filename": filename,
            "content": chunk_text
        })
        start += chunk_size - overlap

    return chunks

# Step 3: Apply chunking to all documents
all_chunks = []
for doc in documents:
    all_chunks.extend(chunk_document(doc))

print(f"Total chunks created: {len(all_chunks)}")
print("Preview chunk:", all_chunks[0])

