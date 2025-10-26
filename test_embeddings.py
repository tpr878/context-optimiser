from sentence_transformers import SentenceTransformer, util

# Load model (downloads ~80MB first time)
print("Loading model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

texts = [
    "The cat sits on the mat",
    "Cat is slow",
    "Dogs are great pets",
    "Python is a programming language"
]

# Generate embeddings
embeddings = model.encode(texts)
print(f"Shape: {embeddings.shape}")

# Calculate similarities
similarities = util.cos_sim(embeddings, embeddings)

print("\nSimilarities:")
print(f"Cat vs cat: {similarities[0][1]:.3f}")
print(f"Cat vs Dog: {similarities[0][2]:.3f}")
print(f"Cat vs Python: {similarities[0][3]:.3f}")