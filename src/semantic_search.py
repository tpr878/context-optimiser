from sentence_transformers import SentenceTransformer, util
from typing import List, Tuple
import numpy as np

class SemanticSearch:
    def __init__(self):
        self.model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        self.documents = []
        self.embeddings = None
    
    def index_documents(self, documents: List[str]):
        """Index documents"""
        self.documents = documents
        self.embeddings = self.model.encode(documents)
        print(f"Indexed {len(documents)} documents")
    
    def search(self, query: str, top_k: int = 5):
        """Search for similar documents"""
        query_emb = self.model.encode(query)
        similarities = util.cos_sim(query_emb, self.embeddings)[0].cpu().numpy()
        
        # Get top results
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            results.append((
                self.documents[idx],
                float(similarities[idx])
            ))
        return results

# Test it
# if __name__ == "__main__":
#     docs = [
#         "Python is a programming language",
#         "Machine learning is AI",
#         "Cats are pets",
#         "Dogs are loyal"
#     ]
    
#     search = SemanticSearch()
#     search.index_documents(docs)
    
#     results = search.search("kutte ki ladayi", top_k=2)
#     for doc, score in results:
#         print(f"[{score:.3f}] {doc}")