from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

class ExtractiveSummarizer:
    def compress(self, text: str, target_ratio: float = 0.5) -> str:
        """Keep most important sentences"""
        sentences = text.split('. ')
        
        if len(sentences) <= 2:
            return text
        
        # Calculate TF-IDF
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(sentences)
        
        # Score sentences
        scores = np.array(tfidf_matrix.sum(axis=1)).flatten()
        
        # Keep top sentences
        n_keep = max(1, int(len(sentences) * target_ratio))
        top_indices = scores.argsort()[-n_keep:][::-1]
        top_indices = sorted(top_indices)
        
        return '. '.join([sentences[i] for i in top_indices])

# # Test
# if __name__ == "__main__":
#     compressor = ExtractiveSummarizer()
    
#     text = """This is sentence one with important information. 
#     This is sentence two with more details. 
#     This is sentence three with even more context. 
#     This is sentence four with final thoughts."""
    
#     compressed = compressor.compress(text, target_ratio=0.5)
#     print(f"Original: {len(text)} chars")
#     print(f"Compressed: {len(compressed)} chars")
#     print(f"\n{compressed}")