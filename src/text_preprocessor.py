import re
from typing import List

class TextPreprocessor:
    def clean_text(self, text: str) -> str:
        """Remove extra whitespace"""
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def split_sentences(self, text: str) -> List[str]:
        """Split into sentences"""
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def chunk_text(self, text: str, chunk_size: int = 200, 
                   overlap: int = 50) -> List[str]:
        """Create overlapping chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            if chunk:
                chunks.append(chunk)
        
        return chunks

# Test it
# if __name__ == "__main__":
#     prep = TextPreprocessor()
    
#     text = "This is sentence one. This is sentence two! Question three?"
#     print("Sentences:", prep.split_sentences(text))
    
#     long_text = " ".join([f"word{i}" for i in range(500)])
#     chunks = prep.chunk_text(long_text, chunk_size=50, overlap=10)
#     print(chunks)
#     print(f"Created {len(chunks)} chunks")