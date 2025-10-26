import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from sentence_transformers import SentenceTransformer, util

class SemanticCompressor:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def compress(self, text: str, query: str, max_tokens: int) -> str:
        """Keep most relevant chunks to query"""
        from src.token_counter import TokenCounter
        counter = TokenCounter()
        
        # Split into chunks
        sentences = text.split('. ')
        
        # Encode
        query_emb = self.model.encode(query)
        sent_embs = self.model.encode(sentences)
        
        # Calculate relevance
        scores = util.cos_sim(query_emb, sent_embs)[0]

        print(scores)
        # Select top sentences until token limit
        selected = []
        total_tokens = 0
        
        for idx in scores.argsort(descending=True):
            sent = sentences[idx]
            sent_tokens = counter.count_text(sent)
            
            if total_tokens + sent_tokens <= max_tokens:
                selected.append((idx, sent))
                total_tokens += sent_tokens
        # Reorder by position
        selected.sort(key=lambda x: x[0])
        return '. '.join([s[1] for s in selected])

# # Test
# if __name__ == "__main__":
#     compressor = SemanticCompressor()
    
    text = """AI n healthcare, AI systems assist doctors in diagnosing diseases, predicting patient outcomes, and personalizing treatments. In finance, AI algorithms analyze vast amounts of market data to detect fraud, automate trading, and manage risk. The education sector uses AI to create adaptive learning platforms that adjust to students’ needs, while the transportation industry explores AI-driven systems for self-driving cars and smart traffic management. Businesses leverage AI for customer service chatbots, supply chain optimization, and predictive analytics, improving efficiency and customer satisfaction.

However, as AI becomes more integrated into daily life, it raises important ethical and social questions. Issues such as data privacy, algorithmic bias, job displacement, and accountability have sparked global debates. For instance, if an autonomous vehicle causes an accident, who is responsible—the manufacturer, the programmer, or the AI itself? Moreover, AI systems trained on biased data can inadvertently reinforce social inequalities. Ensuring fairness, transparency, and accountability in AI development is therefore crucial.

Looking ahead, the future of AI holds tremendous potential. Advances in **general AI**—systems capable of human-like reasoning across multiple domains—could revolutionize creativity, science, and problem-solving. Yet, many experts emphasize that AI should be developed responsibly, with careful consideration of its societal impact. Collaboration between governments, researchers, and industries will be essential to ensure that AI benefits humanity as a whole.

In conclusion, artificial intelligence represents both a remarkable technological achievement and a profound challenge. It is redefining how we work, learn, and live, offering immense opportunities alongside significant risks. The way society chooses to shape and govern AI will determine whether it becomes a force for progress, equality, and human flourishing—or a source of new divides and ethical dilemmas.
"""
    
#     compressed = compressor.compress(text, "What is AI?", max_tokens=200)
#     print(compressed)