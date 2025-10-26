import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class LLMCompressor:
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    def compress(self, text: str, max_tokens: int) -> str:
        """Use GPT to compress"""
        prompt = f"""Compress this text to under {max_tokens} tokens.
Keep all key facts. Remove redundancy.

Text: {text}

Compressed:"""
        
        response = self.client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0
        )
        
        return response.choices[0].message.content

# # Test
# if __name__ == "__main__":
#     compressor = LLMCompressor()
    
#     text = """AI n healthcare, AI systems assist doctors in diagnosing diseases, predicting patient outcomes, and personalizing treatments. In finance, AI algorithms analyze vast amounts of market data to detect fraud, automate trading, and manage risk. The education sector uses AI to create adaptive learning platforms that adjust to students’ needs, while the transportation industry explores AI-driven systems for self-driving cars and smart traffic management. Businesses leverage AI for customer service chatbots, supply chain optimization, and predictive analytics, improving efficiency and customer satisfaction.

# However, as AI becomes more integrated into daily life, it raises important ethical and social questions. Issues such as data privacy, algorithmic bias, job displacement, and accountability have sparked global debates. For instance, if an autonomous vehicle causes an accident, who is responsible—the manufacturer, the programmer, or the AI itself? Moreover, AI systems trained on biased data can inadvertently reinforce social inequalities. Ensuring fairness, transparency, and accountability in AI development is therefore crucial.

# Looking ahead, the future of AI holds tremendous potential. Advances in **general AI**—systems capable of human-like reasoning across multiple domains—could revolutionize creativity, science, and problem-solving. Yet, many experts emphasize that AI should be developed responsibly, with careful consideration of its societal impact. Collaboration between governments, researchers, and industries will be essential to ensure that AI benefits humanity as a whole.
# """
#     compressed = compressor.compress(text, max_tokens=100)
#     print(compressed)