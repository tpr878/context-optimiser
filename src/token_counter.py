import tiktoken
from typing import List, Dict

class TokenCounter:
    def __init__(self, model: str = "gpt-4"):
        self.model = model
        self.encoding = tiktoken.encoding_for_model(model)
    
    def count_text(self, text: str) -> int:
        """Count tokens in text"""
        return len(self.encoding.encode(text))
    
    def count_messages(self, messages: List[Dict]) -> int:
        """Count tokens in messages with overhead"""
        num_tokens = 0
        for message in messages:
            num_tokens += 3  # Message overhead
            for key, value in message.items():
                num_tokens += len(self.encoding.encode(value))
        num_tokens += 3  # Reply priming
        return num_tokens
    
    def estimate_cost(self, input_tokens: int, output_tokens: int):
        """Calculate cost"""
        pricing = {
            "gpt-4": {"input": 0.03, "output": 0.06},
            "gpt-3.5-turbo": {"input": 0.0015, "output": 0.002}
        }
        
        price = pricing.get(self.model, pricing["gpt-4"])
        input_cost = (input_tokens / 1000) * price["input"]
        output_cost = (output_tokens / 1000) * price["output"]
        
        return {
            "input_cost": round(input_cost, 4),
            "output_cost": round(output_cost, 4),
            "total_cost": round(input_cost + output_cost, 4)
        }

# Test it
# if __name__ == "__main__":
#     counter = TokenCounter("gpt-4")
#     print(counter.count_text("Hello world"))
#     print(counter.estimate_cost(1000, 500))