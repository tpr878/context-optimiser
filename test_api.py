import os
from openai import OpenAI
from dotenv import load_dotenv
from src.token_counter import TokenCounter

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
counter = TokenCounter("gpt-3.5-turbo")

messages = [
    {"role": "user", "content": "Say hello in 5 words"}
]

# Count tokens
input_tokens = counter.count_messages(messages)
print(f"Input tokens: {input_tokens}")

# Call API
response = client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=messages
)

answer = response.choices[0].message.content
output_tokens = counter.count_text(answer)

print(f"Response: {answer}")
print(f"Output tokens: {output_tokens}")

cost = counter.estimate_cost(input_tokens, output_tokens)
print(f"Cost: ${cost['total_cost']}")