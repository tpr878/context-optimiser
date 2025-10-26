import tiktoken

# # Load tokenizer
encoding = tiktoken.encoding_for_model("gpt-4")

# # Test it
text = "Hello, world! How are you?"
tokens = encoding.encode(text)

print(f"Text: {text}")
print(f"Tokens: {tokens}")
print(f"Count: {len(tokens)}")