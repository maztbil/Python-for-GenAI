import os

from transformers import AutoTokenizer

# Load tokenizer for any model
tokenizer = AutoTokenizer.from_pretrained(os.environ.get("GUIDE_HF_MODEL", "gpt2"))
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

text = "Retrieval-Augmented Generation (RAG) combines search with LLMs."

# Encode to token IDs
tokens = tokenizer.encode(text)
print(f"Token count:{len(tokens)}")
print(f"Token IDs:{tokens}")

# Decode back to text
decoded = tokenizer.decode(tokens)
print(f"Decoded:{decoded}")

# Tokenize to see individual tokens
token_strings = tokenizer.convert_ids_to_tokens(tokens)
print(f"Tokens:{token_strings}")

# Batch encoding with padding and truncation (for model input)
batch = ["What is RAG?", "Explain vector databases in detail."]
encoded = tokenizer(
    batch,
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors="pt",  # PyTorch tensors; use "tf" for TensorFlow
)
print(f"\nBatch input_ids shape:{encoded['input_ids'].shape}")
print(f"Attention mask shape:{encoded['attention_mask'].shape}")


# Count tokens for a prompt before sending to any model
def count_tokens(text: str) -> int:
    return len(tokenizer.encode(text))


prompt = "Summarise the following document: " + "word " * 500
print(f"\nPrompt token count:{count_tokens(prompt)}")
