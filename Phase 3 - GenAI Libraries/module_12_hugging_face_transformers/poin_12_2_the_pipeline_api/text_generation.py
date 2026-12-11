import os

from transformers import pipeline

# Text generation (small local model)
generator = pipeline(
    task="text-generation",
    model=os.environ.get("GUIDE_HF_MODEL", "distilgpt2"),
    device=-1,
)
pad_token = generator.tokenizer.pad_token_id
if pad_token is None:
    pad_token = generator.tokenizer.eos_token_id

output = generator(
    "The future of AI agents is",
    max_new_tokens=50,
    num_return_sequences=2,
    temperature=0.8,
    do_sample=True,
    pad_token_id=pad_token,
)

for i, seq in enumerate(output):
    print(f"Sequence{i + 1}:{seq['generated_text']}")
