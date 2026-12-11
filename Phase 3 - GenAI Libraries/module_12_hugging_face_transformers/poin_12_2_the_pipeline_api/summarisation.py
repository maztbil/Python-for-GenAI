import os

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Transformers 5 uses encoder-decoder generation directly for summarisation.
model_name = os.environ.get("GUIDE_HF_MODEL", "facebook/bart-large-cnn")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

article = """
Large language models have fundamentally changed how software is built.
Developers now reach for AI APIs as naturally as they reach for database clients.
The shift from rule-based systems to neural language models has accelerated
since the release of GPT-3 in 2020, and the pace has only increased with
instruction-tuned models like ChatGPT, Claude, and Gemini. These models can
write code, explain concepts, extract information, and reason through complex
problems - tasks that previously required specialised rule-based systems or
significant human effort.
"""

inputs = tokenizer(article, return_tensors="pt", truncation=True)
summary = model.generate(**inputs, max_new_tokens=60, min_new_tokens=20, do_sample=False)
print(tokenizer.decode(summary[0], skip_special_tokens=True))
