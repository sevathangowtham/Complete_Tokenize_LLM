## 1. Why GPT-2 needed a new tokenizer

### The three older ways, and their problems

**1. Words: one box per word.**
Example: my vocabulary knows `I`, `love`, `india`.
A new sentence has words I have never seen. Those words get no box, so they become `[UNK]` and the model loses them.
Problem: unknown words.

**2. Characters: one box per letter.**
Nothing is ever unknown. Even a new word like `artificial` is made of known letters.
Problem: the sequences become very long. That means more computing, more memory, and the model has to read many more pieces to understand one sentence.

**3. BPE on Unicode characters.**
BPE starts from small pieces and merges the pairs that appear most often, so common words become one token.
Problem: Unicode has more than 140,000 characters, so the starting vocabulary is already huge. Rare characters get very little training, and a character never seen before is still unknown.

### What GPT-2 chose

GPT-2 did not invent BPE. Its new idea was to run BPE on **bytes** instead of characters. This is called byte-level BPE.

### Why 256 is better than 140,000

- Every text in every language is made of bytes, and a byte has one of 256 values (0 to 255).
- So the starting vocabulary is only 256 pieces.
- Nothing can ever be unknown, because any text can be written with those 256 bytes.
- Merging then makes common pieces into single tokens, so sequences stay short.