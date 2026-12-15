# Tokenization from scratch: BPE, GPT-2 and GPT-4

This repo describes what I learned and which problem each tokenizer solves.

## What is inside
- `tokenization_main.ipynb`: BPE from scratch
- `GPT-2/GPT_2.py`: GPT-2 style tokenizer (byte-level BPE with regex splitting)
- `GPT-4/GPT_4.py`: the GPT-4 regex and a comparison with GPT-2
Each file has explanations in the comments.

## The problem: how to split text into IDs

A model works only with numbers. There are three older ways to split text, and each has a problem.

1. **Word per box.** Each word gets one ID.
   If the model sees a new word it has never seen, there is no ID for it. It becomes `[UNK]` and the model loses that word.
2. **Character per box.** Each letter gets one ID.
   Nothing is ever unknown, but the sequence becomes very long. That means more computing, more memory, and less text fits in the model's window.
3. **BPE on Unicode characters.** BPE starts from small pieces and merges the pairs that appear most often, so common words become one token.
   The problem: Unicode has more than 140,000 characters, so the starting vocabulary is already huge.

## What GPT-2 changed
- **Byte-level BPE.** Start from the 256 bytes instead of characters. Nothing is ever unknown, and the starting vocabulary is only 256.
- **Regex split.** Cut the text into chunks first (words, numbers, punctuation). BPE merges only inside a chunk, so `dog` is never glued to `.`.

## What GPT-4 changed
Same machine, better settings: contractions in any case, digits in groups of up to 3, newlines and code handled better, and a vocabulary of about 100,000.

## My results
- My tokenizer: 349 bytes became 125 tokens (2.79 bytes per token) with 42 merges on a small text.
- Round trip `decode(encode(text)) == text` passes, also for Kannada, emoji and the special token.
- Kannada `ಕನ್ನಡ ಕನ್ನಡ` (11 characters): 31 tokens in the real GPT-2, 20 in GPT-4. English `the cat sat`: 3 tokens in both.
- Limit: Kannada is still expensive, because less Kannada text was in the training data.

## What I learned
- Starting from bytes means nothing is ever unknown.
- The regex decides what BPE is allowed to merge.
- Training data decides which languages get cheap tokens.

## How to run
```bash
pip install regex tiktoken
python GPT_2.py
python GPT_4.py
```
(`tiktoken` is used only to compare with the real tokenizers.)

## Next
- Load the real GPT-2 merges and match its IDs exactly.
- Train on a larger text, and test Kannada training data.