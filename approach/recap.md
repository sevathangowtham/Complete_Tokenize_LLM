## Tokenization: what I built and learned

### The workflow
Text -> tokens -> IDs -> embeddings -> LLM -> scores for every token -> pick the next token -> repeat -> IDs back to text.
The model only works with numbers. The tokenizer is the translator between text and numbers.

### Bytes first
- A computer stores text as bytes (0 to 255). 1 byte = 8 bits, and 2^8 = 256.
- UTF-8 uses 1 byte for English letters, 3 bytes for Kannada and Tamil letters, and 4 bytes for emoji.
- `hello😀` = 9 bytes for 6 characters. `ಕನ್ನಡ` = 15 bytes for 5 characters.
- Counting is by code points, not by visible letters. Marks like the virama take their own 3 bytes.
- Starting from bytes means nothing is ever "unknown".

### Byte Pair Encoding (BPE)
1. Start with the bytes as IDs 0 to 255.
2. Count every neighbouring pair of IDs.
3. Give the most frequent pair a new ID (256, 257, ...) and replace it everywhere.
4. Save "pair = new ID" in the merge table.
5. Repeat until no pair repeats, or until we have enough merges.

Example: `aaabdaaabac` (11 pieces) became 5 pieces after 3 merges.
My tokenizer: 105 bytes became 62 tokens with only 10 merges.

### Regex pre-splitting
BPE does not know where a word ends, so it can glue `dog` to `.`.
A regex first cuts the text into chunks (words, numbers, punctuation), and BPE only merges inside a chunk.
The space goes to the front of the next word (` dog`).
I found that the GPT-2 pattern cuts Kannada at the virama, and fixed it by adding `\p{M}` (marks) to the letters rule.

### Encode, decode and special tokens
- Encode: split with the same regex, then apply the learned merges in the order they were learned (lowest ID first).
- Decode: expand every ID back to bytes, then read the bytes as UTF-8 (`errors="replace"` so bad bytes don't crash it).
- Special tokens like `<|endoftext|>` get their own IDs after the merges, and are not built by BPE.
  Through the special route it is 1 token. Through plain encode it is 13 tokens.
- Round trip test: decode(encode(text)) must equal the text.

### GPT-4's tokenizer (cl100k_base)
Same design as mine: byte-level BPE, regex pre-splitting, special tokens, about 100,000 tokens.
Numbers are cut into groups of up to 3 digits (1234567 -> 123, 456, 7).

### What I measured with tiktoken
| text | characters | tokens |
|---|---|---|
| the cat sat | 11 | 3 |
| ಕನ್ನಡ ಕನ್ನಡ | 11 | 20 |
| தமிழ் | 5 | 7 |
| hello 😀 | 7 | 2 |

Kannada cost about 1.8 tokens per character, and English about 0.27. One Kannada letter is split into two tokens.
This is a small sample, not a general rule.
Reason: the tokenizer was trained on mostly English text, so few Kannada merges were learned.

### Other tokenizers
- WordPiece (BERT): picks the pair with the best "bond" score, not the highest count.
- Unigram: starts with a big list and removes the least useful pieces.
- SentencePiece: a toolkit that works on raw text, with no regex step, and can run BPE or Unigram.

### Why LLMs fail on some tasks
Spelling and letter counting (strawberry = str + aw + berry), arithmetic (digit groups move), `dog` / ` dog` / `Dog` as three different tokens, glitch tokens, and the extra cost for other languages.

### Still to do
- Train on English only and on English + Kannada, and compare the token counts on new Kannada text.
- Read the papers.