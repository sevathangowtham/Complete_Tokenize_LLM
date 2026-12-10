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

## Step 2: What GPT-2's byte-level BPE looks like inside

### The vocabulary
| part | how many | what it is |
|---|---|---|
| Byte tokens | 256 | every possible byte, so nothing is ever unknown |
| Merged tokens | 50,000 | learned by BPE, one per merge, in the order learned |
| Special token | 1 | `<|endoftext|>`, marks the end of a document |
| **Total** | **50,257** | |

Every merge adds one new token, so the vocabulary grows with the number of merges.

### IDs
- IDs 0 to 255 are the 256 bytes.
- The first merge gets ID 256, the second 257, the third 258, and so on.
- Special tokens come after the last merge.

### Why compression matters
GPT-2 can read only 1,024 tokens at a time (its context window).
If the tokenizer wastes tokens, there is less real text in that window.

### Example
256 bytes + 30,000 merges + 2 special tokens = 30,258 tokens.


## Step 3: GPT-2's rule about categories

### The problem
BPE merges by frequency, so it can glue a word to the punctuation next to it. With many `dog.`, `dog!` and `dog?` in the text, the vocabulary fills up with near-copies of the same word.

### The rule
1. Cut the text into chunks by category: letters, numbers, and everything else (punctuation and symbols).
2. BPE may merge only inside a chunk, never across two chunks.
3. Exception: one space may attach to the front of the next chunk, so ` dog` is one chunk.

### Examples
- `dog. dog! dog?` -> `['dog', '.', ' dog', '!', ' dog', '?']` (6 chunks)
- `Hello world, I'm 25!` -> `['Hello', ' world', ',', ' I', "'m", ' 25', '!']`
- `hello ಕನ್ನಡ` -> `['hello', ' ಕನ', '್', 'ನಡ']`

### A weakness
The virama in Kannada is a mark, not a letter, so the original pattern cuts the word in three. Adding `\p{M}` to the letters rule fixes it.


