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

## Step 4: Training

It is the same loop as normal BPE, but pairs are counted **inside chunks only**.

1. Cut the text into chunks with the regex.
2. Turn each chunk into bytes.
3. Count the pairs inside each chunk.
4. The most frequent pair gets the next ID (256, 257, ...) and is merged in every chunk.
5. Save it in the merge table, then repeat.

The merge table isIT an ordered list. The first merge has the highest priority.
Real    /{}Y did 50,000 merges on a very large text. My file did 42 merges on a small sample.

## Step 5: Encoding

1. Cut the new text into chunks with the same regex.
2. Turn each chunk into bytes.
3. Apply the learned merges, lowest ID first, until none is left.
4. Join the results.

Why lowest ID first: a later merge is built from pieces that an earlier merge made.

## Step 6: The byte-to-character trick

Some bytes are invisible in a text file (space, newline, tab).
GPT-2 maps all 256 bytes to visible characters: space becomes `Ġ`, newline becomes `Ċ`.
This is only for display. The tokens are still bytes.

A side effect: the real GPT-2 gives IDs 0 to 255 in this mapping order, not in byte order.

| byte | real GPT-2 ID | my ID |
|---|---|---|
| `!` | 0 | 33 |
| `a` | 64 | 97 |
| space | 220 | 32 |

Merge IDs (256 and up) work the same way in both.

## Step 7: The special token

`<|endoftext|>` marks the end of a document. BPE never builds it.
It gets its own ID after the last merge (real GPT-2: 50,256).

When encoding: cut the text at the special string, encode the normal parts, and put the special ID in between.
Through the special route it is 1 token. As plain text it is 13 tokens.

Vocabulary size = 256 bytes + merges + special tokens.
Real GPT-2: 256 + 50,000 + 1 = 50,257.

## Step 8: Decoding

1. Expand every ID back to bytes. A merged ID is made of two older IDs, so keep expanding until the ID is below 256.
2. Join the bytes.
3. Read them as UTF-8 with `errors="replace"`, so bad bytes do not crash it.

**Bug I found.** The special-token dictionary must map ID -> string.
I wrote `{v: k for v, k in spacial.items()}`, which keeps string -> ID.
The fix is `{v: k for k, v in spacial.items()}`.

## Step 9: Checks and results

Main test: `decode(encode(text))` must give the same text back.
It passed, also for Kannada, emoji and the special token.

- Compression: 349 bytes -> 125 tokens = 2.79 bytes per token (42 merges).
- My byte IDs match the real GPT-2 (`!` 0, `a` 64, space 220).
- `tiktoken` confirmed the real GPT-2 vocabulary: 50,257 tokens.

| text | real GPT-2 | mine | why |
|---|---|---|---|
| `the cat sat` | 3 | 3 | the words were in my sample |
| `dog. dog! dog?` | 6 | 7 | the real one has a token for `dog` |
| `ಕನ್ನಡ ಕನ್ನಡ` | 31 | 31 | neither has Kannada merges, one token per byte |
| `hello 😀` | 3 | 9 | the real one has `hello` and the emoji bytes merged |

The algorithm is the same. The difference is the training data.

## Step 10: Limits of GPT-2's tokenizer

1. **Indian scripts.** The pattern has no `\p{M}` (marks), so the virama cuts a Kannada word into three chunks that can never merge.
2. **Numbers.** `1234567` is one chunk, so digits merge in arbitrary groups.
3. **Contractions.** Only lowercase: `don't` is cut well, `DON'T` is not.
4. **Spaces.** `a    b` gives `['a', '   ', ' b']`, so runs of spaces are handled badly.
5. **English-heavy data.** Kannada costs 31 tokens for 31 bytes, one token per byte.

## What is tiktoken?

`tiktoken` is OpenAI's tokenizer library. It has the real vocabularies of their models (`gpt2`, `cl100k_base` for GPT-4, and others).
I use it only to check my own tokenizer: `tiktoken.get_encoding("gpt2")`.
Install: `python -m pip install tiktoken`.

## What I learned

- Byte-level BPE starts from 256 bytes, so nothing is ever unknown.
- The regex decides what BPE is allowed to merge.
- Training data decides who gets cheap tokens.
