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


## step 3: GPT-2 rule
1. First cut text into chunk by category: letter's , numbers, and everything else  (punctuation , symble)

2. BPE may merge only inside a chunk, never across two.


how it do an chunk 

1) For dog. dog! dog?, how many chunks, and which ones?
we have amost everything is same word but at the end of the word we have different punctuation if it is BPE it would have merge the token by most ferquence one which is dog. is on of the id and so on but gpt-2 will take has indicual chunk and total of 6 chunnk even the punction will be one chunk. 

2) Where does I'm get cut?

I is one chunk and 'm is one chunk

3) What happens to the Kannada word? 
no idea obut kannada word.
