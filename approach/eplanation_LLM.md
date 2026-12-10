# Tokenization notes

## The approach

1. Understand tokenization
2. Understand Byte Pair Encoding (BPE)
3. Understand the context window
4. Understand bits and bytes
5. Read the research papers

## 1. Understand tokenization

Tokenization means breaking a sentence into small pieces called tokens.

Why do we need tokens? The model works only with numbers, and it needs a fixed list of pieces (a vocabulary). Each token in this list gets one unique number, called an ID. If we used single bytes for everything, a paragraph would become very long. If we used whole words, the list would become too big. Tokens are the middle way.

Where do the first IDs come from? 1 byte = 8 bits. A bit is 0 or 1. With 8 bits we can make 2 x 2 x 2 x 2 x 2 x 2 x 2 x 2 = 256 different values (0 to 255). So the first 256 IDs are the 256 byte values.

For English letters, the byte value matches the ASCII value.
Example: lowest = l (108), o (111), w (119), e (101), s (115), t (116)

ASCII covers only English. For other languages and emojis we use UTF-8, which uses 1 to 4 bytes for one character. Because we start from bytes, any text in any language can be written, so nothing is ever "unknown".

Important: an ID is only a label, like a roll number. It does not carry meaning. The model learns meaning later, from training.

Later, common pairs of bytes are merged into new tokens, and those get new IDs starting from 256. This is Byte Pair Encoding.

Whole idea: **Tokenization = break the text into tokens, then give each token an ID from a fixed vocabulary.**

Analogy: a tokenizer is like a lookup table. It turns text into numbers, and numbers back into text.

## 2. Understand Byte Pair Encoding (BPE)

BPE is an algorithm that learns which pairs of pieces to merge, so common pieces become single tokens.

### Why do we need BPE?

Raw bytes never lose any information, but they make the sequence very long. A Kannada word that has 5 characters becomes 15 bytes. Long sequences are slow, expensive, and fill up the model's context window. BPE makes the sequence shorter by merging the pairs that appear most often.

### How does it work? (training)

1. Start with bytes. IDs 0 to 255 are the 256 possible byte values.
2. Count every neighbouring pair of IDs.
3. Take the most frequent pair and give it a new ID, starting from 256.
4. Replace that pair everywhere with the new ID.
5. Save "this pair = this new ID" in the merge table.
6. Repeat until we have enough merges, or no pair repeats.

Example: `aaabdaaabac` has 11 pieces. After 3 merges it has 5 pieces.

```text
(97, 97)  -> 256   (aa)
(256, 97) -> 257   (aaa)
(257, 98) -> 258   (aaab)
```

### Regex pre-splitting

Problem: BPE does not know where a word ends, so it can glue a word to the punctuation next to it. With many `dog.`, `dog!` and `dog?`, it learns a token for each one.

Fix: first cut the text into chunks with a regex (words, numbers, punctuation). BPE then merges only inside a chunk, never across two.

Example: `dog. dog! dog?` -> `['dog', '.', ' dog', '!', ' dog', '?']`
The space goes to the front of the next word (` dog`).

Details are in my GPT-2 notes, Step 3.

### Encode and decode

- **Encode**: turn text into bytes, then apply the merge table in the order it was learned (lowest ID first).
- **Decode**: expand every ID back to its bytes, then read the bytes as UTF-8.

Test: `decode(encode(text))` must give the same text back.

## 3. Understand the context window

The context window is the number of tokens a model can look at at one time. GPT-2's window is 1,024 tokens.

The tokenizer decides how much real text fits inside it. If a language needs more tokens for the same text, less text fits.

My test with the real GPT-2:
- English `the cat sat` = 11 characters = 3 tokens.
- Kannada `ಕನ್ನಡ ಕನ್ನಡ` = 11 characters = 31 tokens (one token per byte).

So roughly 10 times less Kannada text fits in the same window. This is a rough number from a very small test, not a general rule.
Newer models have much larger windows, but the same effect remains: more tokens means more cost and less room.

## 4. Understand bits and bytes

- A **bit** is 0 or 1.
- A **byte** is 8 bits. It has 2^8 = 256 possible values (0 to 255).
- Example: `a` = 97 = `01100001` in bits.

UTF-8 uses the first bits of a byte to say how long the character is:

| first bits | meaning |
|---|---|
| `0xxxxxxx` | a 1-byte character (English) |
| `110xxxxx` | the start of a 2-byte character |
| `1110xxxx` | the start of a 3-byte character |
| `11110xxx` | the start of a 4-byte character |
| `10xxxxxx` | a continuation byte (belongs to the byte before it) |

| text | bytes per character |
|---|---|
| English letters | 1 |
| Greek, Russian, Arabic | 2 |
| Kannada, Tamil, Hindi, Chinese | 3 |
| Emoji | 4 |

Examples from my runs:
- `ಕ` = 224, 178, 149. The first byte 224 = `11100000` starts with `1110`, so it is a 3-byte character.
- `😀` = 240, 159, 152, 128. The first byte 240 = `11110000` starts with `11110`, so it is a 4-byte character.
- `ಕನ್ನಡ` = 5 code points = 15 bytes. `தமிழ்` = 5 code points = 15 bytes.

Counting is by code points, not by visible letters. A mark like the virama (`್`) takes its own 3 bytes.

## 5. Research papers

Check each title and year on arXiv or the ACL Anthology before citing.

| paper | I read it for | my question |
|---|---|---|
| Sennrich, Haddow, Birch (2016), Neural Machine Translation of Rare Words with Subword Units | BPE for language models | How is their loop different from mine? |
| Radford et al. (2019), GPT-2 paper | byte-level BPE and the category rule | Why not merge across character types? |
| Kudo and Richardson (2018), SentencePiece | tokenizing raw text, no pre-splitting | What does it solve that regex does not? |
| Kudo (2018), Subword Regularization | the Unigram idea | Why cut a word in different ways? |
| Petrov et al. (2023), Language Model Tokenizers Introduce Unfairness Between Languages | cost differences between languages | Does it agree with my Kannada test? |
| Land and Bartolo (2024), Fishing for Magikarp | glitch (under-trained) tokens | How can a token exist but be untrained? |

## Next i will do GPT-4

- GPT-4's tokenizer and how it differs from GPT-2.
- Optional: load the real 50,000 GPT-2 merges.