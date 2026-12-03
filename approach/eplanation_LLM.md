## The approach

1. Understand tokenization
2. Understand Byte Pair Encoding (how tokens are made)
3. Understand the context window
4. Understand bits and bytes
5. Read the research papers

## 1 Understand tokenization

Tokenization means breaking a sentence into small pieces called tokens.

Why do we need tokens? The model works only with numbers, and it needs a fixed list of pieces (a vocabulary). Each token in this list gets one unique number, called an ID. If we used single bytes for everything, a paragraph would become very long. If we used whole words, the list would become too big. Tokens are the middle way.

Where do the first IDs come from? 1 byte = 8 bits. A bit is 0 or 1. With 8 bits we can make 2 x 2 x 2 x 2 x 2 x 2 x 2 x 2 = 256 different values (0 to 255). So the first 256 IDs are the 256 byte values.

Every character is stored as bytes. For English letters the byte value matches the ASCII value:

l = 108, o = 111, w = 111... (check this yourself)

Example: lowest = l (108), o (111), w (119), e (101), s (115), t (116)

ASCII covers only English. For other languages and emojis we use UTF-8, which can use 1 to 4 bytes for one character. Because we start from bytes, any text in any language can be written, so nothing is ever "unknown".

Important: an ID is only a label, like a roll number. It does not carry meaning. The model learns meaning later, from training.

Later, common pairs of bytes are merged into new tokens, and those get new IDs starting from 256. This is Byte Pair Encoding.

Whole idea: **Tokenization = break the text into tokens, then give each token an ID from a fixed vocabulary.**

Analogy: a tokenizer is like a lookup table. It turns text into numbers, and numbers back into text.

## 2. Understand Byte Pair Encoding (how tokens are made)

