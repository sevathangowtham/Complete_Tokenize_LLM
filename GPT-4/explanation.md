##  1. What GPT-4's tokenizer is, and why it came

let's understand the gpt-4 there no much different it as same as gpt-2 like BPE byte level and little nit of diiferent approach it 2X byte or vocabe size 100k and more spacial token , different training text.

## WHY it came (these are the visible problems of GPT-2's tokenizer that we measured):
 - "DON'T" was cut badly, because only lowercase contractions were handled.
 - A long number was one big chunk, so digits merged in arbitrary groups.
 - Code (indentation, new lines, brackets) wasted many tokens.
 - Other languages, like Kannada, cost one token per byte.
OpenAI did niot publish all of its reasons. What we can do is compare the two tokenizers

```contractionn``` where not handle in the upper case.  for my recalling purpous. 

## STEP 2. WHAT STAYS THE SAME
- Start from the 256 bytes, so nothing is ever unknown.
- Cut the text into chunks with a regex; BPE merges only INSIDE a chunk.
- Training = count pairs inside chunks, merge the best, give the next ID, repeat.
- Encoding = apply the merges lowest ID first.
- Decoding = expand IDs back to bytes, then read them as UTF-8.
 So the code below is your GPT-2 code. The only change: `pattern` is a parameter.

 ## step 3. The new regex, piece by piece

 
 ``` 
 "DON'T"
  gpt-2 : ['DON', "'", 'T']
  gpt-4 : ['DON', "'T"]
  '(hello'
  gpt-2 : ['(', 'hello']
  gpt-4 : ['(hello']
  '1234567'
  gpt-2 : ['1234567']
  gpt-4 : ['123', '456', '7']
  'a    b'
  gpt-2 : ['a', '   ', ' b']
  gpt-4 : ['a', '   ', ' b']
  'line1\n\nline2'
  gpt-2 : ['line', '1', '\n', '\n', 'line', '2']
  gpt-4 : ['line', '1', '\n\n', 'line', '2']
None
```
we can see that how  difference from GPT-2 and GPT-4  since  gpt-2 will not have any of the contraction for example we have upper case of DON'T GPT-2 split into three token but in the GPT-4 will have contraction for every lister and number's too.

## 4. Numbers: groups of 1 to 3 digits
 GPT-2 kept a whole number as ONE chunk, so BPE could merge its digits in arbitrary ways.
GPT-4 cuts digits into groups of at most 3, from the LEFT. BPE then cannot build tokens
longer than 3 digits.
A limit that is still there: the cut starts at the left, so 2500 becomes "250" + "0",
while people read it as 2 thousand and 500. The groups do not line up with place value.

```
'1234567'
  gpt-2 : ['1234567']
  gpt-4 : ['123', '456', '7']
  '12345678'
  gpt-2 : ['12345678']
  gpt-4 : ['123', '456', '78']
  'price 2500 rs'
  gpt-2 : ['price', ' 2500', ' rs']
  gpt-4 : ['price', ' ', '250', '0', ' rs']
  ```
  GPT-2 wil keep the hole number but GPT-4 will split into most 3 from left side of the integer. so nothing is unknown. too. 

## STEP 5. SPACES, NEW LINES AND CODE
 
Code is full of new lines, indentation and brackets. In GPT-4's pattern:
- a bracket or other symbol can attach to the next word, "(x" is one chunk;
- new lines attach to the punctuation before them, "):\n" is one chunk;
- blank lines stay together.
A plain run of spaces, like "a    b", is cut the same way as in GPT-2. The gains are
mainly about new lines and punctuation, so look at the code example, not at "a    b".

## STEP 6. VOCABULARY AND SPECIAL TOKENS
GPT-2:  256 bytes + 50,000 merges + 1 special token          = 50,257
GPT-4:  256 bytes + about 100,000 merges + several specials  = about 100,277
(tiktoken reports the exact number: n_vocab)
A bigger vocabulary means more words and word pieces get their own token, so the same text
needs fewer tokens. The price: a bigger embedding table in the model, and rare tokens
get less training.
GPT-4 has several special tokens, not one: end of text, three for "fill in the middle"
(used for code), and one that marks the end of a prompt. Print them with tiktoken, in step 8.


## STEP 8. THE REAL GPT-2 AND GPT-4 SIDE BY SIDE (tiktoken)
REAL_TESTS = [
    "the cat sat",
    "DON'T",
    "1234567",
    "ಕನ್ನಡ ಕನ್ನಡ",
    "hello 😀",
    "def f(x):\n    return x + 1\n\nprint(f(2))\n",
]


def compare_real():
    print("---- STEP 8: real GPT-2 against real GPT-4 (tiktoken) ----")
    try:
        import tiktoken
        gpt2 = tiktoken.get_encoding("gpt2")
        gpt4 = tiktoken.get_encoding("cl100k_base")
        print("  vocabulary sizes:", gpt2.n_vocab, "(gpt2) |", gpt4.n_vocab, "(gpt4)")
        print("  gpt4 special tokens:", getattr(gpt4, "_special_tokens", "not available"))
        real_pattern = getattr(gpt4, "_pat_str", None)
        print("  gpt4 pattern matches mine:", real_pattern == GPT4_PATTERN)
        if real_pattern != GPT4_PATTERN:
            print("  the real pattern is:", real_pattern)
        for t in REAL_TESTS:
            a, b = len(gpt2.encode(t)), len(gpt4.encode(t))
            print("  ", repr(t)[:44].ljust(46), "gpt2:", str(a).rjust(3), "| gpt4:", str(b).rjust(3))
    except Exception as error:
        print("  skipped:", type(error).__name__, error)
