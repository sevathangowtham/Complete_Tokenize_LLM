##  1. What GPT-4's tokenizer is, and why it came

let's understand the gpt-4 there no much different it as same as gpt-2 like BPE byte level and little nit of diiferent approach it 2X byte or vocabe size 100k and more spacial token , different training text.

### WHY it came (these are the visible problems of GPT-2's tokenizer that we measured):
#   - "DON'T" was cut badly, because only lowercase contractions were handled.
#   - A long number was one big chunk, so digits merged in arbitrary groups.
#   - Code (indentation, new lines, brackets) wasted many tokens.
#   - Other languages, like Kannada, cost one token per byte.
# OpenAI did not publish all of its reasons. What we can do is compare the two tokenizers