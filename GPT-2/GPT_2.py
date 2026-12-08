import regex as re

PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

for t in ["dog. dog! dog?", "Hello world, I'm 25!", "hello ಕನ್ನಡ"]:
   print(t , '->' , re.findall(PATTERN, t))  #we can see how the chunk is ca be happend

#text = "Gowtham's will to home!"
#print(re.findall(PATTERN, text))

vocab = {i: bytes([i]) for i in range(256)}
for (a, b), idx in merges.items():
    vocab[idx] = vocab[a] + vocab[b]
    print(idx, vocab[idx])

