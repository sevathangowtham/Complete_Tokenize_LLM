import regex as re
from collections import Counter

PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

"""for t in ["dog. dog! dog?", "Hello world, I'm 25!", "hello ಕನ್ನಡ"]:
   print(t , '->' , re.findall(PATTERN, t))"""  #we can see how the chunk is ca be happend

#text = "Gowtham's will to home!"
#print(re.findall(PATTERN, text))
num_bytes = 256
end_of_text = "<|endoftext|>"
def vocab_size(num_merge , spacial_token = 1):
    return num_bytes + num_merge + spacial_token

# we are calcualting the vocabulary size. 

# step 3 : do not merge accros rool regex 
# as we know the naturel 3 way to split the tex like word and charecter for box and BPE  unicode character and we all know GPT-2 what problem it's solving too it's focussing on byte level.

PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

#spkit into chunk bpe will be merge onley insite the chunk 

def split_inot_chunk(text):
    return re.findall(PATTERN , text )

#step 4 
def count_pairs(ids):
    return Counter(zip(ids , ids[1]))

def merge(ids , pairs, new_id ):
      out , i = [], 0
      while i < len(ids):
          if i < len(ids) - 1 and (ids[i] , ids[i + 1 ]) == pairs:
              out.append(new_id)
              i +=2
          else:
              out.append(ids[i])
              i += 1 
      return out
# merge the frequency word but after converthing into chunk .
def train(text , num_merge):
   chunks = re.findall(PATTERN,text) # cut into chunk
   ids = [list(c.encode('utf-8')) for c in chunks]
   merges = {}
   for round_no in range (num_merge):
    pairs = Counter()
    for chunk in ids:
        pairs.update(zip(chunk, chunk[1:]))
        if not pairs or max(pairs.values()) <2 :
            break
        best = max(pairs,key=pairs)
        merges[best] = 256 + round_no
        ids = [merge(chunk, best, 256 + round_no) for chunk in ids]
    return merges
text = 'write down which merge you expect to be the very first one for a normal' \
' English paragraph. The pair with the highest count wins, and remember' \
' that spaces are attached to the front of words.'
merges = train(text,44)
print(merges)

 

print(split_inot_chunk(text))