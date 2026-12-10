import regex as re
import tiktoken
from collections import Counter

PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

"""for t in ["dog. dog! dog?", "Hello world, I'm 25!", "hello ಕನ್ನಡ"]:
   print(t , '->' , re.findall(PATTERN, t))"""

#text = "Gowtham's will to home!"
#print(re.findall(PATTERN, text))

num_bytes = 256
end_of_text = "<|endoftext|>"

def vocab_size(num_merge, spacial_token=1):
    return num_bytes + num_merge + spacial_token

# we are calculating the vocabulary size.

# step 3 : do not merge across regex rules
# BPE will merge only inside the chunk.

PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def split_inot_chunk(text):
    return re.findall(PATTERN, text)

# step 4

def count_pairs(ids):
    return Counter(zip(ids, ids[1:]))

def merge(ids, pairs, new_id):
    out, i = [], 0

    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pairs:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1

    return out

# merge the most frequent pair after converting into chunks.

def train(text, num_merge):
    chunks = split_inot_chunk(text)  # cut into chunks

    ids = [list(c.encode('utf-8')) for c in chunks]

    merges = {}

    for round_no in range(num_merge):

        pairs = Counter()

        for chunk in ids:
            pairs.update(zip(chunk, chunk[1:]))

        if not pairs or max(pairs.values()) < 2:
            break

        best = max(pairs, key=pairs.get)

        merges[best] = 256 + round_no

        ids = [merge(chunk, best, 256 + round_no) for chunk in ids]

    return merges


"""text = 'write down which merge you expect to be the very first one for a normal' \
       ' English paragraph. The pair with the highest count wins, and remember' \
       ' that spaces are attached to the front of words.'
print(split_inot_chunk(text))
merges = train(text, 44)

print(merges)
"""
# vocab 
def built_vocab(merges):
    vocabs = {i : bytes([i]) for i in range(num_bytes)}
    for (a , b) , idx in merges . items():
        vocabs[idx] = vocabs[a] + vocabs[b]
    return vocabs

# STEP 5. ENCODING WITH RANKS (lowest ID first)  (your encode)
def encode_chunk(chunk_id, merges):
    while len(chunk_id) >= 2:

        pairs = count_pairs(chunk_id)

        pair = min(pairs, key=lambda p: merges.get(p, float('inf')))

        if pair not in merges:
            break

        chunk_id = merge(chunk_id, pair, merges[pair])

    return chunk_id

#print(encode_chunk([65, 66, 67], merges))
def encode(text , merges):
    ids = []

    for chunk in split_inot_chunk(text):
        ids.extend(encode_chunk(list(chunk.encode('utf-8')),merges))

        return ids

#print(encode(text , merges))
# encoding the chunk after we chunk them and convert the each letter into byte in there own nbase id.


# STEP 6. THE BYTE-TO-CHARACTER TRICK
def byte_to_unicode():
    bs= (list(range(ord('!'), ord('-')+1))+
         list(range(ord("¡"), ord("¬") + 1)) 
         + list(range(ord("®"), ord("ÿ") + 1)))
    # byte unicode char is shoe unvisable charcter. GPT-2 solve those problem. something like spacial charecter or space new line etc. 

    cs = bs[ : ]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256+n)
            n +=1
    return dict(zip(bs, [chr(c) for c in cs]))
BYTE_TO_CHAR = byte_to_unicode()
print(BYTE_TO_CHAR)

# convert unvisable charecter to visable charecter so it's gpt-2 resolverd the issues. 
#penAI's code maps every one of the 256 bytes to a VISIBLE character:
def show(token_bytes):
    return "".join(BYTE_TO_CHAR[b] for b in token_bytes)

"""text = '2345f'
enc = text.encode('utf-8')
print(show(enc))"""

def real_gpt_ids_bytes():
    return {byte: position for position, byte in enumerate(BYTE_TO_CHAR)}
# for example i have somethe spacial charecter like 
# This step creates a mapping between each byte value (0–255)
# and its corresponding token ID in the original GPT-2 vocabulary.
# It uses enumerate() to assign IDs based on the byte-to-Unicode mapping order.

# STEP 7. THE SPECIAL TOKEN <|endoftext|>

def make_special(merges):
    """Give <|endoftext|> the first free ID (right after the last merge)."""
    return {end_of_text: num_bytes + len(merges)}


def encode_with_special(text, merges, special):
    pattern = "(" + "|".join(re.escape(s) for s in special) + ")"   # the brackets keep the separator
    ids = []
    for part in re.split(pattern, text):
        if part in special:
            ids.append(special[part])                        # one token for the whole string
        else:
            ids.extend(encode(part, merges))                 # ordinary text: the normal encode
    return ids

# STEP 8. DECODING
def decode(ids , merges , spacial = None):
    spacial = spacial or {}
    invers_spacial = { v : k  for v , k in spacial . items()}
    expand = {new_id: pair for pair, new_id in merges.items()}

    def to_bytes(i):
        if i in invers_spacial:
            return list(invers_spacial[i].encode('utf-8'))
        if i < num_bytes :
            return [i]
        left , right = expand[i]

        return to_bytes[left] + to_bytes[right]

    all_bytes = []
    for i in ids:
        all_bytes.extend(to_bytes(i))

    return bytes(all_bytes).decode('utf-8' , errors='replace')


# step 9
SAMPLE_TEXT = """
the cat sat on the mat. the dog sat on the log! the cat and the dog are friends.
the cat said hello to the dog, and the dog said hello to the cat.
the dog ran to the park, and the cat ran to the park too.
the sun is hot, the sky is blue, and the cat and the dog like the sun.
in the park the cat sat on the grass, and the dog sat on the grass too.
"""

def check():
    merges = train(SAMPLE_TEXT , 60)
    spacial = make_special(merges)
    print("merges learned:", len(merges), "| vocabulary size:", vocab_size(len(merges)))

    # test them
    tests = ["the cat sat", "xyz", "hello world", "ಕನ್ನಡ", "hello 😀"]
    for t in tests:
        assert decode(encode(t, merges), merges) == t, "round trip failed for " + repr(t)
    both = "hello" + end_of_text + "world"
    ids = encode_with_special(both, merges, spacial)
    assert spacial[end_of_text] in ids
    assert decode(ids, merges, spacial) == both
    print("round trips work (including Kannada, emoji and the special token)")

    #compare byte before after token

    n_bytes = len(SAMPLE_TEXT.encode("utf-8"))
    n_tokens = len(encode(SAMPLE_TEXT, merges))
    print("compression:", n_bytes, "bytes ->", n_tokens, "tokens =", round(n_bytes / n_tokens, 2), "bytes per token")


    vocab = built_vocab(merges)
    print("first 10 merges:")
    for (a, b), idx in list(merges.items())[:10]:
        print("  ", idx, vocab[idx], "  file style:", show(vocab[a]), show(vocab[b]))


        real = real_gpt_ids_bytes()
        print("byte IDs  (real GPT-2 vs yours):",
          "'!'", real[ord("!")], "vs", ord("!"), "|",
          "'a'", real[ord("a")], "vs", ord("a"), "|",
          "space", real[ord(" ")], "vs", ord(" "))

    try:
        gpt2 = tiktoken.get_encoding("gpt2")
        print("real GPT-2 vocabulary size:", gpt2.n_vocab, "(expect 50257)")
        for t in ["the cat sat", "dog. dog! dog?", "ಕನ್ನಡ ಕನ್ನಡ", "hello 😀"]:
            real_ids = gpt2.encode(t)
            mine = encode(t, merges)
            print("  ", repr(t), "| real GPT-2:", len(real_ids), "tokens | mine:", len(mine), "tokens")
    except Exception as error:
        print("real GPT-2 comparison skipped:", type(error).__name__, error)

# t

def show_limits():
    print("---- STEP 10: limits ----")
    for t in ["hello ಕನ್ನಡ", "1234567", "don't DON'T", "a    b"]:
        print(" ", repr(t), "->", split_inot_chunk(t))

if __name__ == "__main__":
    print("vocabulary of the real GPT-2:", vocab_size(50000), "tokens (256 + 50,000 + 1)")
    print("---- STEP 3: the chunks ----")
    for t in ["dog. dog! dog?", "Hello world, I'm 25!"]:
        print(" ", repr(t), "->", split_inot_chunk(t))
    check()
    show_limits()
    