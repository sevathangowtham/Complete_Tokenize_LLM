
import regex as re
import tiktoken
from collections import Counter

PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

num_bytes = 256
end_of_text = "<|endoftext|>"


def vocab_size(num_merge, spacial_token=1):
    return num_bytes + num_merge + spacial_token


# STEP 3: CUT TEXT INTO CHUNKS
def split_inot_chunk(text):
    return re.findall(PATTERN, text)


# STEP 4: GPT-2 TRAINING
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


def train(text, num_merge):
    chunks = split_inot_chunk(text)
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


def built_vocab(merges):
    vocabs = {i: bytes([i]) for i in range(num_bytes)}

    for (a, b), idx in merges.items():
        vocabs[idx] = vocabs[a] + vocabs[b]

    return vocabs


# STEP 5: GPT-2 ENCODING
def encode_chunk(chunk_id, merges):
    while len(chunk_id) >= 2:
        pairs = count_pairs(chunk_id)

        pair = min(pairs, key=lambda p: merges.get(p, float('inf')))

        if pair not in merges:
            break

        chunk_id = merge(chunk_id, pair, merges[pair])

    return chunk_id


def encode(text, merges):
    ids = []

    for chunk in split_inot_chunk(text):
        ids.extend(encode_chunk(list(chunk.encode('utf-8')), merges))

    return ids


# STEP 6: BYTE-TO-UNICODE
def byte_to_unicode():
    bs = (
        list(range(ord('!'), ord('~') + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )

    cs = bs[:]
    n = 0

    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1

    return dict(zip(bs, [chr(c) for c in cs]))


BYTE_TO_CHAR = byte_to_unicode()


def show(token_bytes):
    return "".join(BYTE_TO_CHAR[b] for b in token_bytes)


def real_gpt_ids_bytes():
    return {byte: position for position, byte in enumerate(BYTE_TO_CHAR)}


# STEP 7: SPECIAL TOKEN
def make_special(merges):
    return {
        end_of_text: max(merges.values(), default=num_bytes - 1) + 1
    }


def encode_with_special(text, merges, special):
    pattern = "(" + "|".join(re.escape(s) for s in special) + ")"

    ids = []

    for part in re.split(pattern, text):
        if part in special:
            ids.append(special[part])
        else:
            ids.extend(encode(part, merges))

    return ids


# STEP 8: DECODING
def decode(ids, merges, spacial=None):
    spacial = spacial or {}

    invers_spacial = {v: k for k, v in spacial.items()}

    expand = {new_id: pair for pair, new_id in merges.items()}

    def to_bytes(i):
        if i in invers_spacial:
            return list(invers_spacial[i].encode('utf-8'))

        if i < num_bytes:
            return [i]

        left, right = expand[i]

        return to_bytes(left) + to_bytes(right)

    all_bytes = []

    for i in ids:
        all_bytes.extend(to_bytes(i))

    return bytes(all_bytes).decode('utf-8', errors='replace')


# STEP 9: GPT-2 CHECKS
SAMPLE_TEXT = """
the cat sat on the mat. the dog sat on the log! the cat and the dog are friends.
the cat said hello to the dog, and the dog said hello to the cat.
the dog ran to the park, and the cat ran to the park too.
the sun is hot, the sky is blue, and the cat and the dog like the sun.
in the park the cat sat on the grass, and the dog sat on the grass too.
"""


def check():
    merges = train(SAMPLE_TEXT, 60)

    spacial = make_special(merges)

    print(
        "merges learned:", len(merges),
        "| vocabulary size:", vocab_size(len(merges))
    )

    tests = [
        "the cat sat",
        "xyz",
        "hello world",
        "ಕನ್ನಡ",
        "hello 😀"
    ]

    for t in tests:
        assert decode(encode(t, merges), merges) == t, (
            "round trip failed for " + repr(t)
        )

    both = "hello" + end_of_text + "world"

    ids = encode_with_special(both, merges, spacial)

    assert spacial[end_of_text] in ids
    assert decode(ids, merges, spacial) == both

    print("round trips work (including Kannada, emoji and the special token)")

    n_bytes = len(SAMPLE_TEXT.encode("utf-8"))
    n_tokens = len(encode(SAMPLE_TEXT, merges))

    print(
        "compression:", n_bytes, "bytes ->", n_tokens,
        "tokens =", round(n_bytes / n_tokens, 2), "bytes per token"
    )

    vocab = built_vocab(merges)

    print("first 10 merges:")

    for (a, b), idx in list(merges.items())[:10]:
        print(
            "  ", idx, vocab[idx],
            "  file style:", show(vocab[a]), show(vocab[b])
        )

    real = real_gpt_ids_bytes()

    print(
        "byte IDs (real GPT-2):",
        "'!'", real[ord("!")], "vs", ord("!"), "|",
        "'a'", real[ord("a")], "vs", ord("a"), "|",
        "space", real[ord(" ")], "vs", ord(" ")
    )

    try:
        gpt2 = tiktoken.get_encoding("gpt2")

        print("GPT-2 vocabulary size:", gpt2.n_vocab, "(expect 50257)")

        for t in ["the cat sat", "dog. dog! dog?", "ಕನ್ನಡ ಕನ್ನಡ", "hello 😀"]:
            real_ids = gpt2.encode(t)
            mine = encode(t, merges)

            print(
                "  ", repr(t),
                "| real GPT-2:", len(real_ids), "tokens",
                "| mine:", len(mine), "tokens"
            )

    except Exception as error:
        print(
            "real GPT-2 comparison skipped:",
            type(error).__name__, error
        )


# STEP 10: GPT-2 LIMITS
def show_limits():
    print("---- STEP 10: limits ----")

    for t in ["hello ಕನ್ನಡ", "1234567", "don't DON'T", "a    b"]:
        print(" ", repr(t), "->", split_inot_chunk(t))


# ============================================================
# GPT-4-ERA ENCODING: cl100k_base
# ============================================================

# Exact regex pattern used by tiktoken's cl100k_base encoding.
GPT4_PATTERN = (
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|"""
    r"""[^\r\n\p{L}\p{N}]?+\p{L}++|"""
    r"""\p{N}{1,3}+|"""
    r""" ?[^\s\p{L}\p{N}]++[\r\n]*+|"""
    r"""\s*[\r\n]|"""
    r"""\s+(?!\S)|"""
    r"""\s+"""
)


# STEP 3: GPT-4 CHUNK SPLITTING
def split_inot_chunk_gpt4(text):
    return re.findall(GPT4_PATTERN, text)


# STEP 4: GPT-4 TRAINING
# Separate function so the original GPT-2 train() stays unchanged.
def train_gpt4(text, num_merge):
    chunks = split_inot_chunk_gpt4(text)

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


# STEP 5: GPT-4 ENCODING
def encode_gpt4(text, merges):
    ids = []

    for chunk in split_inot_chunk_gpt4(text):
        ids.extend(
            encode_chunk(list(chunk.encode('utf-8')), merges)
        )

    return ids


# STEP 6: COMPARE GPT-2 AND GPT-4 PATTERNS
def show_pattern_differents():
    print("---- GPT-2 vs GPT-4 PATTERNS ----")

    test = [
        "DON'T",
        "(hello",
        "1234567",
        "a    b",
        "line1\n\nline2"
    ]

    for t in test:
        print(" ", repr(t))
        print("  gpt-2:", re.findall(PATTERN, t))
        print("  gpt-4:", re.findall(GPT4_PATTERN, t))


# STEP 7: NUMBER COMPARISON
def show_number():
    print("---- STEP 7: NUMBERS ----")

    for t in ["1234567", "12345678", "price 2500 rs"]:
        print(" ", repr(t))
        print("  gpt-2:", re.findall(PATTERN, t))
        print("  gpt-4:", re.findall(GPT4_PATTERN, t))


# STEP 8: SPACES, NEW LINES AND CODE
CODE = "def f(x):\n    return x + 1\n\nprint(f(2))\n"


def show_code():
    print("---- STEP 8: CODE ----")

    gpt2_chunks = re.findall(PATTERN, CODE)
    gpt4_chunks = re.findall(GPT4_PATTERN, CODE)

    print("  gpt2:", gpt2_chunks)
    print("  gpt4:", gpt4_chunks)

    print(
        "  chunks: gpt2", len(gpt2_chunks),
        "| gpt4", len(gpt4_chunks)
    )


# TRAINING TEXT
TRAIN_TEXT = """
def add(a, b):
    return a + b

def sub(a, b):
    return a - b

print(add(10, 20))
print(sub(30, 5))

DON'T stop. Don't stop. We're here, they're here, I'm here, you're here.
The total is 1234567 and the price is 2500 rupees; the code is 98765.
(hello) (world) (hello) (world) the cat sat on the mat. the cat sat on the mat.
"""


TEST_TEXT = """
def mul(a, b):
    return a * b

DON'T stop, (hello) 1234567
"""


# STEP 9: COMPARE OUR OWN TOKENIZERS
def compare_own_tokenizers():
    print("---- STEP 9: MY OWN TOKENIZERS ----")

    # GPT-2 training and encoding
    gpt2_merges = train(TRAIN_TEXT, 60)

    gpt2_ids = encode(TEST_TEXT, gpt2_merges)

    assert decode(gpt2_ids, gpt2_merges) == TEST_TEXT, (
        "GPT-2 round trip failed"
    )

    # GPT-4-pattern training and encoding
    gpt4_merges = train_gpt4(TRAIN_TEXT, 60)

    gpt4_ids = encode_gpt4(TEST_TEXT, gpt4_merges)

    assert decode(gpt4_ids, gpt4_merges) == TEST_TEXT, (
        "GPT-4-pattern round trip failed"
    )

    print(
        "  GPT-2 pattern | merges learned:",
        len(gpt2_merges),
        "| tokens:", len(gpt2_ids)
    )

    print(
        "  GPT-4 pattern | merges learned:",
        len(gpt4_merges),
        "| tokens:", len(gpt4_ids)
    )

    print(
        "  test text:", len(TEST_TEXT.encode("utf-8")),
        "bytes; round trips passed for both"
    )


# STEP 10: REAL TOKENIZER COMPARISON
REAL_TESTS = [
    "the cat sat",
    "DON'T",
    "1234567",
    "ಕನ್ನಡ ಕನ್ನಡ",
    "hello 😀",
    "def f(x):\n    return x + 1\n\nprint(f(2))\n",
]


def compare_real():
    print("---- STEP 10: REAL GPT-2 AND cl100k_base ----")

    try:
        gpt2 = tiktoken.get_encoding("gpt2")
        gpt4 = tiktoken.get_encoding("cl100k_base")

        print(
            "  vocabulary sizes:",
            gpt2.n_vocab, "(gpt2) |",
            gpt4.n_vocab, "(cl100k_base)"
        )

        print(
            "  cl100k_base special tokens:",
            getattr(gpt4, "_special_tokens", "not available")
        )

        real_pattern = getattr(gpt4, "_pat_str", None)

        print(
            "  real pattern matches mine:",
            real_pattern == GPT4_PATTERN
        )

        if real_pattern != GPT4_PATTERN:
            print("  real pattern:", real_pattern)

        for t in REAL_TESTS:
            a = len(gpt2.encode(t))
            b = len(gpt4.encode(t))

            print(
                "  ", repr(t)[:44].ljust(46),
                "gpt2:", str(a).rjust(3),
                "| cl100k_base:", str(b).rjust(3)
            )

    except Exception as error:
        print("  skipped:", type(error).__name__, error)


# MAIN PROGRAM

if __name__ == "__main__":

    print(
        "vocabulary of the real GPT-2:",
        vocab_size(50000),
        "tokens (256 + 50,000 + 1)"
    )

    print("---- STEP 3: GPT-2 CHUNKS ----")

    for t in ["dog. dog! dog?", "Hello world, I'm 25!"]:
        print(" ", repr(t), "->", split_inot_chunk(t))

    check()
    show_limits()

    show_pattern_differents()
    show_number()
    show_code()

    compare_own_tokenizers()
    compare_real()
