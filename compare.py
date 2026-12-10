import tiktoken


enc = tiktoken.get_encoding("cl100k_base")      # the GPT-4 tokenizer

for t in ["the cat sat", "ಕನ್ನಡ ಕನ್ನಡ", "தமிழ்", "hello 😀"]:
    ids = enc.encode(t)
    print(repr(t), "chars:", len(t), "bytes:", len(t.encode("utf-8")), "tokens:", len(ids))
    print("   pieces:", [enc.decode_single_token_bytes(i) for i in ids])
