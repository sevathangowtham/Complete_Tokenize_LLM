## work folow.

          Text -> Tokens -> IDs -> Embeddings -> LLM -> probabilities over all tokens
                                                     |
                                              pick next token
                                                     |
                                   (add it to the input, repeat the loop)
                                                     |
                                      IDs -> Tokens -> Text (decoding)

# each sentence of explanation

````text```` = is a whole sentence that getting from user or book , pargraph so on.

```Token``` = break the sentence into token ```example``` I LOVE INDIA can break into 3 token .

```Ids``` = conver the token into base id so computer can understand. and big word can be breack into base id any of the meaning can't be miss.

```LLM``` = preadict the word or base id can get next. which mean new id.

```Next id``` = who's going to win like that the winner can get the new id.

```token``` = again come to the same token's

```text```  = come back the whole text. 

 


