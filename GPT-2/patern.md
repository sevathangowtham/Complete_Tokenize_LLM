part	catches
's 't 're 've 'm 'll 'd	 English contractions, as their own chunks
?\p{L}+	optional         space + letters
?\p{N}+	optional         space + digits
?[^\s\p{L}\p{N}]+	     optional space + punctuation or symbols
\s+(?!\S) and \s+	     leftover whitespace