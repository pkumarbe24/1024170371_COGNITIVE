import string, numpy as np
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
sw = set(stopwords.words(‘english’))
reviews = [“The product quality is excellent!”, “The delivery service is very slow.”,
           “The product is good and useful.”, “The customer support is extremely helpful!”]

clean = [r.lower().translate(str.maketrans(‘’, ‘’, string.punctuation)) for r in reviews]  # a
f = lambda s: [w for w in word_tokenize(s) if w not in sw]
print(f(clean[0]))                      # b
toks = [f(c) for c in clean]            # c
n = np.array([len(t) for t in toks])    # d
print(n, n.mean(), reviews[n.argmax()]) # e