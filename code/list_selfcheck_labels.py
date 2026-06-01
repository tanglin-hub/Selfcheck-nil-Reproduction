from collections import Counter
from datasets import load_dataset

ds = load_dataset('potsawee/wiki_bio_gpt3_hallucination', split='evaluation')
c = Counter()
for item in ds:
    c.update(item['annotation'])
print(c)
