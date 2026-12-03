from datasets import load_dataset
import json
import os

ds = load_dataset("sh0416/ag_news", split = 'train')
ds = ds.shuffle(seed = 0)

label_count = {
    1: 0,
    2: 0,
    3: 0,
    4: 0
}
samples = []
for doc in ds:
    label = doc['label']
    if len(samples) == 30000:
        break
    if label_count[label] == 7500:
        continue
    else:
        label_count[label] += 1
        samples.append(doc)

with open('dataset/AG_news/corpus.jsonl', mode = 'w') as corpus:
    for doc in samples:
        doc_text = json.dumps(doc)
        corpus.write(doc_text + '\n')

