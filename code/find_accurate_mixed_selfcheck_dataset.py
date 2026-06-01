from datasets import load_dataset

ds = load_dataset('potsawee/wiki_bio_gpt3_hallucination', split='evaluation')
for idx, item in enumerate(ds):
    labels = item['annotation']
    uniq = sorted(set(labels))
    if 'accurate' in uniq and len(uniq) > 1:
        print('index', idx)
        print('labels', uniq)
        print('counts', {x: labels.count(x) for x in uniq})
        print('sentences', len(item['gpt3_sentences']))
        break
