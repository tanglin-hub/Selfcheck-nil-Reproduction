import json
import time
import torch
from datasets import load_dataset
from sklearn.metrics import average_precision_score
from selfcheckgpt.modeling_selfcheck import SelfCheckNLI

LABEL_MAP = {
    'accurate': 0,
    'minor_inaccurate': 1,
    'major_inaccurate': 1,
}

t0 = time.time()
torch.manual_seed(42)
ds = load_dataset('potsawee/wiki_bio_gpt3_hallucination', split='evaluation')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
checker = SelfCheckNLI(device=device)

y_true = []
y_score = []
for idx, item in enumerate(ds):
    scores = checker.predict(
        sentences=item['gpt3_sentences'],
        sampled_passages=item['gpt3_text_samples'],
    )
    for label, score in zip(item['annotation'], scores):
        y_true.append(LABEL_MAP[label])
        y_score.append(float(score))
    if (idx + 1) % 20 == 0:
        print(f'processed {idx+1}/{len(ds)} passages')

ap = average_precision_score(y_true, y_score)
print('sentence_count', len(y_true))
print('average_precision_nonfactual', round(float(ap), 6))
print('elapsed_sec', round(time.time() - t0, 2))
with open('/home/dataset-assist-0/tanglin/nlp/work/data/selfcheck_nli_sentence_ap.json', 'w') as f:
    json.dump({'sentence_count': len(y_true), 'average_precision_nonfactual': float(ap), 'elapsed_sec': time.time()-t0}, f)
