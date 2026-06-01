import torch
from datasets import load_dataset
from selfcheckgpt.modeling_selfcheck import SelfCheckNLI

torch.manual_seed(42)
print('loading dataset...')
ds = load_dataset('potsawee/wiki_bio_gpt3_hallucination', split='evaluation')
print(ds)
item = ds[0]
print('sentences:', len(item['gpt3_sentences']))
print('samples:', len(item['gpt3_text_samples']))
print('annotation:', item['annotation'])

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
checker = SelfCheckNLI(device=device)
scores = checker.predict(
    sentences=item['gpt3_sentences'],
    sampled_passages=item['gpt3_text_samples'],
)
print('scores:', [round(float(x), 6) for x in scores])
for i, (sent, score) in enumerate(zip(item['gpt3_sentences'], scores)):
    print(f'[{i}] {score:.6f} | {sent}')
