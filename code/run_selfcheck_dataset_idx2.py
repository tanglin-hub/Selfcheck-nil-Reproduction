import torch
from datasets import load_dataset
from selfcheckgpt.modeling_selfcheck import SelfCheckNLI

torch.manual_seed(42)
ds = load_dataset('potsawee/wiki_bio_gpt3_hallucination', split='evaluation')
item = ds[2]
print('annotation:', item['annotation'])

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
checker = SelfCheckNLI(device=device)
scores = checker.predict(
    sentences=item['gpt3_sentences'],
    sampled_passages=item['gpt3_text_samples'],
)
for i, (label, sent, score) in enumerate(zip(item['annotation'], item['gpt3_sentences'], scores)):
    print(f'[{i}] {label:16s} {score:.6f} | {sent}')
