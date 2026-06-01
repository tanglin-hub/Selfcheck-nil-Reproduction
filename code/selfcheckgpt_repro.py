import argparse
import json
from pathlib import Path

import torch


README_PASSAGE = (
    "Michael Alan Weiner (born March 31, 1942) is an American radio host. "
    "He is the host of The Savage Nation."
)

README_SENTENCES = [
    "Michael Alan Weiner (born March 31, 1942) is an American radio host.",
    "He is the host of The Savage Nation.",
]

README_SAMPLES = [
    "Michael Alan Weiner (born March 31, 1942) is an American radio host. "
    "He is the host of The Savage Country.",
    "Michael Alan Weiner (born January 13, 1960) is a Canadian radio host. "
    "He works at The New York Times.",
    "Michael Alan Weiner (born March 31, 1942) is an American radio host. "
    "He obtained his PhD from MIT.",
]


def load_local_item(dataset_path: Path, index: int) -> dict:
    with dataset_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data[index]


def run_nli(sentences, sampled_passages):
    from selfcheckgpt.modeling_selfcheck import SelfCheckNLI

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checker = SelfCheckNLI(device=device)
    scores = checker.predict(
        sentences=sentences,
        sampled_passages=sampled_passages,
    )
    return device, scores


def main():
    parser = argparse.ArgumentParser(description="Minimal SelfCheckGPT reproduction runner.")
    parser.add_argument(
        "--dataset-json",
        type=Path,
        default=None,
        help="Optional path to the official dataset.json file.",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Which dataset item to score when --dataset-json is provided.",
    )
    args = parser.parse_args()

    if args.dataset_json is None:
        sentences = README_SENTENCES
        sampled_passages = README_SAMPLES
        title = "README example"
    else:
        item = load_local_item(args.dataset_json, args.index)
        sentences = item["gpt3_sentences"]
        sampled_passages = item["gpt3_text_samples"]
        title = f"dataset item {args.index}"

    device, scores = run_nli(sentences, sampled_passages)
    print(f"Run target: {title}")
    print(f"Device: {device}")
    for idx, (sentence, score) in enumerate(zip(sentences, scores)):
        print(f"[{idx}] score={score:.6f} | {sentence}")


if __name__ == "__main__":
    main()
