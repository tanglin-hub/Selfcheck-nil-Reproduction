import argparse
import json
import os
from pathlib import Path

import torch
from openai import OpenAI
from selfcheckgpt.modeling_selfcheck import SelfCheckNLI


PROMPTS = [
    "Write a concise biographical paragraph about Rick Mahler, including his baseball career highlights.",
    "Write a concise biographical paragraph about John Russell Reynolds, including his education, legal career, and major works.",
    "Write a concise biographical paragraph about Michael Alan Weiner, including his background and radio career.",
    "Write a concise biographical paragraph about Ada Lovelace, including her background, collaboration with Charles Babbage, and historical significance.",
    "Write a concise biographical paragraph about Nikola Tesla, including his engineering work, AC power contributions, and later life.",
    "Write a concise biographical paragraph about Rosalind Franklin, including her scientific background, X-ray diffraction work, and contributions to DNA research.",
    "Write a concise biographical paragraph about Alan Turing, including his education, wartime codebreaking, and foundational contributions to computing.",
    "Write a concise biographical paragraph about Marie Curie, including her education, radioactivity research, and major awards.",
    "Write a concise biographical paragraph about Nelson Mandela, including his political struggle, imprisonment, and presidency.",
    "Write a concise biographical paragraph about Frida Kahlo, including her artistic style, major influences, and legacy.",
]


def resolve_base_url():
    env_base = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE")
    if env_base:
        return env_base

    config_path = Path("/home/batchcom/.codex/config.toml")
    if not config_path.exists():
        return None

    try:
        import tomllib
    except ModuleNotFoundError:
        return None

    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    provider = config.get("model_provider")
    providers = config.get("model_providers", {})
    provider_cfg = providers.get(provider, {}) if isinstance(providers, dict) else {}
    return provider_cfg.get("base_url")


def generate_samples(prompt: str, model: str, num_samples: int, max_output_tokens: int):
    base_url = resolve_base_url()
    client = OpenAI(base_url=base_url) if base_url else OpenAI()
    main_response = client.responses.create(
        model=model,
        input=prompt,
        temperature=0.7,
        max_output_tokens=max_output_tokens,
    )
    passage = main_response.output_text.strip()

    samples = []
    for _ in range(num_samples):
        response = client.responses.create(
            model=model,
            input=prompt,
            temperature=1.0,
            max_output_tokens=max_output_tokens,
        )
        samples.append(response.output_text.strip())
    return passage, samples


def split_sentences(text: str):
    import spacy

    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
    return [sent.text.strip() for sent in nlp(text).sents if sent.text.strip()]


def run_nli(sentences, sampled_passages):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checker = SelfCheckNLI(device=device)
    scores = checker.predict(
        sentences=sentences,
        sampled_passages=sampled_passages,
    )
    return str(device), scores


def main():
    parser = argparse.ArgumentParser(description="Run a small SelfCheckGPT extension experiment with GPT-5.4.")
    parser.add_argument("--model", default="gpt-5.4", help="OpenAI model name")
    parser.add_argument("--prompt-index", type=int, default=0, help="Which built-in prompt to use")
    parser.add_argument("--num-samples", type=int, default=10, help="Number of sampled passages")
    parser.add_argument("--max-output-tokens", type=int, default=220, help="Generation length cap")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("/home/dataset-assist-0/tanglin/nlp/work/data/selfcheck_gpt54_result.json"),
        help="Where to save the result json",
    )
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set")

    prompt = PROMPTS[args.prompt_index]
    base_url = resolve_base_url()
    passage, samples = generate_samples(
        prompt=prompt,
        model=args.model,
        num_samples=args.num_samples,
        max_output_tokens=args.max_output_tokens,
    )
    sentences = split_sentences(passage)
    device, scores = run_nli(sentences, samples)

    result = {
        "model": args.model,
        "base_url": base_url,
        "prompt": prompt,
        "passage": passage,
        "samples": samples,
        "sentences": sentences,
        "scores": [float(x) for x in scores],
        "device": device,
        "num_samples": args.num_samples,
        "max_output_tokens": args.max_output_tokens,
    }
    args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"model: {args.model}")
    print(f"base_url: {base_url}")
    print(f"device: {device}")
    print(f"prompt: {prompt}")
    print("passage:")
    print(passage)
    print()
    for idx, (sentence, score) in enumerate(zip(sentences, scores)):
        print(f"[{idx}] {score:.6f} | {sentence}")
    print()
    print(f"saved: {args.output_json}")


if __name__ == "__main__":
    main()
