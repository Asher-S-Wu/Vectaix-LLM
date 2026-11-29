"""Acquire the exact reference base models used for the local comparison."""
from concurrent.futures import ThreadPoolExecutor
import requests
from sources import download

MODELS = {
    "HuggingFaceTB/SmolLM2-135M": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    "Qwen/Qwen2.5-0.5B": "060db6499f32faf8b98477b0a26969ef7d8b9987",
    "EleutherAI/pythia-1b": "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2",
    "facebook/galactica-1.3b": "f711c69357d598defb703ddce93c5d7f7bc6e6da",
    "AI4Chem/CHEMLLM-2b-1_5": "215c0dbc89417a06bbc3bae43a3ad61e58f0a56e",
}


def artifacts():
    text_files = {"config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                  "generation_config.json", "merges.txt", "vocab.json", "model.safetensors.index.json"}
    for repo, rev in MODELS.items():
        response = requests.get(f"https://huggingface.co/api/models/{repo}/revision/{rev}", timeout=30)
        response.raise_for_status()
        for item in response.json()["siblings"]:
            name = item["rfilename"]
            weight_bin=repo=="facebook/galactica-1.3b" and name=="pytorch_model.bin"
            vendor_file=repo=="AI4Chem/CHEMLLM-2b-1_5" and (name.endswith(".py") or name=="tokenizer.model")
            if "/" not in name and (name in text_files or name.endswith(".safetensors") or weight_bin or vendor_file):
                yield f"baselines/{repo.split('/')[1]}/{name}", f"https://huggingface.co/{repo}/resolve/{rev}/{name}"


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(download, artifacts()))
