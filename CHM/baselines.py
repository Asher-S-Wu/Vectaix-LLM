"""Acquire the exact reference base models used for the local comparison."""
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import requests
from sources import CACHE, download

MODELS = {
    "HuggingFaceTB/SmolLM2-135M": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    "Qwen/Qwen2.5-0.5B": "060db6499f32faf8b98477b0a26969ef7d8b9987",
    "Qwen/Qwen3-0.6B-Base": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
    "EleutherAI/pythia-1b": "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2",
    "facebook/galactica-1.3b": "f711c69357d598defb703ddce93c5d7f7bc6e6da",
    "AI4Chem/CHEMLLM-2b-1_5": "215c0dbc89417a06bbc3bae43a3ad61e58f0a56e",
}


def tokenizer_path(model):
    if model.name=="galactica-1.3b":
        return CACHE/"evaluation-tokenizers"/model.name
    return model


def prepare_galactica_tokenizer():
    """Bind the published OPT BOS, EOS and padding IDs to the released tokenizer vocabulary."""
    source=CACHE/"baselines/galactica-1.3b"
    out=tokenizer_path(source)
    out.mkdir(parents=True,exist_ok=True)
    config=json.loads((source/"config.json").read_text())
    vocabulary=json.loads((source/"tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    special={"bos_token":"<s>","eos_token":"</s>","pad_token":"<pad>"}
    for key,token in special.items():
        if vocabulary[token]!=config[key+"_id"]:
            raise ValueError("Galactica special tokens differ from its published model configuration")
    tok_config=json.loads((source/"tokenizer_config.json").read_text())
    shutil.copyfile(source/"tokenizer.json",out/"tokenizer.json")
    (out/"special_tokens_map.json").write_text(json.dumps(special),encoding="utf-8")
    (out/"tokenizer_config.json").write_text(json.dumps({**tok_config,**special}),encoding="utf-8")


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
    prepare_galactica_tokenizer()
