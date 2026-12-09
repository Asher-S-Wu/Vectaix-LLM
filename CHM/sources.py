"""Download pinned source snapshots. Evaluation files live in a separate directory."""
import argparse
import concurrent.futures
import hashlib
from pathlib import Path

import requests

CACHE = Path(".cache")
CHEM = "6e1d25748952393f44e35b8e85bbe567246a6430"
MMLU = "c30699e8356da336a370243923dbaf21066bb9fe"
FORUM = "c7bda74048748f55749cd663c3d8d1025a841fd9"
COSMO = "3ba9d605774198c5868892d7a8deda78031a781f"
WIKI = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
SUBJECTS = ["analytical_chemistry", "chemical_preference", "general_chemistry",
            "inorganic_chemistry", "materials_science", "organic_chemistry",
            "physical_chemistry", "technical_chemistry", "toxicity_and_safety"]
SCHOOL = ["college_chemistry", "high_school_chemistry"]
FORUMS = ["chemistry", "materials", "physics", "mattermodeling"]


def hf(repo, revision, filename):
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"


def download(item):
    name, url = item
    path = CACHE / name
    if path.exists():
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with requests.get(url, stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        temp = path.with_suffix(".part")
        with temp.open("wb") as stream:
            for chunk in response.iter_content(2**20):
                stream.write(chunk)
        if "Content-Length" in response.headers and "Content-Encoding" not in response.headers:
            assert temp.stat().st_size == int(response.headers["Content-Length"])
        temp.replace(path)
    print(name, path.stat().st_size, flush=True)


def files(group, shards):
    if group == "qm9":
        yield "qm9/uncharacterized.txt", "https://ndownloader.figshare.com/files/3195404"
        yield "qm9/molecules.tar.bz2", "https://ndownloader.figshare.com/files/3195389"
    if group == "eval":
        for split in ["train", "validation", "test"]:
            yield f"eval/arc_{split}.parquet", hf("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", f"ARC-Challenge/{split}-00000-of-00001.parquet")
        for subject in SUBJECTS:
            yield "eval/cb_" + subject + ".parquet", hf("jablonkagroup/ChemBench", CHEM, subject + "/train-00000-of-00001.parquet")
        for subject in SCHOOL:
            for split in ["dev", "validation", "test"]:
                yield f"eval/mmlu_{subject}_{split}.parquet", hf("cais/mmlu", MMLU, f"{subject}/{split}-00000-of-00001.parquet")
    if group == "forum":
        # The snapshot names the materials modelling community "materials".
        names = requests.get("https://huggingface.co/api/datasets/HuggingFaceH4/stack-exchange-preferences/revision/" + FORUM, timeout=30).json()["siblings"]
        for item in names:
            name = item["rfilename"]
            for forum in FORUMS:
                if name.startswith(f"data/{forum}.stackexchange.com/") and name.endswith(".parquet"):
                    yield "forum/" + forum + "_" + name.split("/")[-1], hf("HuggingFaceH4/stack-exchange-preferences", FORUM, name)
    if group == "cosmo":
        for index in range(shards):
            filename = f"train-{index:05d}-of-00104.parquet"
            yield "cosmo/" + filename, hf("HuggingFaceTB/smollm-corpus", COSMO, "cosmopedia-v2/" + filename)
    if group == "wiki":
        for index in range(shards):
            filename = f"train-{index:05d}-of-00041.parquet"
            yield "wiki/" + filename, hf("wikimedia/wikipedia", WIKI, "20231101.en/" + filename)
    if group == "wiki-zh":
        for index in range(shards):
            filename = f"train-{index:05d}-of-00006.parquet"
            yield "wiki-zh/" + filename, hf("wikimedia/wikipedia", WIKI, "20231101.zh/" + filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["eval", "forum", "cosmo", "wiki", "wiki-zh", "qm9"])
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(download, files(args.group, args.shards)))
    if args.group == "qm9":
        checksums = {"uncharacterized.txt":"a361887bacb427b8a0ce7903d92a53b4",
                     "molecules.tar.bz2":"ad1ebd51ee7f5b3a6e32e974e5d54012"}
        for name, expected in checksums.items():
            with (CACHE / "qm9" / name).open("rb") as stream:
                if hashlib.file_digest(stream, "md5").hexdigest() != expected:
                    raise ValueError(f"Figshare digest mismatch: {name}")
