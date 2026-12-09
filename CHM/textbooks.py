"""Fetch the text modules, leaving figures out of this text-only run."""
from concurrent.futures import ThreadPoolExecutor
import requests
from sources import download

BOOKS = {
    "osbooks-chemistry-bundle": "78b742a7fed1379705c5d882cee1ebfab7f58dc9",
    "osbooks-organic-chemistry": "72cb625c8ffd62c4eecf04fbe2389ae4e8db2f14",
}


def modules():
    for repo, rev in BOOKS.items():
        url = f"https://api.github.com/repos/openstax/{repo}/git/trees/{rev}"
        response = requests.get(url, params={"recursive": 1}, timeout=30)
        response.raise_for_status()
        for node in response.json()["tree"]:
            path = node["path"]
            if path.endswith("/index.cnxml") or path == "LICENSE":
                yield f"books/{repo}/{path}", f"https://raw.githubusercontent.com/openstax/{repo}/{rev}/{path}"


if __name__ == "__main__":
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(download, modules()))
