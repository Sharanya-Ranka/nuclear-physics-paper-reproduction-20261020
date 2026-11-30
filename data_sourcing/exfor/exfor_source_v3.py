import base64
from json import load
import json
import string
from typing import Optional
from urllib.parse import quote
import requests
import pprint
from pydantic import BaseModel
from dotenv import load_dotenv
import os
import time
import asyncio
import httpx

load_dotenv()


class ReactionDataFile(BaseModel):
    url: str
    path: str
    content: Optional[str] = None


def extract_matching_files(
    owner: str,
    repo: str,
    search_term: str,
    subpath: str = "",
    branch: str = "main",
    token: str | None = None,
) -> list:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    # 1. Build target ref: "branch:subpath" if subpath is given, else "branch"
    clean_subpath = subpath.strip("/")
    tree_ref = f"{branch}:{clean_subpath}" if clean_subpath else branch
    encoded_ref = quote(tree_ref, safe="")

    tree_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{encoded_ref}?recursive=1"
    tree_res = requests.get(tree_url, headers=headers, timeout=15)
    tree_res.raise_for_status()
    tree_data = tree_res.json()

    if tree_data.get("truncated"):
        print("Warning: Subtree was truncated due to GitHub API size limits.")

    # 2. Filter blobs and fetch raw text
    raw_headers = {**headers, "Accept": "application/vnd.github.raw+json"}
    extracted_texts: dict[str, str] = {}
    relevant_urls = []
    # breakpoint()
    for item in tree_data.get("tree", []):
        if item.get("type") != "blob":
            continue

        # Reconstruct full repo path since subtree paths are relative to subpath
        full_path = f"{clean_subpath}/{item['path']}" if clean_subpath else item["path"]

        if search_term.lower() in full_path.lower():
            relevant_urls.append(ReactionDataFile(url=item["url"], path=full_path))
            # blob_res = requests.get(item["url"], headers=raw_headers, timeout=15)
            # blob_res.raise_for_status()
            # extracted_texts[full_path] = blob_res.text

    with open("data_sourcing/data/exfortables_urls.json", "w") as fp:
        json.dump([rd.model_dump() for rd in relevant_urls], fp, indent=2)

    # breakpoint()

    return relevant_urls


async def fetch_rdf(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    rdf: dict | ReactionDataFile,
    index: int,
    total: int,
) -> ReactionDataFile:
    new_rdf = rdf if isinstance(rdf, ReactionDataFile) else ReactionDataFile(**rdf)

    if not new_rdf.content:
        async with semaphore:  # Ensures at most 10 concurrent requests
            print(f"Fetching data file {index + 1} of {total}")
            try:
                blob_res = await client.get(new_rdf.url, timeout=15.0)
                blob_res.raise_for_status()
                blob_bytes = base64.b64decode(json.loads(blob_res.text)["content"])
                text = blob_bytes.decode("utf-8")
                new_rdf.content = text

                # Optional: non-blocking delay inside the semaphore to respect GitHub rate limits
                # await asyncio.sleep(1)
            except Exception as e:
                print(f"An error occurred on file {index + 1} ({new_rdf.url}): {e}")

    return new_rdf


async def save_content(rdfs: list[dict | ReactionDataFile], token: str | None = None):
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    semaphore = asyncio.Semaphore(2)
    total = len(rdfs)

    async with httpx.AsyncClient(headers=headers) as client:
        tasks = [
            fetch_rdf(client, semaphore, rdf, i, total) for i, rdf in enumerate(rdfs)
        ]
        # Runs all tasks concurrently (max 10 active requests) and preserves order
        new_rdfs = await asyncio.gather(*tasks)

    with open("data_sourcing/data/exfortables_content.json", "w") as fp:
        json.dump([rd.model_dump() for rd in new_rdfs], fp, indent=2)


if __name__ == "__main__":
    with open("data_sourcing/data/exfortables_urls.json", "r") as fp:
        rdfs = json.load(fp)

    asyncio.run(save_content(rdfs=rdfs, token=os.getenv("GITHUB_PAT")))


# if __name__ == "__main__":
#     # files = extract_matching_files(
#     #     owner="IAEA-NDS",
#     #     repo="exfortables_py",
#     #     search_term="/g-n/xs",
#     #     branch="main",
#     #     subpath="/g",
#     #     token=os.getenv(
#     #         "GITHUB_PAT"
#     #     ),  # Pass a GitHub PAT for private repos or higher rate limits
#     # )
#     # for path, content in files.items():
#     #     print(f"--- {path} ---\n{content[:200]}\n")

#     with open("data_sourcing/data/exfortables_urls.json", "r") as fp:
#         rdfs = json.load(fp)

#     save_content(rdfs=rdfs, token=os.getenv("GITHUB_PAT"))
