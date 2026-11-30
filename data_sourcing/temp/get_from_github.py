from json import load
import string
from urllib.parse import quote
import requests
import pprint
from pydantic import BaseModel
from dotenv import load_dotenv
import os

load_dotenv()


class ReactionDataFile(BaseModel):
    url: str
    path: str


def extract_matching_files(
    owner: str,
    repo: str,
    search_term: str,
    subpath: str = "",
    branch: str = "main",
    token: str | None = None,
) -> dict[str, str]:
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

    breakpoint()

    return extracted_texts


if __name__ == "__main__":
    files = extract_matching_files(
        owner="IAEA-NDS",
        repo="exfortables_py",
        search_term="/g-n/xs",
        branch="main",
        subpath="/g",
        token=os.getenv(
            "GITHUB_PAT"
        ),  # Pass a GitHub PAT for private repos or higher rate limits
    )
    for path, content in files.items():
        print(f"--- {path} ---\n{content[:200]}\n")
