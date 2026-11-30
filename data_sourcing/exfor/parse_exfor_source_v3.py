import pandas as pd
import json
import io


def parse_one_file(file_contents: str) -> pd.DataFrame:
    metadata: dict[str, dict[str, str]] = {}
    current_section = "root"

    for line in file_contents.splitlines():
        stripped = line.strip()
        if not stripped.startswith("#"):
            continue

        content = stripped.lstrip("#").strip()
        if not content or content.startswith("E_in_lab"):
            continue

        # Detect section headers like "# Target:" or "# Residual:"
        if content.endswith(":") and ":" not in content[:-1]:
            current_section = content[:-1].strip()
            metadata.setdefault(current_section, {})
        elif ":" in content:
            key, val = content.split(":", 1)
            metadata.setdefault(current_section, {})[key.strip()] = val.strip()

    # Assert this file is a (G,N) cross-section dataset
    header_info = metadata.get("Header", {})
    reaction_info = metadata.get("Reaction", {})
    bib_info = metadata.get("EXFOR BIB", {})

    process = reaction_info.get("Process", "")
    title = header_info.get("Title", "")
    reaction_code = bib_info.get("Reaction code", "")

    assert process == "G,N", f"Expected reaction process 'G,N', got '{process}'"
    assert (
        "Cross section" in title or ",SIG" in reaction_code
    ), f"Expected cross-section data, got title='{title}', code='{reaction_code}'"

    # Extract Target and Residual (Daughter) nuclide properties
    target_info = metadata["Target"]
    if target_info.get("A", "0") == "0":
        print(f"Encountered invalid target, skipping. {target_info}")
        return pd.DataFrame()

    residual_info = metadata["Residual"]

    target_a = int(target_info["A"])
    target_z = int(target_info["Z"])
    target_sym = target_info["Nuclide"].split("-")[1]  # e.g., "47-AG-107" -> "AG"

    try:
        daughter_a = int(residual_info["A"])
        daughter_z = int(residual_info["Z"])
        daughter_sym = residual_info["Nuclide"].split("-")[
            1
        ]  # e.g., "47-AG-106-G" -> "AG"
    except Exception as e:
        breakpoint()

    # Parse numeric data block (ignores all '#' comment lines)
    raw_df = pd.read_csv(
        io.StringIO(file_contents),
        sep=r"\s+",
        comment="#",
        names=["E_in_lab", "dE_in_lab", "data", "ddata"],
    )

    # Assemble DataFrame matching the target CSV schema and column order
    df = pd.DataFrame(
        {
            "TargetA": target_a,
            "TargetZ": target_z,
            "Target": target_sym,
            "DaughterA": daughter_a,
            "DaughterZ": daughter_z,
            "Daughter": daughter_sym,
            ("Energy", "MeV"): raw_df["E_in_lab"].astype(float),
            ("Data", "barns"): raw_df["data"].astype(float),
            ("d(Data)", "barns"): raw_df["ddata"].astype(float),
            ("d(Energy)", "MeV"): raw_df["dE_in_lab"].astype(float),
        }
    )

    return df


def save_consolidated_data(dfs):
    mega_df = pd.concat(dfs)
    mega_df.to_csv("data_sourcing/data_processed/exfor_data_processed_v3.csv")


if __name__ == "__main__":
    with open("data_sourcing/data/exfortables_content.json", "r") as fp:
        exfor_data = json.load(fp)
    # breakpoint()
    dfs = [parse_one_file(ed["content"]) for ed in exfor_data]
    save_consolidated_data(dfs)
