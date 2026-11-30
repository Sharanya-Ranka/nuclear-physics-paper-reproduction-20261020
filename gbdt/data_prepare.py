import pandas as pd
import os

PREDICTED_EXFOR_DATA_FILEPATH = "pinn/data/predictions_quick.csv"
AME2020_MASS_DATA_FILEPATH = "data_sourcing/data_processed/ame2020_mass_features.csv"
RIPL_GDR_DATA_FILEPATH = "data_sourcing/data_processed/ripl3_gdr_exp.csv"
OUTPUT_FILEPATH = "gbdt/data/prepared_data.csv"


def main():
    # has columns TargetA,TargetZ,Element,Energy (MeV),CrossSection (mb)
    exfor_df = pd.read_csv(PREDICTED_EXFOR_DATA_FILEPATH)
    ame2020_mass_df = pd.read_csv(AME2020_MASS_DATA_FILEPATH)
    ripl_gdr_df = pd.read_csv(RIPL_GDR_DATA_FILEPATH)
    exfor_df.rename(columns={"TargetA": "A", "TargetZ": "Z"}, inplace=True)

    df_merged = exfor_df.merge(
        ame2020_mass_df, on=["A", "Z", "Element"], how="left"
    ).merge(ripl_gdr_df, on=["A", "Z"], how="left")
    required_columns = [
        "A",
        "Z",
        "Energy (MeV)",
        "CrossSection (mb)",
        "Element",
        "Sn",
        "Sp",
        "S2n",
        "S2p",
        "BEA",
        "E1",
        "CS1",
        "W1",
    ]
    breakpoint()
    df_merged = df_merged.drop_duplicates(
        subset=["A", "Z", "Energy (MeV)", "CrossSection (mb)"]
    )[required_columns]
    df_merged.rename(columns={"A": "TargetA", "Z": "TargetZ"}, inplace=True)

    # breakpoint()
    dirpath = os.path.dirname(OUTPUT_FILEPATH)
    os.makedirs(dirpath, exist_ok=True)
    df_merged.to_csv(OUTPUT_FILEPATH, index=False)


if __name__ == "__main__":
    main()
