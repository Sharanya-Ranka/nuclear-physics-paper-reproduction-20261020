import pandas as pd
from plotly import graph_objects as go
import os

# data_filepath = "data_processed/exfor_data_processed.csv"
data_filepath = "data_sourcing/data_processed/exfor_data_processed_v3.csv"
plots_folderpath = "data_sourcing/plots/exfor_v3"
A = 208
Z = 82


def main():
    df = pd.read_csv(data_filepath)
    df_filtered = df[(df["TargetA"] == A) & (df["TargetZ"] == Z)]
    print(df_filtered)

    # breakpoint()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_filtered["('Energy', 'MeV')"].astype(float),
            y=df_filtered["('Data', 'barns')"].astype(float),
            mode="markers",
            name=f"A={A}, Z={Z}",
        )
    )
    fig.update_layout(
        title=f"Exfor Data for A={A}, Z={Z}",
        xaxis_title="Energy",
        yaxis_title="Cross Section",
    )
    fig.write_html(f"{plots_folderpath}/exfor_data_A{A}_Z{Z}.html")


if __name__ == "__main__":
    os.makedirs(plots_folderpath, exist_ok=True)
    main()
