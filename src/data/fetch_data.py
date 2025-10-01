import pandas as pd
import os

def load_wide_state_zhvi(path: str) -> pd.DataFrame:
    """
    Load Zillow Home Value Index (ZHVI) state-level data in wide format,
    clean it, and reshape to long format.
    """
    df = pd.read_csv(path)
    df = df.rename(columns={df.columns[0]: "date"})

    # Convert date column
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Melt wide format (states as columns) into long format
    df_long = df.melt(id_vars=["date"], var_name="state", value_name="zhvi")

    # Clean values (convert ###, nulls, etc. into NaN)
    df_long["zhvi"] = pd.to_numeric(df_long["zhvi"], errors="coerce")

    # Sort by state + date
    df_long = df_long.sort_values(by=["state", "date"])

    # Forward + backward fill missing values by state
    df_long["zhvi"] = df_long.groupby("state")["zhvi"].transform(lambda s: s.ffill().bfill())

    return df_long


if __name__ == "__main__":
    data_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", "ZHVI.csv")
    )
    df_long = load_wide_state_zhvi(data_path)

    processed_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "zhvi_long.parquet")
    )
    df_long.to_parquet(processed_path, index=False)
    print(f"Processed data saved to {processed_path}")
