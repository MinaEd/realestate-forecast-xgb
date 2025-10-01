import pandas as pd
import os

def make_features(df, lags=[1, 3, 6, 12]):
    df = df.copy()
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter

    # Encode state as categorical
    df['state_id'] = df['state'].astype('category').cat.codes

    # Create lag features
    for lag in lags:
        df[f'zhvi_lag_{lag}'] = df.groupby('state')['zhvi'].shift(lag)

    # Drop NA after lags
    df = df.dropna().reset_index(drop=True)
    return df

if __name__ == "__main__":
    # Load preprocessed long data
    long_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "zhvi_long.parquet")
    )
    df_long = pd.read_parquet(long_path)

    df_feat = make_features(df_long)

    feat_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "zhvi_features.parquet")
    )
    df_feat.to_parquet(feat_path, index=False)
    print(f"Feature-engineered data saved to {feat_path}")