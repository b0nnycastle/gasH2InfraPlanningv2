import pandas as pd

def balanced_knn_prune(pipe_df: pd.DataFrame, nodes_df: pd.DataFrame, ports_df: pd.DataFrame,
                        max_dist_km: float, k_out: int, k_in: int, rng_seed: int=42) -> pd.DataFrame:
    """
    Directional KNN prune with port reachability:
    - keep up to k_out shortest arcs from each origin within max_dist
    - ensure each port has up to k_in inbound arcs within max_dist
    """
    df = pipe_df[pipe_df['Length_km']<=max_dist_km].copy()
    if df.empty:
        return df

    # Keep up to k_out by origin
    df = (df.sort_values(['From','Length_km'])
            .groupby('From', as_index=False)
            .head(k_out))

    # Ensure inbound to each port
    port_ids = set(ports_df['NodeID'].tolist())
    need = (pipe_df[(pipe_df['To'].isin(port_ids)) & (pipe_df['Length_km']<=max_dist_km)]
            .sort_values(['To','Length_km'])
            .groupby('To', as_index=False)
            .head(k_in))

    pruned = pd.concat([df, need], ignore_index=True).drop_duplicates().reset_index(drop=True)
    return pruned
