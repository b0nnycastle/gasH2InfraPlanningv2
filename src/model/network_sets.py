# src/model/network_sets.py
from dataclasses import dataclass, field
from typing import Dict, List, Iterable, Optional, Tuple
import pandas as pd

@dataclass
class Ctx:
    # Canonical (v4 style)
    h2_out: Dict[int, List[int]]
    h2_in:  Dict[int, List[int]]
    ch4_out: Dict[int, List[int]]
    ch4_in:  Dict[int, List[int]]
    bonny_id: int

    # Back-compat (v2 style) – aliased in __post_init__
    h2_pipes_out: Dict[int, List[int]] = field(init=False)
    h2_pipes_in:  Dict[int, List[int]] = field(init=False)
    ch4_pipes_out: Dict[int, List[int]] = field(init=False)
    ch4_pipes_in:  Dict[int, List[int]] = field(init=False)

    # Extras some constraints/economics expect
    incident_h2: Dict[int, List[int]] = field(default_factory=dict)
    H2_ARCS_INTO_PORT: Dict[int, List[int]] = field(default_factory=dict)

    def __post_init__(self):
        # Populate v2 aliases
        self.h2_pipes_out = self.h2_out
        self.h2_pipes_in  = self.h2_in
        self.ch4_pipes_out = self.ch4_out
        self.ch4_pipes_in  = self.ch4_in


def _make_directional_maps(df: pd.DataFrame) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    """
    Return (out_map, in_map) with keys = node IDs and values = list of pipe indices.
    Assumes df has columns ['From','To'] and we reset index → pipe_index == row index (0..n-1).
    """
    cad = df.reset_index(drop=True).copy()
    cad['From'] = cad['From'].astype(int)
    cad['To']   = cad['To'].astype(int)
    cad['pipe_index'] = cad.index.astype(int)

    # Group by endpoints but store the row indices (pipe_index) as arc IDs
    g_out = cad.groupby('From')['pipe_index'].apply(list).to_dict()
    g_in  = cad.groupby('To'  )['pipe_index'].apply(list).to_dict()

    out_map = {int(k): [int(x) for x in v] for k, v in g_out.items()}
    in_map  = {int(k): [int(x) for x in v] for k, v in g_in.items()}
    return out_map, in_map


def build_context(
    cand_h2: pd.DataFrame,
    cand_ch4: pd.DataFrame,
    bonny_id: int,
    sites: Optional[Iterable[int]] = None,
    ports: Optional[Iterable[int]] = None
) -> Ctx:
    """
    Unified context builder (replaces old build_network_maps; also used directly in v4).
    Creates both v4 names (h2_in/out, ch4_in/out) and v2 aliases (h2_pipes_in/out,...),
    computes incident_h2 and H2_ARCS_INTO_PORT, and preserves pipe indexing 0..n-1.
    """
    # Normalize indices
    cand_h2 = cand_h2.reset_index(drop=True).copy()
    cand_ch4 = cand_ch4.reset_index(drop=True).copy()

    h2_out, h2_in = _make_directional_maps(cand_h2)
    ch4_out, ch4_in = _make_directional_maps(cand_ch4)

    # Default sites/ports if not provided
    if sites is None:
        sites = set(pd.unique(pd.concat([cand_h2['From'], cand_h2['To']])).astype(int))
    else:
        sites = set(int(s) for s in sites)

    if ports is None:
        ports = set(cand_h2['To'].astype(int).unique())
    else:
        ports = set(int(p) for p in ports)

    # Incident H2 arcs per site
    incident = {}
    for i in sites:
        incident[int(i)] = list(set(h2_in.get(int(i), [])) | set(h2_out.get(int(i), [])))

    # Arcs into each port
    arcs_into_port = {int(j): h2_in.get(int(j), []) for j in ports}

    ctx = Ctx(h2_out=h2_out, h2_in=h2_in, ch4_out=ch4_out, ch4_in=ch4_in, bonny_id=int(bonny_id))
    ctx.incident_h2 = incident
    ctx.H2_ARCS_INTO_PORT = arcs_into_port
    return ctx


def build_network_maps(data, cand_h2: pd.DataFrame, cand_ch4: pd.DataFrame) -> Ctx:
    """
    Back-compat wrapper so existing builders call sites remain unchanged.
    Determines bonny_id from data.ports_df, then delegates to build_context(...).
    """
    ports = data.ports_df.copy()
    # Robust Bonny detection (fallback to first port if not found)
    name_col = 'Catalog ID' if 'Catalog ID' in ports.columns else 'Name' if 'Name' in ports.columns else None
    if name_col is not None:
        mask = ports[name_col].astype(str).str.contains('bonny', case=False, na=False)
        bonny_id = int(ports.loc[mask, 'NodeID'].iloc[0]) if mask.any() else int(ports['NodeID'].iloc[0])
    else:
        bonny_id = int(ports['NodeID'].iloc[0])

    sites_list = data.sites_df['NodeID'].astype(int).tolist()
    ports_list = data.ports_df['NodeID'].astype(int).tolist()

    return build_context(
        cand_h2=cand_h2,
        cand_ch4=cand_ch4,
        bonny_id=bonny_id,
        sites=sites_list,
        ports=ports_list
    )
