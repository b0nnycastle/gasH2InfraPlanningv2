import pandas as pd
import numpy as np
from collections import defaultdict
from math import radians, sin, cos, asin, sqrt

def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = radians(lat2 - lat1); dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dlon/2)**2
    return 2*R*asin(sqrt(a))

class BalancedKNNGreedy:
    """Balanced kNN with port reachability seeding and optional edge synthesis."""

    def __init__(self, max_dist=650, k_out=25, k_in=25, ports=None, sites=None,
                 ensure_port_reachability=True, k_site2port=1, k_port2site=25,
                 node_coords=None, synthesize_missing_edges=True, rng_seed=0):
        self.max_dist = max_dist
        self.k_out = k_out
        self.k_in = k_in
        self.ports = set(ports) if ports is not None else set()
        self.sites = set(sites) if sites is not None else set()
        self.ensure_port_reachability = ensure_port_reachability
        self.k_site2port = k_site2port
        self.k_port2site = k_port2site
        self.node_coords = node_coords or {}
        self.synthesize_missing_edges = synthesize_missing_edges
        self.rng_seed = rng_seed

    def _add_or_shorten(self, df, rows):
        if not rows:
            return df
        add = pd.DataFrame(rows, columns=['From','To','Length_km'])
        df2 = pd.concat([df[['From','To','Length_km']], add], ignore_index=True)
        df2.sort_values(['From','To','Length_km'], inplace=True, kind='mergesort')
        df2 = df2.drop_duplicates(subset=['From','To'], keep='first').reset_index(drop=True)
        return df2

    def _seed_port_reachability(self, df):
        if not self.ensure_port_reachability or not self.ports:
            return df
        rows_to_add = []
        # Site -> nearest ports
        for s in (self.sites or set(df['From'].astype(int)) - self.ports):
            if s not in self.node_coords:
                continue
            lat_s, lon_s = self.node_coords[s]
            dists = []
            for j in self.ports:
                if j not in self.node_coords:
                    continue
                ds = _haversine_km(lat_s, lon_s, *self.node_coords[j])
                if ds <= self.max_dist:
                    dists.append((j, ds))
            if dists:
                dists.sort(key=lambda x: x[1])
                for j, ds in dists[:self.k_site2port]:
                    rows_to_add.append([int(s), int(j), float(ds)])
        # Port <- nearest sites
        for j in self.ports:
            if j not in self.node_coords:
                continue
            lat_j, lon_j = self.node_coords[j]
            dists = []
            for s in (self.sites or set(df['From'].astype(int)) - self.ports):
                if s not in self.node_coords:
                    continue
                ds = _haversine_km(*self.node_coords[s], lat_j, lon_j)
                if ds <= self.max_dist:
                    dists.append((s, ds))
            if dists:
                dists.sort(key=lambda x: x[1])
                for s, ds in dists[:self.k_port2site]:
                    rows_to_add.append([int(s), int(j), float(ds)])
        if rows_to_add:
            df = self._add_or_shorten(df, rows_to_add)
        return df

    def balanced_knn_greedy(self, df):
        pipe_df = df.copy(deep=True)
        if 'Length_km' not in pipe_df.columns:
            raise ValueError("Input df must contain 'Length_km'")
        pipe_df = self._seed_port_reachability(pipe_df)

        cad = pipe_df[pipe_df['Length_km'] < self.max_dist].copy()
        cad['ROWID'] = cad.index

        outdeg = defaultdict(int); indeg = defaultdict(int); chosen = set()

        # Pre-pick nearest ports per site
        if self.ports:
            tmp = cad[(cad['From'].isin(self.sites if self.sites else set(cad['From']))) & (cad['To'].isin(self.ports))].copy()
            if not tmp.empty:
                tmp.sort_values(['From','Length_km'], inplace=True)
                for s, g in tmp.groupby('From'):
                    for _, r in g.head(self.k_site2port).iterrows():
                        i, j, rid = int(r['From']), int(r['To']), int(r['ROWID'])
                        if outdeg[i] < self.k_out and indeg[j] < self.k_in:
                            chosen.add(rid); outdeg[i]+=1; indeg[j]+=1
            # Pre-pick nearest sites per port
            tmp2 = cad[(cad['From'].isin(self.sites if self.sites else set(cad['From']))) & (cad['To'].isin(self.ports))].copy()
            if not tmp2.empty:
                tmp2.sort_values(['To','Length_km'], inplace=True)
                for j, g in tmp2.groupby('To'):
                    for _, r in g.head(self.k_port2site).iterrows():
                        i, rid = int(r['From']), int(r['ROWID'])
                        j = int(j)
                        if rid in chosen: 
                            continue
                        if outdeg[i] < self.k_out and indeg[j] < self.k_in:
                            chosen.add(rid); outdeg[i]+=1; indeg[j]+=1

        # Greedy add shortest remaining
        for r in cad.sort_values('Length_km').itertuples(index=False):
            rid, i, j = int(r.ROWID), int(r.From), int(r.To)
            if rid in chosen:
                continue
            if outdeg[i] < self.k_out and indeg[j] < self.k_in:
                chosen.add(rid); outdeg[i]+=1; indeg[j]+=1

        pruned = cad.loc[sorted(chosen), ['From','To','Length_km']].reset_index(drop=True)
        return pruned
