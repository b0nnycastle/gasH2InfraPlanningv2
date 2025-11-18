import numpy as np
from collections import defaultdict
import pandas as pd
from math import radians, sin, cos, asin, sqrt

def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = radians(lat2 - lat1); dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dlon/2)**2
    return 2*R*asin(sqrt(a))



class BalancedKNNGreedy:
    def __init__(self, df=None, max_dist=650, k_out=25, k_in=25,
                 ports=None, sites=None, rng_seed=0,
                 ensure_port_reachability=True, 
                 k_site2port=2,
                 k_port2site=25,
                 node_coords=None,
                 synthesize_missing_edges=True):
        self.df = df
        self.max_dist = max_dist
        self.k_out = k_out
        self.k_in = k_in
        self.ports = set(ports) if ports is not None else set()
        self.sites = set(sites) if sites is not None else set()
        self.rng_seed = rng_seed
        
        self.ensure_port_reachability = ensure_port_reachability
        self.k_site2port = k_site2port
        self.k_port2site = k_port2site
        self.node_coords = node_coords or {}
        self.synthesize_missing_edges = synthesize_missing_edges
        
        
    def _add_or_shorten(self, df, rows):
        if not rows:
            return df
        add = pd.DataFrame(rows, columns=['From','To','Length_km'])
        df2 = pd.concat([df[['From','To','Length_km']], add], ignore_index=True)
        # keep the **shortest** duplicate (From,To)
        df2.sort_values(['From','To','Length_km'], inplace=True, kind='mergesort')
        df2 = df2.drop_duplicates(subset=['From','To'], keep='first').reset_index(drop=True)
        return df2
    
    
    def _seed_port_reachability(self, df):
        """Ensure each site has edges to up to k_site2port nearest ports,
        and each port has edges from up to k_port2site nearest sites.
        Synthesize missing edges with haversine if needed & within max_dist.
        """
        if not self.ensure_port_reachability or not self.ports:
            return df

        have_len = 'Length_km' in df.columns
        rows_to_add = []

        # Site -> nearest ports
        for s in (self.sites or set(df['From'].astype(int)) - self.ports):
            for j in self.ports:
                # if edge exists, length is already there
                pass
            # compute distances to all ports if needed
            if self.node_coords.get(s):
                lat_s, lon_s = self.node_coords[s]
                dists = []
                for j in self.ports:
                    if not self.node_coords.get(j):
                        continue
                    ds = _haversine_km(lat_s, lon_s, *self.node_coords[j])
                    if ds <= self.max_dist:
                        dists.append((j, ds))
                if dists:
                    dists.sort(key=lambda x: x[1])
                    for j, ds in dists[:self.k_site2port]:
                        if self.synthesize_missing_edges:
                            rows_to_add.append([int(s), int(j), float(ds)])

        # Port <- nearest sites
        for j in self.ports:
            if not self.node_coords.get(j):
                continue
            lat_j, lon_j = self.node_coords[j]
            dists = []
            for s in (self.sites or set(df['From'].astype(int)) - self.ports):
                if not self.node_coords.get(s):
                    continue
                ds = _haversine_km(*self.node_coords[s], lat_j, lon_j)
                if ds <= self.max_dist:
                    dists.append((s, ds))
            if dists:
                dists.sort(key=lambda x: x[1])
                for s, ds in dists[:self.k_port2site]:
                    if self.synthesize_missing_edges:
                        rows_to_add.append([int(s), int(j), float(ds)])

        # Merge new rows, but prefer existing lengths when present
        if rows_to_add:
            df = self._add_or_shorten(df, rows_to_add)

        return df
    
    
    def balanced_knn_greedy(self, df, max_dist=None, k_out=None, k_in=None,
                            ports=None, sites=None, rng_seed=None,
                            ensure_port_reachability=None,
                            k_site2port=None, k_port2site=None,
                            node_coords=None, synthesize_missing_edges=None):
        # Overrides
        if max_dist is not None: self.max_dist = max_dist
        if k_out    is not None: self.k_out = k_out
        if k_in     is not None: self.k_in = k_in
        if ports    is not None: self.ports = set(ports)
        if sites    is not None: self.sites = set(sites)
        if rng_seed is not None: self.rng_seed = rng_seed
        if ensure_port_reachability is not None: self.ensure_port_reachability = ensure_port_reachability
        if k_site2port is not None: self.k_site2port = k_site2port
        if k_port2site is not None: self.k_port2site = k_port2site
        if node_coords is not None: self.node_coords = node_coords
        if synthesize_missing_edges is not None: self.synthesize_missing_edges = synthesize_missing_edges

        # Start from copy and guarantee port reachability
        pipe_df = df.copy(deep=True)
        if 'Length_km' not in pipe_df.columns:
            raise ValueError("Input df must contain 'Length_km'")
        pipe_df = self._seed_port_reachability(pipe_df)

        # Filter by distance
        cad = pipe_df[pipe_df['Length_km'] < self.max_dist].copy()
        cad['ROWID'] = cad.index  # stable row id for selection

        outdeg = defaultdict(int)
        indeg  = defaultdict(int)
        chosen = set()
        rng = np.random.default_rng(self.rng_seed)

        # Pre-pick nearest ports per site (keep degree caps)
        if self.ports:
            tmp = cad[(cad['From'].isin(self.sites if self.sites else set(cad['From'])))
                      & (cad['To'].isin(self.ports))].copy()
            if not tmp.empty:
                # k_site2port seeds per site
                tmp.sort_values(['From','Length_km'], inplace=True)
                grp = tmp.groupby('From')
                for s, g in grp:
                    for _, r in g.head(self.k_site2port).iterrows():
                        i, j, rid = int(r['From']), int(r['To']), int(r['ROWID'])
                        if outdeg[i] < self.k_out and indeg[j] < self.k_in:
                            chosen.add(rid); outdeg[i]+=1; indeg[j]+=1

            # Pre-pick nearest sites per port (additional seeds)
            tmp2 = cad[(cad['From'].isin(self.sites if self.sites else set(cad['From'])))
                       & (cad['To'].isin(self.ports))].copy()
            if not tmp2.empty:
                tmp2.sort_values(['To','Length_km'], inplace=True)
                grp2 = tmp2.groupby('To')
                for j, g in grp2:
                    for _, r in g.head(self.k_port2site).iterrows():
                        i, rid = int(r['From']), int(r['ROWID'])
                        j = int(j)
                        if rid in chosen: 
                            continue
                        if outdeg[i] < self.k_out and indeg[j] < self.k_in:
                            chosen.add(rid); outdeg[i]+=1; indeg[j]+=1

        # Greedy fill with shortest remaining edges
        for r in cad.sort_values('Length_km').itertuples(index=False):
            rid, i, j = int(r.ROWID), int(r.From), int(r.To)
            if rid in chosen:
                continue
            if outdeg[i] < self.k_out and indeg[j] < self.k_in:
                chosen.add(rid); outdeg[i]+=1; indeg[j]+=1

        pruned = cad.loc[sorted(chosen), ['From','To','Length_km']].reset_index(drop=True)
        return pruned
    
    

    """""
    def get_balanced_knn_greedy(self, df=None, max_dist=None, k_out=None, k_in=None,
                                force_nearest_port=None, ports=None, sites=None, rng_seed=None):
        # ---- resolve inputs / fallbacks ----
        df = df if df is not None else self.df
        if df is None:
            raise ValueError("get_balanced_knn_greedy: 'df' is required.")

        max_dist = self.max_dist if max_dist is None else max_dist
        k_out = self.k_out if k_out is None else k_out
        k_in = self.k_in if k_in is None else k_in
        force_nearest_port = self.force_nearest_port if force_nearest_port is None else force_nearest_port
        ports = self.ports if ports is None else ports
        sites = self.sites if sites is None else sites
        rng_seed = self.rng_seed if rng_seed is None else rng_seed

        # ---- candidate set ----
        cad = df[df['Length_km'] < max_dist].copy()
        cad['__idx__'] = cad.index  # keep original df indices for selection

        outdeg = defaultdict(int)
        indeg  = defaultdict(int)
        chosen = set()

        _ = np.random.default_rng(rng_seed)  # reserved for future tie-breaks

        # infer sites if not provided (treat any non-port 'From' node as site)
        if sites is None:
            pset = set(ports) if ports is not None else set()
            sites = set(cad['From']) - pset
        else:
            sites = set(sites)

        # ---- pre-pick each site's nearest port edge (if available) ----
        if force_nearest_port and ports is not None:
            tmp = cad[cad['From'].isin(sites) & cad['To'].isin(ports)]
            if not tmp.empty:
                nearest_port = (tmp.sort_values(['From', 'Length_km'])
                                  .loc[:, ['From', 'To', '__idx__']]
                                  .groupby('From', as_index=False)
                                  .first())
                # iterate as plain tuples to avoid attribute-name issues for '__idx__'
                for i, j, idx in nearest_port[['From', 'To', '__idx__']].itertuples(index=False, name=None):
                    if outdeg[i] < k_out and indeg[j] < k_in:
                        chosen.add(idx)
                        outdeg[i] += 1
                        indeg[j]  += 1

        # ---- greedy add shortest remaining edges while respecting degree caps ----
        for idx, i, j in cad.sort_values('Length_km', kind='mergesort')[['__idx__','From','To']].itertuples(index=False, name=None):
            if idx in chosen:
                continue
            if outdeg[i] < k_out and indeg[j] < k_in:
                chosen.add(idx)
                outdeg[i] += 1
                indeg[j]  += 1

        # ---- return selected edges by original indices ----
        if len(chosen) == 0:
            # return an empty DataFrame with the same columns as df (not None)
            return df.head(0).copy()

        pruned = cad.loc[sorted(chosen)].copy()  # DO NOT chain reset_index with inplace=True
        pruned.reset_index(drop=True, inplace=True)
        # Optional: drop helper column
        pruned.drop(columns='__idx__', inplace=True, errors='ignore')
        return pruned

    def balanced_knn_greedy(self, df, max_dist=None, k_out=None, k_in=None,
                            force_nearest_port=None, ports=None, sites=None, rng_seed=None):
        # update instance defaults (optional)
        if max_dist is not None: self.max_dist = max_dist
        if k_out is not None: self.k_out = k_out
        if k_in is not None: self.k_in = k_in
        if force_nearest_port is not None: self.force_nearest_port = force_nearest_port
        if ports is not None: self.ports = ports
        if sites is not None: self.sites = sites
        if rng_seed is not None: self.rng_seed = rng_seed

        pruned_df = self.get_balanced_knn_greedy(
            df=df,
            max_dist=self.max_dist, k_out=self.k_out, k_in=self.k_in,
            force_nearest_port=self.force_nearest_port, ports=self.ports,
            sites=self.sites, rng_seed=self.rng_seed
        )

        # Optional: save to CSV if a safe name hint exists
        label = getattr(df, "name", "")
        if isinstance(label, str):
            l = label.lower()
            if 'h2' in l:
                pruned_df.to_csv('data/balanced_knn_pruned_h2_pipes.csv', index=False)
            elif 'ch4' in l:
                pruned_df.to_csv('data/balanced_knn_pruned_ch4_pipes.csv', index=False)

        return pruned_df





class BalancedKNNGreedy:
    def __init__(self, df=None, max_dist=650, k_out=25, k_in=25,
                 force_nearest_port=True, ports=None, sites=None, rng_seed=0):

        self.df = df
        self.max_dist = max_dist
        self.k_out = k_out
        self.k_in = k_in
        self.force_nearest_port = force_nearest_port
        self.ports = ports
        self.sites = sites
        self.rng_seed = rng_seed

    def get_balanced_knn_greedy(self, df=None, max_dist=None, k_out=None, k_in=None,
                                force_nearest_port=None, ports=None, sites=None, rng_seed=None):
        
        df = df if df is not None else self.df
        if df is None:
            raise ValueError("get_balanced_knn_greedy: 'df' is required (no DataFrame provided).")

        max_dist = self.max_dist if max_dist is None else max_dist
        k_out = self.k_out if k_out is None else k_out
        k_in = self.k_in if k_in is None else k_in
        force_nearest_port = self.force_nearest_port if force_nearest_port is None else force_nearest_port
        ports = self.ports if ports is None else ports
        sites = self.sites if sites is None else sites
        rng_seed = self.rng_seed if rng_seed is None else rng_seed


        cad = df[df['Length_km'] < max_dist].copy()

        # Keep original indices so we can select from the original df later
        cad['__idx__'] = cad.index
        outdeg = defaultdict(int)
        indeg  = defaultdict(int)
        chosen = set()
    
        #cad = cad.sort_values('Length_km', kind='mergesort')  # stable tiebreaks

        
        rng = np.random.default_rng(rng_seed)
        
        if sites is None:
            # treat any non-port 'From' nodes as sites by default
            sites = set(cad['From']) - ports
        else:
            sites = set(sites)

        # pre-pick one edge to nearest port for each site
        if force_nearest_port and ports is not None:
            tmp = cad[cad['From'].isin(sites) & cad['To'].isin(ports)].copy()
            
            if not tmp.empty:
                nearest_port = (tmp.sort_values(['From', 'Length_km'])
                          .loc[:, ['From', 'To', '__idx__']]
                          .groupby('From', as_index=False)
                          .first())
                
                # Iterate as plain tuples: (From, To, __idx__)
                for i, j, idx in nearest_port[['From', 'To', '__idx__']].itertuples(index=False, name=None):
                    if outdeg[i] < k_out and indeg[j] < k_in:
                        chosen.add(idx)
                        outdeg[i] += 1
                        indeg[j]  += 1

              
                #sites = set(cad['From']) - set(ports)
                #nearest_port = (cad[cad['To'].isin(ports)]
                #                .sort_values(['From','Length_km'])
                #                .groupby('From', as_index=False).first())
                #for _, r in nearest_port.iterrows():
                #    i, j = r['From'], r['To']
                #    if outdeg[i] < k_out and indeg[j] < k_in:
                #        chosen.append(r.name)  # keep row index
                #        outdeg[i] += 1
                #        indeg[j]  += 1
                
                
        # Greedy pass: add shortest edges that don’t violate caps
        #for idx, r in cad.iterrows():
        #    i, j = r['From'], r['To']
        #    if outdeg[i] < k_out and indeg[j] < k_in:
        #        chosen.append(idx)
        #        outdeg[i] += 1
        #        indeg[j]  += 1

        
        # Greedy add shortest remaining edges while respecting degree caps
        for idx, i, j in cad.sort_values('Length_km', kind='mergesort')[['__idx__', 'From', 'To']].itertuples(index=False, name=None):
            if idx in chosen:
                continue
            
            if outdeg[i] < k_out and indeg[j] < k_in:
                chosen.add(idx)
                outdeg[i] += 1
                indeg[j]  += 1

        # Return the selected edges from the ORIGINAL df
        pruned = cad.loc[sorted(set(chosen))].copy().reset_index(drop=True, inplace=True)
        return pruned

    def balanced_knn_greedy(self, df, max_dist=None, k_out=None, k_in=None,
                            force_nearest_port=None, ports=None, sites=None, rng_seed=None):
        
        if max_dist is not None: self.max_dist = max_dist
        if k_out is not None: self.k_out = k_out
        if k_in is not None: self.k_in = k_in
        if force_nearest_port is not None: self.force_nearest_port = force_nearest_port
        if ports is not None: self.ports = ports
        if sites is not None: self.sites = sites
        if rng_seed is not None: self.rng_seed = rng_seed
      
        

        pruned_df = self.get_balanced_knn_greedy(df=df, max_dist=self.max_dist,
                                                k_out=self.k_out, k_in=self.k_in,
                                                force_nearest_port=self.force_nearest_port,
                                                ports=self.ports, sites=self.sites,
                                                rng_seed=self.rng_seed)

        # save to file for record-keeping so reuseable
        
        # check if df input variable name contains h2 or ch4 to name file appropriately
        label = getattr(df, "name", "")
        if isinstance(label, str):
            l = label.lower()
            if 'h2' in l:
                pruned_df.to_csv('data/balanced_knn_pruned_h2_pipes.csv', index=False)
            elif 'ch4' in l:
                pruned_df.to_csv('data/balanced_knn_pruned_ch4_pipes.csv', index=False)


        return pruned_df

"""