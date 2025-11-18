def run_qa(m, data, out, cfg, tol=1e-6):
    # Offshore checks
    sites = list(m.SITES)
    onshore = set(data.sites_df.loc[data.sites_df['LocationType'].astype(str).str.lower().str.strip()=='onshore','NodeID'].astype(int))
    offshore = set(sites) - onshore
    for i in offshore:
        assert abs(m.y[i]()) < tol, f"Offshore activation nonzero at site {i}"
        assert abs(m.Cprod[i]()) < tol, f"Offshore capacity nonzero at site {i}"
        assert abs(m.Mprod[i]()) < tol, f"Offshore production nonzero at site {i}"

    zsum = sum(m.zPortH2[j]() for j in m.PORTS)
    assert zsum <= 1 + tol, "More than one H2 port active"

    for p in m.PIPES_H2:
        assert m.ShipH2[p]() <= m.yPipeH2[p]()*cfg.get('ship_max_tonnes', 2e6) + tol
    for p in m.PIPES_CH4:
        assert m.ShipCH4[p]() <= m.yPipeCH4[p]()*cfg.get('ship_max_tonnes', 2e6) + tol
    return True
