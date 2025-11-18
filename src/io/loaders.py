from copy import deepcopy
import warnings
import pandas as pd
import numpy as np
import os
from shapely.geometry import Point
import geopandas as gpd
from .clean_pipes import PipeCleaner

def _valid_bbox(bbox):
    if bbox is None: 
        return False
    try:
        minx, miny, maxx, maxy = map(float, bbox)
    except Exception:
        return False
    finite = np.isfinite([minx, miny, maxx, maxy]).all()
    return finite and (maxx > minx) and (maxy > miny)

def bbox_from_nodes_df(nodes_df, pad=1e-6):
    lons = pd.to_numeric(nodes_df["Longitude"], errors="coerce").to_numpy()
    lats = pd.to_numeric(nodes_df["Latitude"], errors="coerce").to_numpy()
    mask = np.isfinite(lons) & np.isfinite(lats)
    if mask.sum() == 0:
        return None
    minx, maxx = float(lons[mask].min()), float(lons[mask].max())
    miny, maxy = float(lats[mask].min()), float(lats[mask].max())
    # ensure non-zero area
    if maxx - minx < pad: maxx = minx + pad
    if maxy - miny < pad: maxy = miny + pad
    # IMPORTANT: (lon_min, lat_min, lon_max, lat_max)
    return (minx, miny, maxx, maxy)

def read_vector_safe(path, bbox=None):
    # only pass bbox if valid to avoid pyogrio warnings
    if _valid_bbox(bbox):
        try:
            return gpd.read_file(path, bbox=bbox)
        except Exception:
            pass
    return gpd.read_file(path)


        



def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
    

def _try_read_land_union() -> object:
    """Return unary_union of Nigeria land polygon if a shapefile is found, else None."""

    candidates = [
        "geodata/nga_admbnda_adm0_osgof_20190417.shp",
        "geodata/nga_admbnda_adm0_osgof_20190417/nga_admbnda_adm0_osgof_20190417.shp",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                nga = gpd.read_file(p)
                return nga  # nga.geometry.unary_union
            except Exception as e:
                
                warnings.warn(f"Failed to read shapefile at {p}: {e}")
    warnings.warn("Nigeria shapefile not found; proceeding without onshore/offshore geometry.")
    return None



        
def _haversine_km(lat_arr, lon_arr, fr_idx, to_idx, R=6371.0):
    """
    Vectorized haversine distance in km with explicit Earth radius.
    fr_idx, to_idx: numpy arrays of int indices into lat_arr/lon_arr.
    """
    lat1 = np.radians(lat_arr[fr_idx]); lon1 = np.radians(lon_arr[fr_idx])
    lat2 = np.radians(lat_arr[to_idx]); lon2 = np.radians(lon_arr[to_idx])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat * 0.5) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon * 0.5) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(a))



class InputData:
    def __init__(self, nodes_df, sites_df, ports_df,
                 pipe_h2_df, pipe_ch4_df, existing_pipelines_gdf=None, land_union=None, bonny_id=None):
        self.nodes_df = nodes_df
        self.sites_df = sites_df
        self.ports_df = ports_df
        self.pipe_h2_df = pipe_h2_df
        self.pipe_ch4_df = pipe_ch4_df
        self.existing_pipelines_gdf = existing_pipelines_gdf
        self.land_union = land_union
        self.bonny_id = bonny_id

def load_inputs(run_dir: str) -> InputData:
    
    # extract the base directory for project from run_dir
    #base_dir = os.path.dirname(run_dir)
    #base_dir = deepcopy(proj_dir)
    gas_prod = pd.read_csv('data/LargeModelInput_gasfields.csv')
    gas_prod['NodeID'] = range(len(gas_prod))
    if 'BCM/y' in gas_prod.columns:
        gas_prod = gas_prod.rename(columns={'BCM/y':'VolProdBCM'})
        
    # Land polygon / onshore/offshore tag
    #nigeria_land_gdf = gpd.read_file("geodata/nga_admbnda_adm0_osgof_20190417.shp")
    #land_union = nigeria_land_gdf.geometry.unary_union
    
    land_union = None
    
    land_gdf = _try_read_land_union()
    
    pts = [Point(xy) for xy in zip(gas_prod["Longitude"], gas_prod["Latitude"])]
        

    if land_gdf is not None:
        
        land_union = land_gdf.geometry.unary_union
        
        #print("Using Nigeria land polygon for onshore/offshore classification.")
        
        #is_onshore = [bool(land_gdf.contains(p)) for p in pts]
        is_onshore = [land_union.contains(p) for p in pts]
        
        #gas_prod['LocationType'] = np.where(is_onshore, 'onshore', 'offshore')
        

        #onshore_count = (gas_prod['LocationType'] == 'onshore').sum()
        #offshore_count = (gas_prod['LocationType'] == 'offshore').sum()
        #print(f"      ... SUCCESS: Identified {onshore_count} onshore and {offshore_count} offshore nodes.")
        
    else:
        is_onshore = [True] * len(pts)
        #gas_prod['LocationType'] = 'onshore'

    
    gas_prod['LocationType'] = ['onshore' if ok else 'offshore' for ok in is_onshore]


    gas_prod['LocationType'] = (
        gas_prod['LocationType'].astype(str).str.strip().str.lower()
)
    
    nodes_df = gas_prod[['NodeID','Type','Longitude', 'Latitude', 'LocationType', 'VolProdBCM','Catalog ID']].copy()
    # normalize Type casing once
    _type = gas_prod['Type'].astype(str).str.strip().str.lower()
    sites_df = gas_prod.loc[_type.eq('upstream'),
        ['NodeID', 'Catalog ID', 'Longitude', 'Latitude',  'VolProdBCM', 'LocationType']
    ].copy()
    ports_df = gas_prod.loc[_type.eq('port'),
        ['NodeID', 'Catalog ID', 'Longitude', 'Latitude', 'LocationType']
    ].copy()

    #existing_pipelines_gdf = None
    
    existing_pipelines_geojson = "geodata/nigeria_gas_pipelines.geojson"
    
    
    
    geojson_path = existing_pipelines_geojson if existing_pipelines_geojson is not None else "geodata/nigeria_gas_pipelines.geojson" 
   
    bbox = bbox_from_nodes_df(nodes_df)

    
    if "PipeCleaner" in globals():
        #print("   -> PipeCleaner class is available.")
        cleaner = PipeCleaner(geojson_path=geojson_path, bbox=bbox)
        existing_pipelines_gdf = cleaner.clean_and_prepare_nigeria_pipelines(geojson_path=geojson_path, bbox=bbox)
        #print("Successfully creates existing_pipelines_gdf with PipeCleaner.")
        #print(existing_pipelines_gdf)
    else:
        if os.path.exists(geojson_path):
            existing_pipelines_gdf = read_vector_safe(geojson_path, bbox=bbox)
            # normalize geometry CRS to 4326
            if getattr(existing_pipelines_gdf, 'crs', None) and existing_pipelines_gdf.crs.to_string() != 'EPSG:4326':
                existing_pipelines_gdf = existing_pipelines_gdf.to_crs("EPSG:4326")
            #print("Successfully creates existing_pipelines_gdf without cleaning.")
        
        else:
            print("   -> PipeCleaner class and raw GEOJSON is NOT available. Skipping existing pipelines loading.")
            existing_pipelines_gdf = gpd.read_file("geodata/nigeria_gas_pipelines_cleaned.geojson")
            
    #print("Existing pipelines GeoDataFrame:")     
    #print(existing_pipelines_gdf)
    
    # Identify Bonny by name
    bonny_candidates = ports_df.loc[ports_df['Catalog ID'].astype(str).str.contains('bonny', case=False, na=False),'NodeID'].tolist()
    bonny_id = int(bonny_candidates[0]) if bonny_candidates else int(ports_df.iloc[0]['NodeID'])

    # 1-based -> 0-based
    h2 = pd.read_csv("data/PipeConH2_large.csv")
    ch4 = pd.read_csv("data/PipeConCH4_large.csv")
    pipe_h2_df = pd.DataFrame({'From': h2['PipesFrom'].values-1, 'To': h2['PipesTo'].values-1})
    pipe_h2_df = pipe_h2_df[pipe_h2_df['From']!=pipe_h2_df['To']].reset_index(drop=True)
    pipe_ch4_df = pd.DataFrame({'From': ch4['PipesFrom'].values-1, 'To': ch4['PipesTo'].values-1})
    pipe_ch4_df = pipe_ch4_df[pipe_ch4_df['From']!=pipe_ch4_df['To']].reset_index(drop=True)

    # Haversine distances (vectorized)
    lat = gas_prod['Latitude'].to_numpy(); lon = gas_prod['Longitude'].to_numpy()
    R = 6371.0
    def hv_km(fr_idx, to_idx):
        lat1 = np.radians(lat[fr_idx]); lon1 = np.radians(lon[fr_idx])
        lat2 = np.radians(lat[to_idx]); lon2 = np.radians(lon[to_idx])
        dlat = lat2-lat1; dlon = lon2-lon1
        a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
        return 2*R*np.arcsin(np.sqrt(a))
    pipe_h2_df['Length_km'] = hv_km(pipe_h2_df['From'].values, pipe_h2_df['To'].values)
    pipe_ch4_df['Length_km'] = hv_km(pipe_ch4_df['From'].values, pipe_ch4_df['To'].values)
    pipe_h2_df = pipe_h2_df[pipe_h2_df['Length_km']>1e-6].reset_index(drop=True)
    pipe_ch4_df = pipe_ch4_df[pipe_ch4_df['Length_km']>1e-6].reset_index(drop=True)


    # Save input snapshots
    os.makedirs(f'{run_dir}/inputs', exist_ok=True)
    nodes_df.to_csv(f'{run_dir}/inputs/nodes.csv', index=False)
    existing_pipelines_gdf.to_csv(f'{run_dir}/inputs/existing_pipelines.csv', index=False) if existing_pipelines_gdf is not None else gpd.GeoDataFrame(columns=['geometry'], geometry=[]).to_csv(f'{run_dir}/inputs/existing_pipelines.csv', index=False)
    sites_df.to_csv(f'{run_dir}/inputs/sites.csv', index=False)
    ports_df.to_csv(f'{run_dir}/inputs/ports.csv', index=False)
    pipe_h2_df.to_csv(f'{run_dir}/inputs/pipe_h2_candidates_raw.csv', index=False)
    pipe_ch4_df.to_csv(f'{run_dir}/inputs/pipe_ch4_candidates_raw.csv', index=False)


    # sanity check
    assert len(existing_pipelines_gdf) if existing_pipelines_gdf is not None else 0 >= 0, "existing_pipelines_gdf should be defined (can be empty GeoDataFrame)."
    return InputData(
        nodes_df=nodes_df,
        sites_df=sites_df,
        ports_df=ports_df,
        pipe_h2_df=pipe_h2_df,
        pipe_ch4_df=pipe_ch4_df,
        existing_pipelines_gdf=existing_pipelines_gdf,
        land_union=land_union,
        bonny_id=bonny_id
    )



