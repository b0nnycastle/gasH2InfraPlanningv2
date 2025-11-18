import folium
import geopandas as gpd
import matplotlib.pyplot as plt
from .style import apply_publication_style




def make_network_map(run_dir, data, out):
    pl = getattr(data, 'existing_pipelines_gdf', None)
    if pl is None or pl.empty:
        print("Debug: existing_pipelines_gdf not found in maps.make_network_map. Check data loading step for existing pipelines.")
    center = [data.nodes_df['Latitude'].mean(), data.nodes_df['Longitude'].mean()]
    #center = [data.nodes_df['Longitude'].mean(), data.nodes_df['Latitude'].mean()]
    m = folium.Map(location=center, zoom_start=6, control_scale=True)
    if data.existing_pipelines_gdf is not None and not data.existing_pipelines_gdf.empty:
        
        # Create a copy to avoid modifying the original dataframe
        gdf_for_map = data.existing_pipelines_gdf.copy()
        datetime_cols = gdf_for_map.select_dtypes(include=['datetime64[ns]', 'datetime', 'datetimetz']).columns
        if not datetime_cols.empty:
            gdf_for_map[datetime_cols] = gdf_for_map[datetime_cols].apply(lambda x: x.dt.strftime('%Y-%m-%d %H:%M:%S'))
        
        folium.GeoJson(gdf_for_map.to_json(), name='Existing Pipelines', style_function=lambda x: {'color': 'gray', 'weight': 1, 'opacity': 0.4}).add_to(m)
    #if data.existing_pipelines_gdf is None:
        ## print debug message
        #print("Debug: existing_pipelines_gdf not found in maps.make_network_map. Check data loading step for existing pipelines.")
   
    """""
    existing_pipes = getattr(data, 'existing_pipelines_gdf')
    if existing_pipes is None:
        # print debug message
        print("Debug: existing_pipelines_gdf not found in maps.make_network_map. Check data loading step for existing pipelines.")
    if existing_pipes is not None and not existing_pipes.empty:

        # Create a copy to avoid modifying the original dataframe
        gdf_for_map = existing_pipes.copy()
        # Select only the columns that are of a datetime type
        datetime_cols = gdf_for_map.select_dtypes(include=['datetime64[ns]', 'datetime', 'datetimetz']).columns
        if not datetime_cols.empty:
            gdf_for_map[datetime_cols] = gdf_for_map[datetime_cols].apply(lambda x: x.dt.strftime('%Y-%m-%d %H:%M:%S'))
        
        #folium.GeoJson(data.existing_pipelines_gdf.to_json(),
                       #name='Existing Pipelines',
                       #style_function=lambda x: {'color':'gray','weight':1,'opacity':0.4}).add_to(m)
   
        folium.GeoJson(gdf_for_map.to_json(), name='Existing Pipelines', style_function=lambda x: {'color': 'gray', 'weight': 1, 'opacity': 0.4}).add_to(m)
    """""
    
    if not out['h2_gdf'].empty:
        folium.GeoJson(out['h2_gdf'].to_json(),
                       name='H2 Pipelines (built)',
                       style_function=lambda x: {'color':'blue','weight':3,'opacity':0.8}).add_to(m)
    if not out['ch4_gdf'].empty:
        folium.GeoJson(out['ch4_gdf'].to_json(),
                       name='CH4 Pipelines (built)',
                       style_function=lambda x: {'color':'green','weight':3,'opacity':0.8}).add_to(m)
    for _, r in data.sites_df.iterrows():
        color = 'orange' if str(r['LocationType']).strip().lower()=='onshore' else 'purple'
        folium.CircleMarker(location=[r['Latitude'], r['Longitude']],
                            radius=3, color=color, fill=True, fill_opacity=0.7,
                            tooltip=f"Site {r['Catalog ID']} (Node {int(r['NodeID'])})").add_to(m)
    for _, r in data.ports_df.iterrows():
        folium.Marker(location=[r['Latitude'], r['Longitude']],
                      icon=folium.Icon(color='red', icon='ship', prefix='fa'),
                      tooltip=f"Port {r['Catalog ID']} (Node {int(r['NodeID'])})").add_to(m)
    folium.LayerControl().add_to(m)
    m.save(f"{run_dir}/figures/network_map.html")

def make_network_map_static(run_dir, data, out):
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(9,7))
    try:
        if data.existing_pipelines_gdf is not None and not data.existing_pipelines_gdf.empty:
            data.existing_pipelines_gdf.plot(ax=ax, color='lightgray', linewidth=0.5, alpha=0.5, label='Existing pipelines')
        #existing_pipes = getattr(data, 'existing_pipelines_gdf', None)
        #if existing_pipes is not None and not existing_pipes.empty:
           # existing_pipes.plot(ax=ax, color='lightgray', linewidth=0.5, alpha=0.5, label='Existing pipelines')
    except Exception:
        pass
    if not out['ch4_gdf'].empty:
        out['ch4_gdf'].plot(ax=ax, color='green', linewidth=1.5, alpha=0.8, label='CH4 pipelines (built)')
    if not out['h2_gdf'].empty:
        out['h2_gdf'].plot(ax=ax, color='blue', linewidth=1.5, alpha=0.8, label='H2 pipelines (built)')
    gdf = gpd.GeoDataFrame(data.nodes_df, geometry=gpd.points_from_xy(data.nodes_df['Longitude'], data.nodes_df['Latitude']), crs='EPSG:4326')
    sites = gdf[gdf['Type']=='upstream']; ports = gdf[gdf['Type']=='port']
    if not sites.empty: sites.plot(ax=ax, color='orange', markersize=8, label='Sites')
    if not ports.empty: ports.plot(ax=ax, color='red', markersize=15, label='Ports')
    ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
    ax.set_title('Network Map (static)')
    ax.legend(loc='best', frameon=True)
    fig.tight_layout()
    fig.savefig(f"{run_dir}/figures/network_map.png")
    plt.close(fig)
