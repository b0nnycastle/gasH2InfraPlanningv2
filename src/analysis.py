# src/analysis.py


import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from shapely.ops import nearest_points
import geopandas as gpd
from shapely.geometry import LineString, Point
import matplotlib.pyplot as plt
import haversine

class ResultsAnalyzer:
    """
    A class to process, analyze, and visualize the results from the hydrogen network optimization model.
    """
    def __init__(self, prod_df, h2_pipes_df, ch4_pipes_df, summary_economics, node_data, existing_pipelines_gdf, scenario_params):
        """
        Initializes the analyzer with all necessary result data.

        Args:
            prod_df (pd.DataFrame): DataFrame of hydrogen production by site.
            h2_pipes_df (pd.DataFrame): DataFrame of the built H2 pipeline network.
            ch4_pipes_df (pd.DataFrame): DataFrame of the built CH4 pipeline network.
            summary_economics (dict): A dictionary with overall economic results (Profit, costs, revenues).
            node_data (pd.DataFrame): The original gas flaring data with node coordinates.
            scenario_params (dict): The parameters used for this specific scenario run.
        """
        self.prod_df = prod_df
        self.h2_pipes_df = h2_pipes_df
        self.ch4_pipes_df = ch4_pipes_df
        self.summary_economics = summary_economics
        self.node_data = node_data
        self.existing_pipelines_gdf = existing_pipelines_gdf
        self.params = scenario_params
        self.scenario_name = scenario_params.get('name', 'Unnamed_Scenario')

    def plot_network_map(self, save_path=None):
        """Generates an interactive geospatial map of the optimal network."""
        print("  -> Generating network map...")
        if self.h2_pipes_df.empty and self.ch4_pipes_df.empty:
            print("     ... No pipelines to plot.")
            return None
        map_data = pd.merge(self.node_data, self.prod_df, left_on='NodeID', right_on='Site_ID', how='left')
        map_data['H2_Produced_tonnes_yr'].fillna(0, inplace=True)
        fig = px.scatter_mapbox(
            map_data,
            lat="Latitude",
            lon="Longitude",
            color="Type",
            size="H2_Produced_tonnes_yr",
            hover_name="Catalog ID",
            hover_data={"H2_Produced_tonnes_yr": ":,.0f tonnes/yr", "Latitude": False, "Longitude": False},
            size_max=30,
            zoom=5.5,
            mapbox_style="carto-positron",
            title=f"Optimal Hydrogen Network: {self.scenario_name}"
        )
        for _, row in self.h2_pipes_df.iterrows():
            start_node = self.node_data.loc[row['From_Node_ID']]
            end_node = self.node_data.loc[row['To_Node_ID']]
            fig.add_trace(go.Scattermapbox(
                mode="lines",
                lat=[start_node['Latitude'], end_node['Latitude']],
                lon=[start_node['Longitude'], end_node['Longitude']],
                line=dict(width=2, color="blue"), # Kept as is
                name="H2 Pipeline",
                hoverinfo='text',
                text=f"H2 Flow: {row['Flow_tonnes_yr']:,.0f} t/yr"
            ))
        for _, row in self.ch4_pipes_df.iterrows():
            start_node = self.node_data.loc[row['From_Node_ID']]
            end_node = self.node_data.loc[row['To_Node_ID']]
            fig.add_trace(go.Scattermapbox(
                mode="lines",
                lat=[start_node['Latitude'], end_node['Latitude']],
                lon=[start_node['Longitude'], end_node['Longitude']],
                line=dict(width=2, color="orange"), 
                name="CH4 Pipeline",
                hoverinfo='text',
                text=f"CH4 Flow: {row['Flow_tonnes_yr']:,.0f} t/yr"
            ))
        fig.update_layout(legend_traceorder="reversed", mapbox_center={"lat": 5.0, "lon": 6.5})
        if save_path: 
            fig.write_html(save_path)
        fig.show()
        
        return fig
    
    def plot_economic_breakdown(self, save_path=None):
        """
        Generates a waterfall chart showing the breakdown from revenues to net profit.
        """
        print("  -> Generating economic breakdown waterfall chart...")
        
        e = self.summary_economics
        
        fig = go.Figure(go.Waterfall(
            name="Economic Breakdown",
            orientation="v",
            measure=["absolute", "relative", "relative", "relative", "relative", "relative", "relative", "total"],
            #x=[
            #    "Total Revenue", "Production Cost", "H2 Network Cost", 
            #    "CH4 Network Cost", "Methane Feedstock Cost", "Final Net Profit"
            #],
            
            x=[
                "Total Revenue", "Production Cost", "CCS Cost", "H2 Network Cost", "H2 Shipment Cost",
                "CH4 Network Cost", "CH4 Shipment Cost", "Final Net Profit"
            ],
            
            textposition="outside",

            text=[f"${v/1e9:.2f}B" for v in [e['revenue'], -e['cost_production'], -e['cost_ccs'], -e['cost_h2_build'], -e['cost_h2_ship'], -e['cost_ch4_build'], -e['cost_ch4_ship'], e['profit']]],
            y=[e['revenue'], -e['cost_production'], -e['cost_ccs'], -e['cost_h2_build'], -e['cost_h2_ship'], -e['cost_ch4_build'], -e['cost_ch4_ship'], e['profit']],
            #text=[f"${v/1e9:.2f}B" for v in [e['revenue'], -e['cost_prod'], -(e['cost_h2_net_build'] + e['cost_h2_net_var']),-(e['cost_ch4_net_build'] + e['cost_ch4_net_var']), -e['cost_feedstock'], e['profit']]],
            #y=[e['revenue'], -e['cost_prod'], -e['cost_h2_net'], -e['cost_ch4_net'], -e['cost_feedstock'], e['profit']],
            connector={"line":{"color":"rgb(63, 63, 63)"}},
        ))

        fig.update_layout(
            title=f"Economic Breakdown: {self.scenario_name}",
            yaxis_title="Amount ($)",
            showlegend=False
        )
        
        if save_path:
            fig.write_image(save_path) # Saves as a static image
            print(f"     ... Chart saved to {save_path}")
        # fig.show()
        return fig

    def plot_production_by_site(self, save_path=None):
        """
        Generates a bar chart of H2 production for each activated site.
        """
        print("  -> Generating production by site bar chart...")

        if self.prod_df.empty:
            print("     ... No production to plot.")
            return None

        plot_df = self.prod_df.sort_values('H2_Produced_tonnes_yr', ascending=False)
        
        fig = px.bar(
            plot_df,
            x='Site_Name',
            y='H2_Produced_tonnes_yr',
            title=f"Hydrogen Production by Activated Site: {self.scenario_name}",
            labels={'Site_Name': 'Production Site', 'H2_Produced_tonnes_yr': 'H2 Produced (tonnes/year)'}
        )
        fig.update_xaxes(categoryorder='total descending')
        
        if save_path:
            fig.write_image(save_path)
            print(f"     ... Chart saved to {save_path}")
        # fig.show()
        return fig
        
    def calculate_and_print_kpis(self, discount_rate=0.08, lifetime_years=20):
        """
        Calculates and prints key performance indicators (KPIs) for the project.
        """
        print("\n  --- Key Performance Indicators (KPIs) ---")

        e = self.summary_economics
        total_h2 = e['total_h2_produced']
        total_ch4 = e['total_ch4_consumed']
        
        if total_h2 < 1:
            print("    No production, KPIs are not applicable.")
            return {}

        # 1. Levelized Cost of Hydrogen (LCOH)
        #crf = (discount_rate * (1 + discount_rate)**lifetime_years) / ((1 + discount_rate)**lifetime_years - 1)
        #total_capex = e['cost_h2_net_build'] + e['cost_ch4_net_build']
        #total_annual_cost = (total_capex * crf) + e['cost_prod'] + e['cost_h2_net_var'] + e['cost_ch4_net_var'] + e['cost_feedstock']
        total_annual_full_system_cost = e['cost_production'] + e['cost_ccs'] + e['cost_h2_build'] + e['cost_h2_ship'] + e['cost_ch4_build'] + e['cost_ch4_ship']
        lcoh_full_system = total_annual_full_system_cost / total_h2 if total_h2 > 0 else float('inf')
        
        total_annual_h2_system_cost = e['cost_production'] + e['cost_ccs'] + e['cost_h2_build'] + e['cost_h2_ship'] 
        lcoh_h2_system = total_annual_h2_system_cost / total_h2 if total_h2 > 0 else float('inf')
        
        lcoh_ch4_system = (e['cost_ch4_build'] + e['cost_ch4_ship']) / total_h2 if total_h2 > 0 else float('inf')
        
        # 2. Total CO2 Abated
        total_co2_abated = total_h2 * self.params['co2_per_h2_prod'] * self.params['capture_rate']
        
        # 3. Cost of CO2 Abatement
        # This is the net cost to the system divided by the CO2 abated.
        net_system_cost = total_annual_full_system_cost - e['revenue']
        cost_of_abatement_overall = net_system_cost / total_co2_abated if total_co2_abated > 0 else float('inf')
        
        #net_cost_of_abatement_capture_system = e['cost_ccs']
        #cost_of_co2_abatement_capture_system = net_cost_of_abatement_capture_system / total_co2_abated if total_co2_abated > 0 else float('inf')
        
        # 4. Individual subsystem levelized costs
        #lcoh_h2 = (e['cost_h2_net_build'] * crf + e['cost_h2_net_var'] + e['cost_prod'] + e['cost_feedstock']) / total_h2 if total_h2 > 0 else float('inf')
        
        #lcoh_ch4 = (e['cost_ch4_net_build'] * crf + e['cost_ch4_net_var']) / total_h2 if total_h2 > 0 else float('inf') 
        
        net_system_cost_per_tonne = net_system_cost / total_h2 if total_h2 > 0 else float('inf')
        
        net_h2_system_cost_per_tonne_h2 = (total_annual_h2_system_cost - e['revenue']) / total_h2 if total_h2 > 0 else float('inf')
        
        net_ch4_system_cost_per_tonne_h2 = (e['cost_ch4_build'] + e['cost_ch4_ship']) / total_h2 if total_h2 > 0 else float('inf')  # assuming all H2 is from the network

        net_ch4_system_cost_per_tonne_ch4 =  (e['cost_ch4_build'] + e['cost_ch4_ship']) / total_ch4 if total_ch4 > 0 else float('inf')  # assuming all feedstock is from the network

        cost_of_abatement_per_tonne_co2 = e['net_co2_abatement_cost'] / total_co2_abated if total_co2_abated > 0 else float('inf')

        cost_of_abatement_per_tonne_h2 = e['net_co2_abatement_cost'] / total_h2 if total_h2 > 0 else float('inf')
        
        capture_cost_per_tonne_co2 = e['cost_ccs'] / total_co2_abated if total_co2_abated > 0 else float('inf')
        

        kpis = {
            'LCOH_full_system_USD_per_kg': lcoh_full_system / 1000,
            'LCOH_h2_system_USD_per_kg': lcoh_h2_system / 1000,
            'LCOH_ch4_system_USD_per_kg': lcoh_ch4_system / 1000,
            'Total_CO2_Abated_tonnes_yr': total_co2_abated,
            'Net_Cost_of_Abatement_USD_per_tonne_CO2': cost_of_abatement_per_tonne_co2,
            'Net_H2_system_cost_per_unit_H2_USD_per_kg': net_h2_system_cost_per_tonne_h2 / 1000,
            'Net_CH4_system_cost_per_unit_H2_USD_per_kg': net_ch4_system_cost_per_tonne_h2 / 1000,
            'Net_CH4_system_cost_per_unit_CH4_USD_per_kg': net_ch4_system_cost_per_tonne_ch4 / 1000,
            'Net_system_cost_per_unit_H2_USD_per_kg': net_system_cost_per_tonne / 1000,
            'Cost_of_Abatement_USD_per_kg_H2': cost_of_abatement_per_tonne_h2 / 1000,
            'Capture_Cost_USD_per_tonne_CO2': capture_cost_per_tonne_co2,
            
        }

        print(f"    Levelized Cost of Hydrogen over the Full System (LCOH): ${kpis['LCOH_full_system_USD_per_kg']:.2f} / kg")
        print(f"    Levelized Cost of Hydrogen over the H2 System (LCOH): ${kpis['LCOH_h2_system_USD_per_kg']:.2f} / kg")
        print(f"    Levelized Cost of Hydrogen over the CH4 System (LCOH): ${kpis['LCOH_ch4_system_USD_per_kg']:.2f} / kg")
        print(f"    Total CO2 Abated: {kpis['Total_CO2_Abated_tonnes_yr']:,.0f} tonnes/year")
        print(f"    Net Cost of Abatement Per tonne CO2: ${kpis['Net_Cost_of_Abatement_USD_per_tonne_CO2']:.2f} / tonne CO2")
        print(f"    Net H2 System Cost per kg H2: ${kpis['Net_H2_system_cost_per_unit_H2_USD_per_kg']:.2f} / kg H2")
        print(f"    Net CH4 System Cost per kg CH4: ${kpis['Net_CH4_system_cost_per_unit_CH4_USD_per_kg']:.2f} / kg CH4")
        print(f"    Net System Cost per kg H2: ${kpis['Net_system_cost_per_unit_H2_USD_per_kg']:.2f} / kg H2")
        print(f"    Cost of Abatement per kg H2: ${kpis['Cost_of_Abatement_USD_per_kg_H2']:.2f} / kg H2")
        #print(f"    Cost of Abatement per tonne CO2: ${kpis['Cost_of_Abatement_USD_per_tonne_CO2']:.2f} / tonne CO2")
        print(f"    Capture Cost per tonne CO2: ${kpis['Capture_Cost_USD_per_tonne_CO2']:.2f} / tonne CO2")
   
        return kpis

    

    def perform_gap_analysis(
        self,
        ch4_pipes_df=None,
        existing_pipelines_gdf=None,
        buffer_distance_km=10,
        nodes_data=None,
        save_path=None
    ):
        """
        Compares the model's optimal greenfield pipeline network against existing infrastructure.
        Uses a robust reprojection method for accurate buffering.

        Args:
            model_ch4_pipes_df (pd.DataFrame): DataFrame of CH4 pipelines built by the model.
            existing_pipelines_gdf (gpd.GeoDataFrame): GeoDataFrame of real-world pipelines (in EPSG:4326).
            nodes_df (pd.DataFrame): DataFrame with coordinates for all nodes (in EPSG:4326).
            buffer_distance_km (int): The width of the corridor to check for alignment (in km).

        Returns:
            gpd.GeoDataFrame: The model's pipelines, classified as 'Aligned' or 'Gap'.
        """
        print("=====================================================")
        print("   PERFORMING INFRASTRUCTURE GAP ANALYSIS")
        print("=====================================================")
        
        if ch4_pipes_df is None:
            model_ch4_pipes_df = self.ch4_pipes_df
        else:
            model_ch4_pipes_df = ch4_pipes_df
            
        if existing_pipelines_gdf is None:
            existing_pipelines_gdf = self.existing_pipelines_gdf
        else:
            existing_pipelines_gdf = existing_pipelines_gdf

        if nodes_data is None:
            nodes_df = self.node_data
        else:
            nodes_df = nodes_data

        if model_ch4_pipes_df.empty:
            print("Model did not build any CH4 pipelines. No gap analysis to perform.")
            return None

        # --- 1. Convert Model Results to a GeoDataFrame (in EPSG:4326). ---
        
        
        geometries = []
      
        for _, row in model_ch4_pipes_df.iterrows():
            start_point = nodes_df.loc[row['From_Node_ID']]   #, ['Longitude', 'Latitude']]
            end_point = nodes_df.loc[row['To_Node_ID']]   #, ['Longitude', 'Latitude']]
            #geometries.append(LineString([start_point, end_point]))
            geometries.append(LineString([(start_point['Longitude'], start_point['Latitude']), 
                                      (end_point['Longitude'], end_point['Latitude'])]))
            
        
        model_pipes_gdf = gpd.GeoDataFrame(model_ch4_pipes_df, geometry=geometries, crs="EPSG:4326")
        
        """
        try:
            geometries = [
                LineString([
                    (nodes_df.loc[row['From_Node_ID'], 'Longitude'], nodes_df.loc[row['From_Node_ID'], 'Latitude']),
                    (nodes_df.loc[row['To_Node_ID'], 'Longitude'], nodes_df.loc[row['To_Node_ID'], 'Latitude'])
                ]) for _, row in model_ch4_pipes_df.iterrows()
            ]
            model_pipes_gdf = gpd.GeoDataFrame(model_ch4_pipes_df, geometry=geometries, crs="EPSG:4326")
        except KeyError as e:
            print(f"  - ERROR: A Node ID was not found in the nodes_df: {e}. Aborting gap analysis.")
            return None
        """
        
        # --- 2. Re-project both GeoDataFrames to a Projected CRS for accurate buffering ---
        # We use World Eckert IV (EPSG:54012) as it's suitable for global/regional analysis in meters.
        eckert_iv_proj_str = "+proj=eck4 +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
        print(f"  -> Re-projecting data to EPSG:54012 for accurate buffering in meters...")
        #projected_model_pipes = model_pipes_gdf.to_crs("EPSG:54012")
        #projected_existing_pipes = existing_pipelines_gdf.to_crs("EPSG:54012")
        projected_model_pipes = model_pipes_gdf.to_crs(eckert_iv_proj_str)
        projected_existing_pipes = existing_pipelines_gdf.to_crs(eckert_iv_proj_str)

        # --- 2. Create Buffer Zones around Existing Pipelines ---
        # Create buffer zones in meters
        
        buffer_in_meters = buffer_distance_km * 1000
        
        projected_existing_pipes['buffer'] = projected_existing_pipes.geometry.buffer(buffer_in_meters)
        corridor_polygon = projected_existing_pipes['buffer'].unary_union   #union.all()
        
        """""
        # Convert buffer distance from km to degrees (approximate)
        # 1 degree latitude is approx. 111 km
        buffer_in_degrees = buffer_distance_km / 111.0
        
        existing_pipelines_gdf['buffer'] = existing_pipelines_gdf.geometry.buffer(buffer_in_degrees)
        
        # Merge all individual buffers into one large MultiPolygon
        corridor_polygon = existing_pipelines_gdf['buffer'].unary_union
        """
        
        # --- 3. Classify Each Greenfield Pipeline ---
        # Use projected data for classification
        classification = []
        for _, pipe in projected_model_pipes.iterrows():
             # Get the total length of the pipe in KILOMETERS from our pre-calculated column
            total_length_km = pipe['Length_km']
            
            # Handle the edge case of a zero-length pipe gracefully
            if total_length_km < 1e-6: # Use a small tolerance for floating point issues
                classification.append("Invalid_Zero_Length")
                continue
            
            # Check how much of the new pipeline's length intersects with the existing corridors
            intersection = pipe.geometry.intersection(corridor_polygon)
            intersection_length_m = intersection.length # Length in meters
            
             # Convert intersection length to KILOMETERS
            intersection_length_km = intersection_length_m / 1000.0
            
            # We classify as "Aligned" if more than 50% of its length is within a corridor
            #if (intersection.length / pipe.geometry.length) > 0.5:
            if (intersection_length_km / total_length_km) > 0.5:
                classification.append("Aligned")
            else:
                classification.append("Gap")
                
        # Add the classification back to the original GeoDataFrame (with Lat/Lon)
                
        model_pipes_gdf['Classification'] = classification
        
        print("\n--- Gap Analysis Summary ---")
        print(model_pipes_gdf['Classification'].value_counts())

        # --- 4. Visualization ---
        fig, ax = plt.subplots(1, 1, figsize=(12, 12))
        
        # Plot existing pipelines in a light, background color
        existing_pipelines_gdf.plot(ax=ax, color='gray', linewidth=1.5, linestyle='--', label='Existing Infrastructure')
        
        # Plot the classified greenfield pipelines
        aligned_pipes = model_pipes_gdf[model_pipes_gdf['Classification'] == 'Aligned']
        gap_pipes = model_pipes_gdf[model_pipes_gdf['Classification'] == 'Gap']
        
        if not aligned_pipes.empty:
            aligned_pipes.plot(ax=ax, color='blue', linewidth=2.5, label='Model-Built (Aligned with Existing)')
            
        if not gap_pipes.empty:
            gap_pipes.plot(ax=ax, color='red', linewidth=3, linestyle='-', label='Model-Built (New Corridor / GAP)')

        # Plot the nodes for context
        #nodes_df_gdf = gpd.GeoDataFrame(nodes_df, geometry=[Point(xy) for xy in zip(nodes_df['Longitude'], nodes_df['Latitude'])])
        nodes_df_gdf = gpd.GeoDataFrame(nodes_df, geometry=gpd.points_from_xy(nodes_df.Longitude, nodes_df.Latitude), crs="EPSG:4326")
        nodes_df_gdf.plot(ax=ax, color='black', markersize=5)

        plt.title("Greenfield Network vs. Existing Infrastructure Gap Analysis")
        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        plt.legend()
        plt.show()
        
        # --- 5. Save Results ---
        if save_path:
            model_pipes_gdf.to_file(save_path, driver='GPKG') # Saves as a GeoPackage
            print(f"  -> Gap analysis results saved to {save_path}")
            
            # save the figure as well
            fig.savefig(save_path.replace('.gpkg', '.png'), dpi=300)
            print(f"  -> Gap analysis figure saved to {save_path.replace('.gpkg', '.png')}")

        return model_pipes_gdf
    
    # (This would be a new method inside your ResultsAnalyzer class)



    def analyze_commercial_opportunities(self, classified_model_pipes_gdf, existing_pipelines_gdf, proximity_threshold_km=5):
        """
        Analyzes model-built pipelines to identify commercial opportunities
        with existing infrastructure operators.

        1. Identifies the owners of 'Aligned' corridors.
        2. For 'Gap' pipelines, finds the nearest 'Existing' pipeline to create
        potential injection/interconnection agreements.
        """
        print("\n=====================================================")
        print("   ANALYZING COMMERCIAL & INTERCONNECTION OPPORTUNITIES")
        print("=====================================================")
        
        # --- 0. SETUP: Re-project all data to a consistent projected CRS for accurate analysis ---
        proj_str = "+proj=eck4 +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
        
        print("  -> Re-projecting data to a meter-based CRS for accurate spatial analysis...")
        projected_model_pipes = classified_model_pipes_gdf.to_crs(proj_str)
        projected_existing_pipes = existing_pipelines_gdf.to_crs(proj_str)

        buffer_in_meters = proximity_threshold_km * 1000

        # --- 1. Ownership Analysis of Aligned Corridors ---
        
        #aligned_pipes = classified_model_pipes_gdf[classified_model_pipes_gdf['Classification'] == 'Aligned']
        aligned_pipes_proj = projected_model_pipes[projected_model_pipes['Classification'] == 'Aligned']
        
        # Create buffers around the EXISTING pipes
        #projected_existing_pipes['buffer'] = projected_existing_pipes.geometry.buffer(buffer_in_meters)
        
        
        """"
        # We need to find which existing pipes these aligned pipes are close to.
        # We can do this with a spatial join based on the buffer.
        # Note: This requires re-creating the buffer from the previous step.
        
        buffer_in_degrees = proximity_threshold_km / 111.0
        existing_pipelines_gdf['buffer'] = existing_pipelines_gdf.geometry.buffer(buffer_in_degrees)
        """
        
        # Spatial join: find which existing pipes intersect with our aligned model pipes.
        # Use the default intersection check.
        #aligned_opportunities = gpd.sjoin(aligned_pipes_proj, projected_existing_pipes[['PrimaryOwner', 'capacity_tonnes_per_year', 'buffer']], how="left", predicate="intersects")
        # Create a new GeoDataFrame for the join, explicitly setting the 'buffer' as the geometry.
        # This ensures the right-hand side of the join is a valid GeoDataFrame.
        
        join_gdf = gpd.GeoDataFrame(projected_existing_pipes, geometry=projected_existing_pipes.geometry.buffer(buffer_in_meters), crs=proj_str)
        
        
        #join_gdf = gpd.GeoDataFrame(
        #    projected_existing_pipes[['PrimaryOwner', 'capacity_tonnes_per_year']],
        #    geometry=projected_existing_pipes['buffer'],
        #    crs=proj_str
        #)
        
        # Perform the spatial join. Now both left and right have an active geometry column.
        aligned_opportunities = gpd.sjoin(
            aligned_pipes_proj, 
            join_gdf, 
            how="left", 
            predicate="intersects"
        )
    
        print("\n--- Ownership of Strategically Aligned Corridors ---")
        if not aligned_opportunities.empty:
            # Group by the owner of the existing pipeline and sum the flow our model wants to send
            #owner_summary = aligned_opportunities.groupby('PrimaryOwner')['Flow_tonnes_yr'].sum().sort_values(ascending=False)
            owner_summary = aligned_opportunities.drop_duplicates(subset=['From_Node_ID', 'To_Node_ID', 'PrimaryOwner']).groupby('PrimaryOwner')['Flow_tonnes_yr'].sum().sort_values(ascending=False)
            print("Model-proposed flow (tonnes/year) along corridors owned by:")
            print(owner_summary)
        else:
            print("No aligned corridors found.")
            
        # --- 2. Proximity Analysis for Gap Pipelines ---
        
        #gap_pipes = classified_model_pipes_gdf[classified_model_pipes_gdf['Classification'] == 'Gap']
        gap_pipes_proj = projected_model_pipes[projected_model_pipes['Classification'] == 'Gap']
        
        print("\n--- Potential Interconnection Opportunities for 'Gap' Pipelines ---")
        
        interconnection_opportunities = []
        
        # Create a single object of all existing pipelines for efficient searching
        all_existing_lines = existing_pipelines_gdf.geometry.unary_union
        
        for _, gap_pipe in gap_pipes_proj.iterrows():
            
            # Now, iterate through each existing pipeline to check for proximity
            for _, existing_pipe in projected_existing_pipes.iterrows():
                
                
                # Calculate the minimum distance between the two line geometries
                # This is the most robust way to check for proximity or intersection.
                distance_meters = gap_pipe.geometry.distance(existing_pipe.geometry)
            
                # Find the nearest point on the *entire existing network* to our new pipeline's geometry
                #nearest_geom_on_existing, nearest_geom_on_gap = nearest_points(all_existing_lines, gap_pipe.geometry)
                
                # Calculate the distance. We need to do this in a projected CRS for accuracy.
                
                """"
                # This is a simplified haversine distance for demonstration.
                dist_km = haversine(
                    (nearest_geom_on_existing.y, nearest_geom_on_existing.x),
                    (nearest_geom_on_gap.y, nearest_geom_on_gap.x),
                    unit='km'
                )
                """
                
                # The distance is now a simple geometric property in meters
                #dist_meters = nearest_geom_on_gap.distance(nearest_geom_on_existing)
                #dist_km = dist_meters / 1000.0
            
                #if dist_km <= proximity_threshold_km:
                    # We found a potential interconnection point! Now find the specific pipeline.
                    # Find which existing pipeline contains this nearest point.
                    # target_pipe_series = projected_existing_pipes[projected_existing_pipes.geometry.intersects(nearest_geom_on_existing.buffer(1))]
                
                if distance_meters <= buffer_in_meters:
                    # We have found a proximate existing pipeline!
                    
                    # Get original (unprojected) info for reporting
                    original_gap_pipe_info = classified_model_pipes_gdf.loc[gap_pipe.name]
                    target_pipe_info = existing_pipelines_gdf.loc[existing_pipe.name]
                
                    #if not target_pipe_series.empty:
                        # Get original (unprojected) info for reporting
                        #original_gap_pipe_info = classified_model_pipes_gdf.loc[gap_pipe.name]
                        #target_pipe_info = existing_pipelines_gdf.loc[target_pipe_series.index[0]]
                        
                        #target_pipe_info = target_pipe_series.iloc[0]
                        
                    
                    model_flow = original_gap_pipe_info['Flow_tonnes_yr']
                    existing_capacity = target_pipe_info['capacity_tonnes_per_year']
                    
                    # Check if the existing pipeline has enough capacity to handle the model's proposed flow.
                    # We add a small tolerance (1%) to avoid issues with floating point equality.
                    has_sufficient_capacity = (model_flow <= existing_capacity * 1.01)
                    
                    opportunity = {
                        "Model_Pipe_From": original_gap_pipe_info['From_Node_ID'],
                        "Model_Pipe_To": original_gap_pipe_info['To_Node_ID'],
                        "Model_Flow_tonnes_yr": original_gap_pipe_info['Flow_tonnes_yr'],
                        "Proximity_km": distance_meters / 1000.0,
                        "Intersects_With_Pipeline": target_pipe_info['PipelineName'],
                        "Existing_Pipeline_Owner": target_pipe_info['PrimaryOwner'],
                        "Existing_Pipeline_Capacity_t_yr": target_pipe_info['capacity_tonnes_per_year'],
                        "Sufficient_Capacity": has_sufficient_capacity
                    }
                    interconnection_opportunities.append(opportunity)

        if interconnection_opportunities:
            opp_df = pd.DataFrame(interconnection_opportunities).drop_duplicates()
            # Sort by proximity and whether there's enough capacity
            opp_df.sort_values(['Sufficient_Capacity', 'Proximity_km'], ascending=[False, True], inplace=True)
        
            print(f"Found {len(opp_df)} potential interconnection points within {proximity_threshold_km} km:")
            
            # Display key columns
            print(opp_df[[
                'Model_Pipe_From', 'Model_Pipe_To', 'Model_Flow_tonnes_yr', 
                'Proximity_km', 'Intersects_With_Pipeline', 'Existing_Pipeline_Owner', 'Existing_Pipeline_Capacity_t_yr', 'Sufficient_Capacity'
            ]])
        else:
            print(f"No 'Gap' pipelines found within {proximity_threshold_km} km of the existing network.")
            print("   - Consider adjusting the proximity threshold or reviewing the existing pipeline data.")
        return pd.DataFrame(interconnection_opportunities)