# src/analysis.py


import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

class ResultsAnalyzer_Old:
    """
    A class to process, analyze, and visualize the results from the hydrogen network optimization model.
    """
    def __init__(self, prod_df, h2_pipes_df, ch4_pipes_df, summary_economics, node_data, scenario_params):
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
        self.params = scenario_params
        self.scenario_name = scenario_params.get('name', 'Unnamed_Scenario')

    def plot_network_map(self, save_path=None):
        """Generates an interactive geospatial map of the optimal network."""
        print("  -> Generating network map...")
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
            measure=["absolute", "relative", "relative", "relative", "relative", "total"],
            x=[
                "Total Revenue", "Production Cost", "H2 Network Cost", 
                "CH4 Network Cost", "Methane Feedstock Cost", "Final Net Profit"
            ],
            textposition="outside",
            text=[f"${v/1e9:.2f}B" for v in [e['revenue'], -e['cost_prod'], -e['cost_h2_net'], -e['cost_ch4_net'], -e['cost_feedstock'], e['profit']]],
            y=[e['revenue'], -e['cost_prod'], -e['cost_h2_net'], -e['cost_ch4_net'], -e['cost_feedstock'], e['profit']],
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
        
        if total_h2 < 1:
            print("    No production, KPIs are not applicable.")
            return {}

        # 1. Levelized Cost of Hydrogen (LCOH)
        crf = (discount_rate * (1 + discount_rate)**lifetime_years) / ((1 + discount_rate)**lifetime_years - 1)
        total_capex = e['cost_h2_net_build'] + e['cost_ch4_net_build']
        total_annual_cost = (total_capex * crf) + e['cost_prod'] + e['cost_h2_net_var'] + e['cost_ch4_net_var'] + e['cost_feedstock']
        lcoh = total_annual_cost / total_h2
        
        # 2. Total CO2 Abated
        total_co2_abated = total_h2 * self.params['co2_per_h2_prod'] * self.params['capture_rate']
        
        # 3. Cost of CO2 Abatement
        # This is the net cost to the system divided by the CO2 abated.
        net_system_cost = total_annual_cost - e['revenue']
        cost_of_abatement = net_system_cost / total_co2_abated if total_co2_abated > 0 else float('inf')

        kpis = {
            'LCOH_USD_per_kg': lcoh / 1000,
            'Total_CO2_Abated_tonnes_yr': total_co2_abated,
            'Cost_of_Abatement_USD_per_tonne_CO2': cost_of_abatement
        }

        print(f"    Levelized Cost of Hydrogen (LCOH): ${kpis['LCOH_USD_per_kg']:.2f} / kg")
        print(f"    Total CO2 Abated: {kpis['Total_CO2_Abated_tonnes_yr']:,.0f} tonnes/year")
        print(f"    Net Cost of Abatement: ${kpis['Cost_of_Abatement_USD_per_tonne_CO2']:.2f} / tonne CO2")
        
        return kpis