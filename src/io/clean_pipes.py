import pandas as pd
import geopandas as gpd
import numpy as np
import re




class PipeCleaner:
    """A class to clean and prepare pipeline data for analysis."""
    def __init__(self, geojson_path, country='Nigeria', bbox=None):
        self.geojson_path = geojson_path
        self.bbox = bbox
     
        if not country:
            # SET DEFAULT COUNTRY
            country = 'Nigeria'
            self.country = 'Nigeria'
            
        # otherwise else continue with provided country
        else:
            self.country = country
            

    def valid_bbox(self,bbox=None):
        
        if bbox is None: 
            bbox = self.bbox
            if bbox is None:
                return False
        try:
            minx, miny, maxx, maxy = map(float, bbox)
        except Exception:
            return False
        finite = np.isfinite([minx, miny, maxx, maxy]).all()
        return finite and (maxx > minx) and (maxy > miny)



    def extract_qualifying_data(self):
        """
        Cleans critical fields like Capacity and Owner,
        and prepares it for the optimization model.
        
        """
        

        # --- 1. Filter by Status ---
        # We will only model pipelines that are 'operating' or 'under construction' for the base case.
        # 'Proposed' or 'cancelled' pipelines can be used in other scenarios.
        gdf = self.gdf.copy(deep=True)
        active_statuses = ['operating', 'construction']
        gdf = gdf[gdf['Status'].isin(active_statuses)].copy()
        self.gdf = gdf
        #print(f"      - Filtered for active statuses. Kept {len(gdf)} segments.")

        
    def parse_capacity(self, row):
        """Parse and standardize capacities from the rows."""
        # Function to handle 'CapacityBcm/y' which is already numeric but might be a string
        
         # 1. Define the conversion factor
        CH4_DENSITY_KG_PER_M3 = 0.68
        TONNES_PER_KG = 1 / 1000
        M3_PER_BCM = 1e9
        CONVERSION_FACTOR_BCM_TO_TONNES = M3_PER_BCM * CH4_DENSITY_KG_PER_M3 * TONNES_PER_KG # = 680,000
        
        
        try:
            # The GEM data is usually clean, but handle potential '--' or empty strings
            capacity_bcm = float(row['CapacityBcm/y'])
            if pd.isna(capacity_bcm):
                return np.nan
            # Convert Bcm/y to tonnes/year
            # 1 Bcm/y gas ~= 0.73 million tonnes/year
            return capacity_bcm * CONVERSION_FACTOR_BCM_TO_TONNES
        except (ValueError, TypeError):
            # If 'CapacityBcm/y' fails, fall back to estimating from Diameter
            pass
        
        
        # Fallback logic: Estimate from Diameter if CapacityBcm/y is not usable
        if isinstance(row['Diameter'], str):
            diameters = re.findall(r'\d+', row['Diameter'])
            if diameters:
                max_diameter_in = max(map(int, diameters))
                # Heuristic: Capacity (tonnes/yr) ~= Diameter (in)^2 * 10000
                return (max_diameter_in ** 2) * 10000
        
        return np.nan # Return NaN if no capacity can be determined
        
    def apply_capacity_parsing(self):
        gdf = self.gdf.copy(deep=True)
        """Apply capacity parsing to the GeoDataFrame."""
        gdf['capacity_tonnes_per_year'] = gdf.apply(self.parse_capacity, axis=1)
        self.gdf = gdf

        return gdf

    # Handle missing capacities by estimating from Diameter
    def estimate_capacity_from_diameter(self, row):
        if pd.isna(row['capacity_tonnes_per_year']) and isinstance(row['Diameter'], str):
            # Use regex to find the largest diameter listed (e.g., "48" from "48, 56")
            diameters = re.findall(r'\d+', row['Diameter'])
            if diameters:
                max_diameter_in = max(map(int, diameters))
                # Simple heuristic: Capacity (tonnes/yr) ~= Diameter (in)^2 * 10000
                # This is a placeholder for a more rigorous engineering formula (e.g., Weymouth)
                return (max_diameter_in ** 2) * 10000
        return row['capacity_tonnes_per_year']
    

    def apply_capacity_estimation(self):
        gdf = self.gdf.copy(deep=True)
        gdf['capacity_tonnes_per_year'] = gdf.apply(self.estimate_capacity_from_diameter, axis=1)

        # Drop any pipelines where we still couldn't determine a capacity
        original_count = len(gdf)
        gdf.dropna(subset=['capacity_tonnes_per_year'], inplace=True)
        #print(f"      - Cleaned and estimated capacity. Removed {original_count - len(gdf)} segments with no capacity info.")
        self.gdf = gdf
        return gdf


    def parse_owner(self, parent_string):
        """Parse the 'Parent' string to determine the primary owner, clean and standardize operator names."""
        if not isinstance(parent_string, str) or '%' not in parent_string:
            return "Unknown" # Default owner
        
        # Find the owner with the largest percentage
        owners = parent_string.split(';')
        max_share = -1
        primary_owner = "Unknown"
        
        for owner in owners:
            match = re.search(r'\[([\d.]+)%\]', owner)
            if match:
                share = float(match.group(1))
                if share > max_share:
                    max_share = share
                    # Extract the company name before the bracket
                    name_match = re.match(r'^(.*?)\s*\[', owner.strip())
                    if name_match:
                        primary_owner = name_match.group(1).strip()

        # Standardize major operator names
        if 'NNPC' in primary_owner or 'Nigerian Gas' in primary_owner:
            return "NNPC"
        if 'Shell' in primary_owner:
            return "Shell"
        # ... add more rules for other major IOCs ...
        return primary_owner
    
    def apply_owner_parsing(self):
        gdf = self.gdf.copy(deep=True)

        gdf['PrimaryOwner'] = gdf['Parent'].apply(self.parse_owner)
        #print(f"      - Parsed and standardized primary owners.")
        self.gdf = gdf
        return gdf

    def finalize_cleaned_data(self):
        gdf = self.gdf.copy(deep=True)
        
        # Ensure CRS is correct
        if gdf.crs != "EPSG:4326":
            #print("      - WARNING: Re-projecting final data to EPSG:4326.")
            gdf = gdf.to_crs("EPSG:4326")
            
        #print(f"   - SUCCESS: Prepared {len(gdf)} existing gas pipeline segments for the model.")
        self.gdf = gdf
        return gdf

    def clean_and_prepare_nigeria_pipelines(self, geojson_path=None, bbox=None):
        self.geojson_path = geojson_path if geojson_path is not None else self.geojson_path
        self.bbox = bbox if bbox is not None else self.bbox
        
        #print("   -> Loading and cleaning Nigeria pipeline infrastructure data...")
        
        #try:
            
            #existing_pipelines_gdf = read_vector_safe(geojson_path, bbox=bbox)
            # normalize geometry CRS to 4326
            
            #if getattr(existing_pipelines_gdf, 'crs', None) and existing_pipelines_gdf.crs.to_string() != 'EPSG:4326':
                #existing_pipelines_gdf = existing_pipelines_gdf.to_crs("EPSG:4326")
        #except Exception:
            #existing_pipelines_gdf = None
        
        
        try:
            #gdf = gpd.read_file(self.geojson_path)
            if self.valid_bbox(bbox):
                gdf = gpd.read_file(self.geojson_path, bbox=bbox)
            else:
                gdf = gpd.read_file(self.geojson_path)

            # normalize geometry CRS to 4326
            if getattr(gdf, 'crs', None) and gdf.crs.to_string() != 'EPSG:4326':
                gdf = gdf.to_crs("EPSG:4326")
                
            if self.country and 'Country' in gdf.columns:
               gdf = gdf[gdf['Country'] == self.country].copy()
            
            #print(f"      - Loaded {len(gdf)} pipeline segments from GeoJSON.")
        except Exception as e:
            print(f"      - FATAL ERROR: Could not read GeoJSON file: {e}")
            return None

        self.gdf = gdf
        gdf = self.extract_qualifying_data()
        gdf = self.apply_capacity_parsing()
        gdf = self.apply_capacity_estimation()
        gdf = self.apply_owner_parsing()
        gdf = self.finalize_cleaned_data()
        # save cleaned data as geojson for future use
        cleaned_geojson_path = geojson_path.replace('.geojson', '_cleaned.geojson')
        gdf.to_file(cleaned_geojson_path, driver='GeoJSON')
        self.gdf = gdf
        #print(f"      - Saved cleaned pipeline data to {cleaned_geojson_path}.")
        
        #print("   - FULL EXISTING PIPELINE CLEANING COMPLETE.")   
        return gdf