import geopandas as gpd
import json # To inspect features if needed
import time

def extract_country_pipelines(global_geojson_path, country_name, output_geojson_path):
    """
    Reads a large global GeoJSON file of pipelines, extracts features
    related to a specific country, and saves them to a new, smaller GeoJSON file.

    Args:
        global_geojson_path (str): The file path to the large, original GeoJSON file.
        country_name (str): The name of the country to filter for (e.g., "Nigeria").
        output_geojson_path (str): The file path to save the new, filtered GeoJSON.
    """
    print("=====================================================")
    print(f"   Starting Pipeline Extraction for: {country_name}")
    print("=====================================================")
    
    start_time = time.time()
    
    try:
        # It's often more memory-efficient to read the raw JSON and then
        # construct the GeoDataFrame from a filtered list of features.
        print(f"\n[1] Reading raw GeoJSON file from: {global_geojson_path}...")
        with open(global_geojson_path, 'r') as f:
            data = json.load(f)
        
        print(f"   - Successfully loaded {len(data['features'])} total features globally.")

        # --- 2. Filter the features based on the 'Countries' property ---
        print(f"\n[2] Filtering for features containing '{country_name}'...")
        
        nigeria_features = []
        for feature in data['features']:
            # Access the properties dictionary for each feature
            properties = feature.get('properties', {})
            
            # Check the 'Countries' field. Use .get() for safety in case the field is missing.
            countries_str = properties.get('Countries', '')
            
            if countries_str and country_name in countries_str:
                nigeria_features.append(feature)
        
        print(f"   - Found {len(nigeria_features)} features related to {country_name}.")

        if not nigeria_features:
            print("   - WARNING: No features found for the specified country. Exiting.")
            return

        # --- 3. Create a new GeoJSON structure for the filtered data ---
        print("\n[3] Creating new GeoJSON structure...")
        
        # Reconstruct a valid GeoJSON FeatureCollection
        nigeria_geojson = {
            "type": "FeatureCollection",
            "crs": data.get('crs'), # Preserve the original Coordinate Reference System
            "features": nigeria_features
        }

        # --- 4. Save the new, smaller GeoJSON file ---
        print(f"\n[4] Saving filtered data to: {output_geojson_path}...")
        with open(output_geojson_path, 'w') as f:
            json.dump(nigeria_geojson, f)

        # --- 5. (Optional but Recommended) Validate the new file with GeoPandas ---
        print("\n[5] Validating the newly created file...")
        nigeria_gdf = gpd.read_file(output_geojson_path)
        print(f"   - SUCCESS: Validated GeoDataFrame created with {len(nigeria_gdf)} pipeline segments.")
        print(f"   - CRS of new file: {nigeria_gdf.crs}")
        
        end_time = time.time()
        print(f"\nExtraction complete in {end_time - start_time:.2f} seconds.")

    except FileNotFoundError:
        print(f"  - FATAL ERROR: The file was not found at '{global_geojson_path}'")
    except Exception as e:
        print(f"  - FATAL ERROR: An unexpected error occurred: {e}")


# --- HOW TO USE ---
if __name__ == "__main__":
    # Define the path to your large, original GeoJSON file
    # You will need to download this file and place it in a 'geodata' directory
    global_file = "geodata/GEM-GGIT-Gas-Pipelines-2024-12.geojson" 

    # Define the path for your new, smaller output file
    output_file = "geodata/nigeria_gas_pipelines.geojson"

    # Define the country you want to extract
    country_to_extract = "Nigeria"

    # Run the extraction process
    extract_country_pipelines(
        global_geojson_path=global_file,
        country_name=country_to_extract,
        output_geojson_path=output_file
    )