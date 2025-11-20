import rasterio
import numpy as np
import os
import re

# Folder where 13 single-band TIFF files are located
folder_path = 'Browser_images\Browser_images'

# Sentinel-2 band identifiers corresponding to your expected order
band_ids = [
    'B01', 'B02', 'B03', 'B04', 'B05',
    'B06', 'B07', 'B08', 'B8A', 'B09',
     'B11', 'B12'
]

# Helper: find a file whose name contains the band ID (case-insensitive)
def find_band_file(band_id, folder):
    for fname in os.listdir(folder):
        if re.search(rf'{band_id}', fname, re.IGNORECASE):
            return os.path.join(folder, fname)
    return None

# Map band IDs to their corresponding file paths
band_paths = []
for band_id in band_ids:
    path = find_band_file(band_id, folder_path)
    if path is None:
        raise FileNotFoundError(f"Could not find file for band {band_id} in folder {folder_path}")
    band_paths.append(path)

print("Found band files:")
for b, p in zip(band_ids, band_paths):
    print(f"{b}: {p}")



band_arrays = []
for p in band_paths:
    with rasterio.open(p) as src:
        band_arrays.append(src.read(1))


multi_band_array = np.stack(band_arrays, axis=0)


with rasterio.open(band_paths[0]) as src0:
    profile = src0.profile
profile.update(count=len(band_ids), dtype=multi_band_array.dtype)


output_path = 'combined_13bands.tif'
with rasterio.open(output_path, 'w', **profile) as dst:
    dst.write(multi_band_array)

print(f"Combined 13-band TIFF saved to {output_path}")
