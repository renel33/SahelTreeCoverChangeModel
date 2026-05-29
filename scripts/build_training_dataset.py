import rasterio
import numpy as np
import os
import geopandas as gpd
import glob
from concurrent.futures import ProcessPoolExecutor
import tqdm
import pickle


def read_tif(tif):
    with rasterio.open(tif) as src:
        return src.read((1,2,3,4,5,6,7))
    

def read_rasters(all_fps, chunk_size):
    with ProcessPoolExecutor(32) as executor:
        for i in range(0, len(all_fps), chunk_size):
            chunk_fps = all_fps[i:i+chunk_size]
            chunk_data = list(executor.map(read_tif, chunk_fps))
            yield chunk_data
            

if __name__ == "__main__":
    in_dir = "/mnt/sdc/combined_training"
    chunk_size = 1000

    all_fps = []
    for utm in os.listdir(in_dir):
        image_dir = os.path.join(in_dir, utm)
        files = glob.glob(image_dir + "/*.tif")
        all_fps.extend(files)
    print(len(all_fps))

    with open(f"/home/rene1337/RSCPH/vegetation_mask_model/all_fps_{len(all_fps)}.pkl", "wb") as f:
        pickle.dump(all_fps, f)
        
    chunk_gen = read_rasters(all_fps, chunk_size)
    
    iqrs = []
    medians = []
    for chunk in tqdm.tqdm(chunk_gen, total=len(all_fps)//chunk_size):
        chunk = [image[:, 0:128, 0:128] for image in chunk]
        chunk = np.array(chunk)
        medians.append(np.median(chunk, axis=(0, 2, 3)))
        iqrs.append(np.subtract(*np.percentile(chunk, [75, 25], axis=(0, 2, 3))))
        

    median = np.array(medians).mean(axis=0)
    iqr = np.array(iqrs).mean(axis=0)

    print(median)
    print(iqr)
    
    np.save(f"/home/rene1337/RSCPH/vegetation_mask_model/median_{len(all_fps)}.npy", median)
    np.save(f"/home/rene1337/RSCPH/vegetation_mask_model/iqr_{len(all_fps)}.npy", iqr)