import matplotlib.pyplot as plt
import numpy as np
import rsa
import torch
import rasterio
import os
import glob
import tqdm


def make_prediction(model, raster):
    # set model to evaluation mode
    model.eval()
    # turn off gradient tracking
    with torch.no_grad():
        raster = np.expand_dims(raster, 0)
        raster = torch.tensor(raster).float().to("cuda")
        
        pred = model(raster)
        pred = torch.clamp(pred, min=0)
        pred = pred.cpu().numpy().squeeze(0)

    return pred


def write_prediction(pred, image_path, out_path, prediction_prefix=""):
    with rasterio.open(image_path) as src:
        out_meta = src.meta.copy()
        out_meta.update({"count": 2, "dtype": "float32", "driver": "GTiff"})
        with rasterio.open(out_path, "w", **out_meta) as out:
            out.write(pred)
            
            
def normalise_raster(raster, median, iqr):
    cloud_mask = raster[-1]
    spectral_bands = raster[:-1]
    norm_raster = (spectral_bands - median.reshape(7, 1, 1))/iqr.reshape(7, 1, 1)
    scaled_raster = (norm_raster - np.min(norm_raster)) / (np.max(norm_raster) - np.min(norm_raster))
    raster = np.concatenate((scaled_raster, np.expand_dims(cloud_mask, axis=0)), axis=0)
    return raster


def read_raster(image_path, median, iqr, normalize=True):
    with rasterio.open(image_path) as src:
        raster = src.read().astype(np.float32)
        mask = np.where(raster[:-1, :, :]==0, 0, 1).min(axis=0)
        if normalize:
            raster = normalise_raster(src.read(), median, iqr)
        #raster = np.expand_dims(raster, 0)
        return raster, mask
    

def split_raster(raster, split=0.5, overlap=0.10):
    channels, height, width = raster.shape
    tile_size = int(height * split)
    overlap = int(tile_size * overlap)
    stride = tile_size - overlap
    tiles = []
    positions = []
    for y in range(0, height, stride):
        for x in range(0, width, stride):
            tile = raster[:, y:y+tile_size, x:x+tile_size]
            tiles.append(tile)
            positions.append((y, x))
    return tiles, positions

def recombine_raster(tiles, positions, original_shape):
    channels, height, width = original_shape
    recombined_raster = np.zeros((channels, height, width), dtype=tiles[0].dtype)
    count = np.zeros((height, width), dtype=np.int32)

    for tile, (y, x) in zip(tiles, positions):
        tile_height, tile_width = tile.shape[1:]
        recombined_raster[:, y:y+tile_height, x:x+tile_width] += tile
        count[y:y+tile_height, x:x+tile_width] += 1

    # Avoid division by zero
    count[count == 0] = 1
    recombined_raster /= count

    return recombined_raster

if __name__ == "__main__":
    
    image_dir= "/mnt/sdd/ethiopia_landsat"
    out_dir = "/mnt/sdd/ethiopia_landsat_predictions"
    os.makedirs(out_dir, exist_ok=True)
    model_fp = "/mnt/sdb/weights/2024-08-23/silver_sweep_9.pth"
    prediction_suffix = os.path.basename(model_fp).replace(".pth", "")
    unet = torch.load(model_fp).to("cuda")
   
    median = np.load("/home/rene1337/RSCPH/vegetation_mask_model/stats/new_median.npy")
    iqr = np.load("/home/rene1337/RSCPH/vegetation_mask_model/stats/new_iqr.npy")
    
    print(len(os.listdir(image_dir)))

    
    for tile in tqdm.tqdm(os.listdir(image_dir), position=0, leave=True):
        
        if tile == "shapefiles":
            continue
        
        tile_dir = f"{image_dir}/{tile}"
        
        image_paths = sorted(glob.glob(f"{tile_dir}/**/*.tif", recursive=True))
                            
        image_paths = [image_path for image_path in image_paths if "silver_sweep_9" not in image_path]
        
        print(f"Found {len(image_paths)} images for tile {tile}")

        #print(f"Processing {tile}")
        for image_path in tqdm.tqdm(image_paths, position=1, leave=False):
            
            tile = os.path.basename(image_path[:-4])
            out_tile = f"{out_dir}/coords_{tile}_Landsat"
            os.makedirs(out_tile, exist_ok=True)
            out_year = f"{out_tile}/{os.path.dirname(image_path).split('/')[-1]}"
            os.makedirs(out_year, exist_ok=True)
            out_path = f"{out_year}/{os.path.basename(image_path).replace('.tif', f'_{prediction_suffix}.tif')}"
            #print(out_path)
            if os.path.exists(out_path):
                #if os.path.dirname(out_path) == '1999':

                print(f"Prediction {out_path} already exists")
                continue
            try:
                
                raster, mask = read_raster(image_path, median, iqr, normalize=False)
                
                tiles, positions = split_raster(raster, split=0.25, overlap=0.10)
                
                new_shape = (2, raster.shape[1], raster.shape[2])
                
                preds = []
                
                for tile in tqdm.tqdm(tiles, position=2, leave=False, desc=f"Predicting on {os.path.basename(image_path)}"):
                
                    pred = make_prediction(unet, tile)
                    preds.append(pred)
                
                pred = recombine_raster(preds, positions, new_shape)
                
                pred = np.where(mask==0, 0, pred)
                
                write_prediction(pred, image_path, out_path, prediction_prefix=prediction_suffix)
                
                #print(f"Prediction {os.path.basename(image_path)} saved to {tile_dir}")
                
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                continue
            
            