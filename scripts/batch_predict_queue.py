from sys import path
from typing import OrderedDict
import matplotlib.pyplot as plt
import numpy as np
import torch
import rasterio
import random
import datetime
import os
import glob
import pickle
import tqdm
from multiprocessing import Pool
from torch.multiprocessing import Process, Queue, Event, active_children, Manager
import geopandas as gpd

from src.dataset import PredictionDataset
from src.model import UNet
from src import config
from torch.nn import MSELoss

from torch.utils.data import DataLoader
from torchmetrics.regression import R2Score

import logging
logging.basicConfig(filename=f'Batch_predicting_{datetime.datetime.now()}.log', filemode='w', format='%(name)s - %(levelname)s - %(message)s')


def get_image_paths_for_date(args):
    coord_dir, date = args
    date_dir = f"{coord_dir}/{date}/RAW"
    return glob.glob(f"{date_dir}/*.tif")


def get_image_paths_per_date(coords):
    landsat_paths = []
    pred_dir = "/mnt/sdc/landsat_senegal_data/coord_files"
    with Pool() as pool:
        for coord in tqdm.tqdm(coords):
            landsat_dir = f"{pred_dir}/coords_{coord}_Landsat/gee_Landsat"
            #palsar_dir = f"{pred_dir}/{coord}/gee_Palsar"
            landsat_dates = [datetime.datetime.strptime(date, "%Y-%m-%d").date() for date in os.listdir(landsat_dir) if not date.endswith('.txt')]
            #palsar_dates = [datetime.datetime.strptime(date, "%Y-%m-%d").date() for date in os.listdir(palsar_dir)]
            
            dry_season_landsat_dates = [datetime.datetime.strftime(date, "%Y-%m-%d") for date in landsat_dates if date.month == 1]
            args = [(landsat_dir, date) for date in dry_season_landsat_dates]
            landsat_paths.extend(pool.map(get_image_paths_for_date, args))
    
    return landsat_paths


def predict(model, raster):
    # set model to evaluation mode
    model.eval()
    # turn off gradient tracking
    with torch.no_grad():
        
        raster = raster.to(config.DEVICE)
        
        pred = model(raster)
        pred = torch.clamp(pred, min=0)  # Clamp predictions to be above 0
        pred = pred.cpu().numpy().squeeze(0)
    
    return pred


def reader(path_queue, process_queue, images_to_exclude=[], norm_vals=None):
    while True:
        data = path_queue.get()
        if data is None:
            if not end_of_reading_queue.is_set() and path_queue.empty():
                process_queue.put(None)
                end_of_reading_queue.set()
            end_of_writing_queue.wait()
            break
        
        raster_paths = [image for image in data
                        if os.path.basename(image) not in images_to_exclude]

        raster_paths_arr = [raster_paths[2], raster_paths[1], raster_paths[5], 
                        raster_paths[6], raster_paths[3], raster_paths[7], 
                        raster_paths[4]]
        
        blue = rasterio.open(raster_paths_arr[0])
        
        cloud_mask = rasterio.open(raster_paths[0]).read(
            out_shape=(1, blue.height, blue.width),
            resampling=rasterio.enums.Resampling.bilinear)
        
        rasters = [rasterio.open(image).read() for image in raster_paths_arr]
        
        rasters = rasters + [cloud_mask]
        
        rasters[6] = (rasters[6]*10000).astype(np.uint16)
        
        raster = np.concatenate(rasters, axis=0).astype(np.float32)
        
        if norm_vals is not None:
            raster = (raster - norm_vals["center"]) / norm_vals["scale"]

        image_dir = raster_paths_arr[0]
        with rasterio.open(image_dir) as src:
            out_meta = src.meta.copy()
        out_meta.update({"count": raster.shape[0],
                        "width": raster.shape[2],
                        "height": raster.shape[1],})
        raster = torch.Tensor(raster).unsqueeze(0)
        
        process_queue.put((raster, image_dir, out_meta))


def get_mask(pred):
    mask = np.zeros(pred.shape)
    mask[pred > 1] = 1
    mask[mask < 1] = 0
    return mask


def writer(writing_queue):
    while True:
        data = writing_queue.get()
        if data is None:
            if not end_of_writing_queue.is_set() and writing_queue.empty():
                end_of_writing_queue.set()
            end_of_writing_queue.wait()
            break

        pred, path, out_meta = data
        del data

        #'/mnt/sdc/landsat_senegal_data/coord_files/coords_0_Landsat/gee_Landsat/2000-01-15/RAW/download.cloudMask1.tif'
        
        coord = path.split("/")[-5]
        date = path.split("/")[-3]
        base_dir = "/mnt/sdc/landsat_senegal_data/predictions_2"
        out_dir = os.path.join(base_dir, coord)
        os.makedirs(out_dir, exist_ok=True)
        filename = f"{date}_prediction.tif"

        #mask = get_mask(pred)
        #output = np.concatenate([pred, mask], axis=0)
        out_meta.update({"count": pred.shape[0]})

        with rasterio.open(f"{out_dir}/{filename}", "w", **out_meta) as dest:
            dest.write(pred)


def process(process_queue, writing_queue, model, num_writers, expected_num_items=None):
    pbar = tqdm.tqdm(total=expected_num_items)
    while True:
        data = process_queue.get()
        if data is None:
            [writing_queue.put(None) for wp in range(num_writers)]
            break

        raster, path, out_meta = data
        try:
            pred = predict(model, raster)
        except Exception as e:
            logging.error(f"Failed to get raster pixel polygon: {e}")
            logging.error(f"Failed on path: {path}")
            pred = None
            # If you want the program to continue after an error, use 'pass'. If you want it to stop, use 'raise'.
            pass
        writing_queue.put((pred, path, out_meta))
        del data
        pbar.update(1)
    pbar.close()
    end_of_writing_queue.wait()
 
 
if __name__ == "__main__":
    images_to_exclude = [f"download.cloudMask{i}.tif" 
                         for i in range(0, 100)] + ["density_prediction.tif", "2024-01-30_canopy_prediction.tif"]

    if os.path.exists(os.path.join(config.FINAL_INFERANCE_PATH, "image_paths.pkl")):
        with open(os.path.join(config.FINAL_INFERANCE_PATH, "image_paths.pkl"), "rb") as f:
            prediction_image_paths = pickle.load(f)
            
    else:
        coord_files = gpd.read_file("/mnt/sdc/landsat_senegal_data/shapes_and_masks/sen_01deg_id_arid.shp")
        prediction_image_paths = get_image_paths_per_date(sorted(coord_files["id"].tolist()))
        
        with open(os.path.join(config.FINAL_INFERANCE_PATH, "image_paths.pkl"), "wb") as f:
                pickle.dump(prediction_image_paths, f)

    prediction_image_paths = sorted([paths for paths in prediction_image_paths 
                        if len(paths) > 0])
    
    with open("/home/rene1337/RSCPH/Data/vegetation_mask_model/training_data/normalisation_factors.pkl", "rb") as f:
        norm_vals = pickle.load(f)
        
    norm_vals = None
    
    print("[INFO] Found {} images to predict".format(len(prediction_image_paths)))

    # load our model from disk and flash it to the current device
    print("[INFO] load up model...")
    model = torch.load(config.PREDICTION_MODEL_PATH)
    print(type(model))
    if str(type(model)) == "<class 'collections.OrderedDict'>":
        model = UNet(config.NUM_CHANNELS, config.NUM_CLASSES)
        model.load_state_dict(torch.load(config.PREDICTION_MODEL_PATH))
        model = model.to(config.DEVICE)
    else:
        model = model.to(config.DEVICE)
    
    num_readers = 1
    loaded_queue_maxsize = 1
    num_writers = 2
    writing_queue_maxsize = 1

    path_queue = Queue()
    [path_queue.put(path) for path in prediction_image_paths]
    [path_queue.put(None) for rp in range(num_readers)]

    end_of_reading_queue = Event()
    end_of_writing_queue = Event()

    process_queue = Queue(maxsize=loaded_queue_maxsize)  # limiting the loading queue size
    readers = []
    for i in range(num_readers):
        reader_p = Process(target=reader, args=(path_queue, process_queue, images_to_exclude, norm_vals,))
        reader_p.daemon = True
        reader_p.start()
        readers.append(reader_p)
    print("Readers started")

    writing_queue = Queue(maxsize=writing_queue_maxsize)  # limiting the writing queue size
    writers = []
    for i in range(num_writers):
        writer_p = Process(target=writer, args=(writing_queue,))
        writer_p.daemon = True
        writer_p.start()
        writers.append(writer_p)
    print("Writers started")

    process(process_queue, writing_queue, model, num_writers, len(prediction_image_paths))  # Queue stuff to all reader_p()
    print("Waiting for all processes to end...")

    [reader_p.join() for reader_p in readers]
    [writer_p.join() for writer_p in writers]