from typing import OrderedDict
import matplotlib.pyplot as plt
import numpy as np
import torch
import rasterio
import random
import os
import glob
import pickle
import tqdm
from multiprocessing import Pool
from torch.multiprocessing import Process, Queue, Event, active_children, Manager

from src.dataset import PredictionDataset
from src.model import UNet
from src import config
from torch.nn import MSELoss

from torch.utils.data import DataLoader
from torchmetrics.regression import R2Score


def make_predictions(model, raster):
	# set model to evaluation mode
	model.eval()
	# turn off gradient tracking
	with torch.no_grad():
		
		raster = raster.to(config.DEVICE)
		
		pred = model(raster)
		
		pred = pred.cpu().numpy().squeeze(0)
	
	return pred


def get_image_paths_per_date(pred_dir):
	images = []
	for coord in tqdm.tqdm(os.listdir(pred_dir)):
		coord_dir = f"{pred_dir}/{coord}/gee_Landsat"
		for date in os.listdir(coord_dir):
			date_dir = f"{coord_dir}/{date}/RAW"
			image_paths = glob.glob(f"{date_dir}/*.tif")
			images.append(image_paths)
	return images


def get_image_paths_for_date(args):
    coord_dir, date = args
    date_dir = f"{coord_dir}/{date}/RAW"
    return glob.glob(f"{date_dir}/*.tif")


def get_image_paths_per_date(pred_dir):
    images = []
    with Pool() as pool:
        for coord in tqdm.tqdm(os.listdir(pred_dir)):
            coord_dir = f"{pred_dir}/{coord}/gee_Landsat"
            dates = os.listdir(coord_dir)
            args = [(coord_dir, date) for date in dates]
            images.extend(pool.map(get_image_paths_for_date, args))
    return images  


def get_mask(pred):
	mask = np.zeros(pred.shape)
	mask[pred > 6] = 1
	return mask


def write_prediction(pred, path, out_meta):
	dir_path = os.path.dirname(path)
	filename = "density_prediction.tif"

	mask = get_mask(pred)
	output = np.concatenate([pred, mask], axis=0)
	out_meta.update({"count": output.shape[0]})

	with rasterio.open(f"{dir_path}/{filename}", "w", **out_meta) as dest:
		dest.write(output)



    
if __name__ == "__main__":

	if os.path.exists(os.path.join(config.PREDICTION_DATASET_PATH, "image_paths.pkl")):
		with open(os.path.join(config.PREDICTION_DATASET_PATH, "image_paths.pkl"), "rb") as f:
			prediction_image_paths = pickle.load(f)
			
	else:
		prediction_image_paths = get_image_paths_per_date(config.PREDICTION_DATASET_PATH)
		with open(os.path.join(config.PREDICTION_DATASET_PATH, "image_paths.pkl"), "wb") as f:
				pickle.dump(prediction_image_paths, f)

	prediction_image_paths = [paths for paths in prediction_image_paths 
                           if len(paths) > 0]
	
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

	#prediction_image_paths = prediction_image_paths[500:1000]
	# randomly select a few testing image paths and then use these
	#test_data = random.sample(test_data, 8)

	# create the train and test datasets
	pred = PredictionDataset(image_paths=prediction_image_paths, transforms=None)

	print(f"[INFO] found {len(pred)} examples in for prediction...")
	# create the training and test data loaders

	print(f"{len(pred)} entries found to predict")
	# iterate over the randomly selected test image paths
	
	for (i, (x, image_dir, rst_src)) in tqdm.tqdm(enumerate(pred, 0), unit="date", total=len(pred)):
		# make predictions and visualize the results
		
		pred = make_predictions(model, x)
		write_prediction(pred, image_dir, rst_src)
  

	