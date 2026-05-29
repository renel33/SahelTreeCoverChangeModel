from src.dataset import LargeRasterDataset
from src.model import UNet
#from src import config as config
from src.losses import SampleWeightedLoss, MaskedLoss
from src.utils import  EarlyStopper, create_dataset, apply_augs, mask_image
from src.optimizer import optims, scheduler

import torch
torch.autograd.set_detect_anomaly(True)
from torch.nn import MSELoss, SmoothL1Loss
from torch.utils.data import DataLoader

from albumentations.pytorch.transforms import ToTensorV2

import time
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
import os
import pickle
import datetime
import numpy as np
import glob
import wandb
from src.config import sweep_config, run_config

RUN_CONFIG = run_config

wandb.login()

def train():
    wandb.init(project="landsat_tree_regression-sweep", config=RUN_CONFIG, dir="/mnt/sda")
    name = wandb.run.name
    
    config = wandb.config
    
    data_dir = config["training_data_path"]
    model_dir = config["model_path"]
    config["train_data"] = f'{data_dir}/clustered_{config.rebuild_clustered_dataset}_train_data.pkl'
    config["test_data"] = f'{data_dir}/clustered_{config.rebuild_clustered_dataset}_test_data.pkl'
    config["val_data"] = f'{data_dir}/clustered_{config.rebuild_clustered_dataset}_val_data.pkl'
    config["model_fp"] = f'{model_dir}/{name.replace("-", "_")}.pth'
    
    # determine the device to be used for training and evaluation
    print(f"[INFO] Training using device: {config.device}")
    
    #final_unet_path = create_paths(config)
    train_images, test_images, val_images = create_dataset(config)
    
    print(f"[INFO] saving model to {config.model_fp}")
    
    if config["remove_mismatched"] == True:
        mismatch_dict = pickle.load(open(config.mismatched_dict_path, 'rb'))
        train_images = [x for x in train_images if mismatch_dict.get(os.path.basename(x)) < config.mismatch_threshold]
        test_images = [x for x in test_images if mismatch_dict.get(os.path.basename(x)) < config.mismatch_threshold]
        val_images = [x for x in val_images if mismatch_dict.get(os.path.basename(x)) < config.mismatch_threshold]
    
    # load median and interquartile range for each band
    median = np.load(config.median_path)
    iqr = np.load(config.iqr_path)
        
    if config.augment:
        # create the train and test datasets
        trainDS = LargeRasterDataset(image_paths=train_images, transforms=apply_augs(),
                                     median=median, iqr=iqr, normalize=config.normalize,
                                     bands=config.bands, target=config.target, fractional_cover=False)
        testDS = LargeRasterDataset(image_paths=test_images, transforms=None, 
                                    median=median, iqr=iqr, normalize=config.normalize, 
                                    bands=config.bands, target=config.target, fractional_cover=False)
        valDS = LargeRasterDataset(image_paths=val_images, transforms=None, 
                                   median=median, iqr=iqr, normalize=config.normalize, 
                                   bands=config.bands, target=config.target, fractional_cover=False)
    else:
        trainDS = LargeRasterDataset(image_paths=train_images, transforms=None, 
                                     median=median, iqr=iqr, normalize=config.normalize, 
                                     bands=config.bands, target=config.target, fractional_cover=False)
        testDS = LargeRasterDataset(image_paths=test_images, transforms=None, 
                                    median=median, iqr=iqr, normalize=config.normalize, 
                                    bands=config.bands, target=config.target, fractional_cover=False)
        valDS = LargeRasterDataset(image_paths=val_images, transforms=None, 
                                   median=median, iqr=iqr, normalize=config.normalize, 
                                   bands=config.bands, target=config.target, fractional_cover=False)
    
    print(f"[INFO] found {len(trainDS)} examples in the training set...")
    print(f"[INFO] found {len(testDS)} examples in the test set...")
    print(f"[INFO] found {len(val_images)} examples in the val set...")
    
    # create the training and test data loaders
    trainLoader = DataLoader(trainDS, shuffle=True,
        batch_size=config.batch_size, pin_memory=False,
        num_workers=32)

    testLoader = DataLoader(testDS, shuffle=True,
        batch_size=config.batch_size, pin_memory=False,
        num_workers=32)
    
    valLoader = DataLoader(valDS, shuffle=True,
        batch_size=1, pin_memory=False,
        num_workers=32)

    if config.bands == "ALL":
        num_channels = 8
    elif config.bands == "PAN":
        num_channels = 2
        
    if config.target == "ALL":
        num_classes = 2
    elif config.target == "CANOPY" or config.target == "DENSITY":
        num_classes = 1
    
    # initialize our UNet model
    unet = UNet(num_channels, num_classes).to(config.device)
    
    # initialize loss function and optimizer
    mseloss = MSELoss()
    
    if config.loss_function == "Weighted":
        loss_function = SampleWeightedLoss(loss_key='SL1')
        canopy_weights = np.load(config.canopy_weights)
        density_weights = np.load(config.density_weights)
        
    elif config.loss_function == "L1_Smooth":
        loss_function = SmoothL1Loss()
        
    elif config.loss_function == "Masked":
        loss_function = MaskedLoss(loss_key='SL1')
    
    opt = optims(unet, config)
    schedule = scheduler(opt, config)
    
    # calculate steps per epoch for training and test set
    trainSteps = len(trainDS) // config.batch_size
    testSteps = len(testDS) // config.batch_size
    
    # initialize a dictionary to store training history
    unet_loss_dict = {"train_loss": [], "test_loss": [], "rmse_train_density_loss": [], "rmse_test_density_loss": [], "rmse_train_canopy_loss": [], "rmse_test_canopy_loss": []}
    early_stopper = EarlyStopper(patience=35, min_delta=0)

    # loop over epochs
    print("[INFO] training the network...")
    startTime = time.time()
    for e in tqdm(range(config.epochs)):
        
        # set the model in training mode
        unet.train()
        
        # initialize the total training and validation loss
        unetTotalTrainLoss = 0
        unetTotalTestLoss = 0

        unetTotalTrainDensityRMSE = 0
        unetTotalTrainCanopyRMSE = 0
        
        unetTotalTestDensityRMSE = 0
        unetTotalTestCanopyRMSE = 0

        # loop over the training set
        for (i, (x, y, mask)) in tqdm(enumerate(trainLoader, 0), 
                                unit="batch", total=len(trainLoader), 
                                desc=f"Epoch {e}"):
            
            # send the input to the device
            (x, y) = (x.to(config.device), y.to(config.device))
            
            # perform a forward pass and calculate the training loss
            unet_pred = unet(x)
            unet_pred = torch.clamp(unet_pred, min=0, max=225)
            
            if config.mask_scanlines:
                slc_mask = torch.where(x[:, :-1, :, :]==0, 0, 1).min(axis=1)[0]
               
            if config.loss_function == "Weighted":
                if config.target == "ALL":
                    canopy_weighted_loss = loss_function(unet_pred[:, 0, :, :], y[:, 0, :, :], canopy_weights)
                    density_weighted_loss = loss_function(unet_pred[:, 1, :, :], y[:, 1, :, :], density_weights)
                    unet_loss = canopy_weighted_loss + density_weighted_loss
                elif config.target == "CANOPY":
                    unet_loss = loss_function(unet_pred[:, 0, :, :], y[:, 0, :, :], canopy_weights)
                elif config.target == "DENSITY":
                    unet_loss = loss_function(unet_pred[:, 1, :, :], y[:, 1, :, :], density_weights)
               
            elif config.loss_function == "Masked":
                unet_loss = loss_function(unet_pred, y, mask_loss = False)
                
            else:
                unet_loss = loss_function(unet_pred, y)
                
            with torch.no_grad():
                if config.target == "ALL":
                    unet_rmse_canopy = torch.sqrt(mseloss(unet_pred[:, 0, :, :], y[:, 0, :, :]))
                    unet_rmse_density = torch.sqrt(mseloss(unet_pred[:, 1, :, :], y[:, 1, :, :]))
                elif config.target == "CANOPY":
                    unet_rmse_canopy = torch.sqrt(mseloss(unet_pred[:, 0, :, :], y[:, 0, :, :]))
                elif config.target == "DENSITY":
                    unet_rmse_density = torch.sqrt(mseloss(unet_pred[:, 1, :, :], y[:, 1, :, :]))
                    
            opt.zero_grad()
            unet_loss.backward()
            opt.step()
            
            unetTotalTrainLoss += unet_loss
            
            if config.target == "ALL":
                unetTotalTrainDensityRMSE += unet_rmse_density.detach()
                unetTotalTrainCanopyRMSE += unet_rmse_canopy.detach()
            
            elif config.target == "CANOPY":
                unetTotalTrainCanopyRMSE += unet_rmse_canopy.detach()
            
            elif config.target == "DENSITY":
                unetTotalTrainDensityRMSE += unet_rmse_density.detach()
            
        # switch off autograd
        with torch.no_grad():
            # set the model in evaluation mode
            unet.eval()
            # loop over the validation set
            for (x, y, mask) in tqdm(testLoader, unit="batch", total=len(testLoader)):
                # send the input to the device
                (x, y) = (x.to(config.device), y.to(config.device))
                # make the predictions and calculate the validation loss
                unet_pred = unet(x)
                unet_pred = torch.clamp(unet_pred, min=0, max=225)
                
                if config.mask_scanlines:
                    slc_mask = torch.where(x[:, :-1, :, :]==0, 0, 1).min(axis=1)[0]
                    
                if config.loss_function == "Weighted":
                    if config.target == "ALL":
                        canopy_weighted_loss = loss_function(unet_pred[:, 0, :, :], y[:, 0, :, :], canopy_weights)
                        density_weighted_loss = loss_function(unet_pred[:, 1, :, :], y[:, 1, :, :], density_weights)
                        unet_loss = canopy_weighted_loss + density_weighted_loss
                    elif config.target == "CANOPY":
                        unet_loss = loss_function(unet_pred[:, 0, :, :], y[:, 0, :, :], canopy_weights)
                    elif config.target == "DENSITY":
                        unet_loss = loss_function(unet_pred[:, 1, :, :], y[:, 1, :, :], density_weights)
                        
                elif config.loss_function == "Masked":
                    unet_loss = loss_function(unet_pred, y, slc_mask)
                    
                else:
                    unet_loss = loss_function(unet_pred, y)
                
                unetTotalTestLoss += unet_loss
                
                if config.target == "ALL":
                    canopy = y[:, 0, :, :]
                    density = y[:, 1, :, :]
                    unet_pred_canopy = unet_pred[:, 0, :, :]
                    unet_pred_density = unet_pred[:, 1, :, :]
                    unetTotalTestCanopyRMSE += torch.sqrt(loss_function(unet_pred_canopy.unsqueeze(1), canopy.unsqueeze(1), slc_mask)).detach()
                    unetTotalTestDensityRMSE += torch.sqrt(loss_function(unet_pred_density.unsqueeze(1), density.unsqueeze(1), slc_mask)).detach()
                elif config.target == "CANOPY":
                    canopy = y[:, 0, :, :]
                    unet_pred_canopy = unet_pred[:, 0, :, :]
                    unetTotalTestCanopyRMSE += torch.sqrt(loss_function(unet_pred_canopy.unsqueeze(1), canopy.unsqueeze(1), slc_mask)).detach()
                elif config.target == "DENSITY":
                    unetTotalTestDensityRMSE += torch.sqrt(loss_function(unet_pred_density.unsqueeze(1), density.unsqueeze(1), slc_mask)).detach()
                
            schedule.step()
            current_lr = schedule.optimizer.param_groups[0]['lr']
            
        # calculate the average training and validation loss
        unetAvgTrainLoss = unetTotalTrainLoss / trainSteps
        unetAvgTestLoss = unetTotalTestLoss / testSteps
        
        if config.target == "ALL" or config.target == "DENSITY":
            unetAvgTrainDensityRMSE = unetTotalTrainDensityRMSE / trainSteps
            unetAvgTestDensityRMSE = unetTotalTestDensityRMSE / testSteps
            unet_loss_dict["rmse_train_density_loss"].append(unetAvgTrainDensityRMSE.cpu().detach().numpy())
            unet_loss_dict["rmse_test_density_loss"].append(unetAvgTestDensityRMSE.cpu().detach().numpy())
            wandb.log({"rmse_train_density_loss": unetAvgTrainDensityRMSE.cpu().detach().numpy()})
            wandb.log({"rmse_test_density_loss": unetAvgTestDensityRMSE.cpu().detach().numpy()})
            
        if config.target == "ALL" or config.target == "CANOPY":
            unetAvgTrainCanopyRMSE = unetTotalTrainCanopyRMSE / trainSteps
            unetAvgTestCanopyRMSE = unetTotalTestCanopyRMSE / testSteps
            unet_loss_dict["rmse_train_canopy_loss"].append(unetAvgTrainCanopyRMSE.cpu().detach().numpy())
            unet_loss_dict["rmse_test_canopy_loss"].append(unetAvgTestCanopyRMSE.cpu().detach().numpy())
            wandb.log({"rmse_train_canopy_loss": unetAvgTrainCanopyRMSE.cpu().detach().numpy()})
            wandb.log({"rmse_test_canopy_loss": unetAvgTestCanopyRMSE.cpu().detach().numpy()})
            
        if e > 0:
            if unetAvgTestLoss.cpu().detach().numpy() < min(unet_loss_dict["test_loss"]):
                print(f"[INFO] Saving model at epoch {e}...")
                state_dict = unet.state_dict()
                torch.save(state_dict, 
                           f"{config.model_fp[:-4]}_{str(unetAvgTestLoss.cpu().detach().numpy()).replace('.','')}_lowest_loss.pth")
            
        # update our training history
        unet_loss_dict[f"train_loss"].append(unetAvgTrainLoss.cpu().detach().numpy())
        unet_loss_dict[f"test_loss"].append(unetAvgTestLoss.cpu().detach().numpy())
        
        # log metrics to wandb
        wandb.log({"train_loss": unetAvgTrainLoss.cpu().detach().numpy()})
        wandb.log({"test_loss": unetAvgTestLoss.cpu().detach().numpy()})
        wandb.log({"learning_rate": current_lr})

        # print the model training and validation information
        print("[INFO] EPOCH: {}/{}".format(e + 1, config.epochs))
        
        print("UNet Train loss: {}, UNet Test loss: {}".format(
            unetAvgTrainLoss, unetAvgTestLoss))
        
        # save the checkpoint information so model training can be resumed in the event of a crash
        torch.save({
            'epoch': e,
            'model_state_dict': unet.state_dict(),
            'optimizer_state_dict': opt.state_dict(),
            'loss': unetAvgTestLoss.cpu().detach().numpy(),
        }, f"{config.model_fp[:-4]}_checkpoint.pth")
    
        if early_stopper.early_stop(unetAvgTestLoss.cpu().detach().numpy()):
            print("[INFO] Early stopping...")            
            break
    
    # display the total time needed to perform the training
    endTime = time.time()
    print("[INFO] total time taken to train the model: {:.2f}s".format(
        endTime - startTime))
    
    print("[INFO] serializing network...")
    # save model after each epoch to same filename
    torch.save(unet, config.model_fp)
    
    wandb.save(config.model_fp)
    
    # ✨ W&B: Create a Table to store predictions for each test step
    columns=["MAE", "RMSE", "R2"]
    test_table = wandb.Table(columns=columns)
    
    print("[INFO] testing model on validation dataset...")
    
    results = np.ones((len(valDS), 2, num_classes, 128, 128))
    
    # loop over the training set
    for (i, (x, y, mask)) in tqdm(enumerate(valLoader, 0), 
                            unit="batch", total=len(valLoader)):
        
        if num_classes==1:
            y = y[:, 0, :, :]
        
        # send the input to the device
        (x, y, mask) = (x.to(config.device), y.to(config.device), mask.to(config.device))
        
        # perform a forward pass and calculate the training loss
        with torch.no_grad():
            pred = unet(x)
            pred = torch.clamp(pred, min=0, max=225)
            
            slc_mask = torch.where(x[:, :-1, :, :]==0, 0, 1).min(axis=1)[0]

            masked_pred = mask_image(pred, slc_mask)
            masked_y = mask_image(y, slc_mask)
            
            results[i, 0] = masked_y.cpu().numpy()
            results[i, 1] = masked_pred.cpu().numpy()

    canopy_targets = results[:, 0, 0]
    canopy_predictions = results[:, 1, 0]

    mean_targets = np.nanmean(canopy_targets, axis=(1,2))
    mean_predictions = np.nanmean(canopy_predictions, axis=(1,2))
    
    #MAE on test set
    mae = np.nanmean(np.abs(canopy_targets - canopy_predictions))

    #RMSE on the test set
    rmse = np.sqrt(np.nanmean((canopy_targets - canopy_predictions)**2))

    canopy_targets, canopy_predictions = np.nan_to_num(canopy_targets), np.nan_to_num(canopy_predictions)
    r2 = r2_score(mean_targets, mean_predictions)
    
    data = [[x, y] for (x, y) in zip(mean_targets, mean_predictions)]
    table = wandb.Table(data=data, columns=["target", "prediction"])
    wandb.log({"scatter": wandb.plot.scatter(table, "target", "prediction")})
    
    
    test_table.add_data(mae, rmse, r2)
    # ✨ W&B: Log predictions table to wandb
    wandb.log({"validation_predictions" : test_table})
    
# 3: Start the sweep
sweep_id = wandb.sweep(sweep=sweep_config, project="landsat_tree_regression-sweep")
wandb.agent(sweep_id, function=train)