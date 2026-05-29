from sklearn.preprocessing import RobustScaler
from src.dataset import MSImagery
from src.model import UNetQR, UNet
from src import config
from src.losses import QuantileLoss

import torch
from torch.nn import MSELoss
from torch.optim import Adam
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from torchvision import transforms

import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2

import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
import pickle
import datetime
import numpy as np
from sklearn.preprocessing import RobustScaler

def train(config):
    # determine the device to be used for training and evaluation
    print(f"[INFO] Training using device: {config.DEVICE}")
    
    date = datetime.datetime.now().date()
    timetime = datetime.datetime.now().time()
    
    final_unet_path = f"{config.MODEL_PATH.split('.')[0]}_unet_{date}{timetime}.pth"
    unet_plot_path = os.path.join(config.PLOT_PATH, f"{date}{timetime}_unet_plot.png")

    unet_rmse_density_plot_path = os.path.join(config.PLOT_PATH, f"{date}{timetime}_unet_rmse_density_plot.png")
    unet_rmse_canopy_plot_path = os.path.join(config.PLOT_PATH, f"{date}{timetime}_unet_rmse_canopy_plot.png")
    
    if not os.path.exists(config.TRAIN_DATA) or not os.path.exists(config.TEST_DATA) or not os.path.exists(config.VAL_DATA):
        # load the image and mask filepaths in a sorted manner
        training_data_file = config.IMAGE_DATASET_PATH
        print(f"[INFO] Training using training data from: {config.IMAGE_DATASET_PATH}")
        with open(training_data_file, 'rb') as fr:
  
            data = pickle.load(fr)
        
        raster = data[:, [0,1,2,3,4,5,6,9], :, :]
        target = data[:, -2:, :, :]
        
        del data
        
        raster_normalized = raster / 65535.0
        
        del raster
        
        print('Min: %.3f, Max: %.3f' % (raster_normalized.min(), raster_normalized.max()))
        robust_scaler = RobustScaler()
        raster = robust_scaler.fit_transform(raster_normalized.reshape(-1, 1)).reshape(raster_normalized.shape).astype(np.float32)
        
        center = robust_scaler.center_[0]
        scale = robust_scaler.scale_[0]
        
        norm_vals = {"center": center, "scale": scale}
        
        data = np.concatenate([raster, target], axis=1)
        
        print(f"[INFO] found data with shape {data.shape}")
        print(f"[INFO] data has min: {data.min()} and max: {data.max()}")
        print(f"[INFO] data has center: {center} and scale: {scale}")
        print(f"[INFO] found {len(data)} examples in total...")
        print(f"[INFO] checking if training, testing and validation exist.")
        
        # partition the data into training and testing splits using 85% of
        # the data for training and the remaining 15% for testing
        split = train_test_split(data,
            test_size=config.TEST_SPLIT, random_state=90)
        # unpack the data split
        
        del data
        
        (train_images, test_images) = split[:2]

        split = train_test_split(test_images,
            test_size=config.VALID_SPLIT, random_state=90)
        # unpack the data split
        (test_images, val_images) = split[:2]
        
        # write the testing image paths to disk so that we can use then
        # when evaluating/testing our model
        
        print("[INFO] saving testing image paths...")
        with open(config.TRAIN_DATA, 'wb') as f:
            pickle.dump(train_images, f)
        
        print("[INFO] saving testing image paths...")

        with open(config.TEST_DATA, 'wb') as f:
            pickle.dump(test_images, f)

        print("[INFO] saving valid image paths...")
        with open(config.VAL_DATA, 'wb') as f:
            pickle.dump(val_images, f)
        
        print("[INFO] saving normalisation values...")
        with open(f"{os.path.dirname(config.TRAIN_DATA)}_normalisation_factors.pkl", 'wb') as f:
            pickle.dump(norm_vals, f)

    else:
        
        train_images = pickle.load(open(config.TRAIN_DATA, 'rb'))
        test_images = pickle.load(open(config.TEST_DATA, 'rb'))
        val_images = pickle.load(open(config.VAL_DATA, 'rb'))

    # define transformations
    def apply_augs():
        return A.Compose(
            [A.ToFloat(max_value=65535.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5)], 
            p =0.7), A.Compose([
            A.ToFloat(max_value=65535.0),
            A.RandomBrightnessContrast(p=0.2),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
            A.Blur(blur_limit=3, p=0.5),
            A.MultiplicativeNoise(multiplier=[0.5, 1.5], p=0.5),
        ],p=0.7)
            
        
    if config.AUGMENT:
        # create the train and test datasets
        trainDS = MSImagery(data=train_images, transforms=apply_augs())
        testDS = MSImagery(data=test_images, transforms=None)
    else:
        trainDS = MSImagery(data=train_images, transforms=None)
        testDS = MSImagery(data=test_images, transforms=None)

    print(f"[INFO] found {len(trainDS)} examples in the training set...")
    print(f"[INFO] found {len(testDS)} examples in the test set...")
    print(f"[INFO] found {len(val_images)} examples in the val set...")
    
    # create the training and test data loaders
    trainLoader = DataLoader(trainDS, shuffle=True,
        batch_size=config.BATCH_SIZE, pin_memory=False,
        num_workers=4)

    testLoader = DataLoader(testDS, shuffle=True,
        batch_size=config.BATCH_SIZE, pin_memory=False,
        num_workers=4)

    # initialize our UNet model
    unet = UNet(config.NUM_CHANNELS, config.NUM_CLASSES).to(config.DEVICE)
    
    # initialize loss function and optimizer
    mseloss = MSELoss()
    
    opt_unet = Adam(unet.parameters(), lr=config.INIT_LR, weight_decay=config.WEIGHT_DECAY)
    
    # calculate steps per epoch for training and test set
    trainSteps = len(trainDS) // config.BATCH_SIZE
    testSteps = len(testDS) // config.BATCH_SIZE
    # initialize a dictionary to store training history
    unet_loss_dict = {"mse_train_loss": [], "mse_test_loss": [], "rmse_train_density_loss": [], "rmse_test_density_loss": [], "rmse_train_canopy_loss": [], "rmse_test_canopy_loss": []}

    # loop over epochs
    print("[INFO] training the network...")
    startTime = time.time()
    for e in tqdm(range(config.NUM_EPOCHS)):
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
        for (i, (x, y)) in tqdm(enumerate(trainLoader, 0), 
                                unit="batch", total=len(trainLoader), 
                                desc=f"Epoch {e}"):
            
            '''fig, ax = plt.subplots(1, 3, figsize=(10, 10))
            ax[0].imshow(x[0, 0, :, :].numpy())
            ax[1].imshow(y[0, 0, :, :].numpy())
            ax[2].imshow(y[0, 1, :, :].numpy())
            plt.show()'''
            
            # send the input to the device
            (x, y) = (x.to(config.DEVICE), y.to(config.DEVICE))
            # perform a forward pass and calculate the training loss
            unet_pred = unet(x)
            #y = torch.clamp(y, min=label_smoothing, max=1 - label_smoothing)
            
            unet_loss = mseloss(unet_pred, y)
            
            with torch.no_grad():
                unet_rmse_canopy = torch.sqrt(mseloss(unet_pred[:, 0, :, :], y[:, 0, :, :]))
                unet_rmse_density = torch.sqrt(mseloss(unet_pred[:, 1, :, :], y[:, 1, :, :]))
            
            # first, zero out any previously accumulated gradients, then
            # perform backpropagation, and then update model parameters
           
            opt_unet.zero_grad()
        
            unet_loss.backward()
            
            opt_unet.step()
            
            # add the loss to the total training loss so far
            unetTotalTrainLoss += unet_loss
            unetTotalTrainDensityRMSE += unet_rmse_density.detach()
            unetTotalTrainCanopyRMSE += unet_rmse_canopy.detach()
            
        # switch off autograd
        with torch.no_grad():
            # set the model in evaluation mode
            unet.eval()
            # loop over the validation set
            for (x, y) in tqdm(testLoader, unit="batch", total=len(testLoader)):
                # send the input to the device
                (x, y) = (x.to(config.DEVICE), y.to(config.DEVICE))
                # make the predictions and calculate the validation loss
                unet_pred = unet(x)
                unetTotalTestLoss += mseloss(unet_pred, y)
                
                unetTotalTestCanopyRMSE += torch.sqrt(mseloss(unet_pred[:, 0, :, :], y[:, 0, :, :])).detach()
                unetTotalTestDensityRMSE += torch.sqrt(mseloss(unet_pred[:, 1, :, :], y[:, 1, :, :])).detach()
                
         
        # calculate the average training and validation loss
        unetAvgTrainLoss = unetTotalTrainLoss / trainSteps
        unetAvgTestLoss = unetTotalTestLoss / testSteps
        
        unetAvgTrainDensityRMSE = unetTotalTrainDensityRMSE / trainSteps
        unetAvgTestDensityRMSE = unetTotalTestDensityRMSE / testSteps
        
        unetAvgTrainCanopyRMSE = unetTotalTrainCanopyRMSE / trainSteps
        unetAvgTestCanopyRMSE = unetTotalTestCanopyRMSE / testSteps
        
        if e > 0:
            if unetAvgTestLoss.cpu().detach().numpy() < min(unet_loss_dict["mse_test_loss"]):
                print(f"[INFO] Saving model at epoch {e}...")
                state_dict = unet.state_dict()
                torch.save(state_dict, 
                           f"{final_unet_path[:-4]}_{str(unetAvgTestLoss.cpu().detach().numpy()).replace('.','')}_chekpoint_{e}.pth")
            
        # update our training history
        unet_loss_dict["mse_train_loss"].append(unetAvgTrainLoss.cpu().detach().numpy())
        unet_loss_dict["mse_test_loss"].append(unetAvgTestLoss.cpu().detach().numpy())
        
        unet_loss_dict["rmse_train_density_loss"].append(unetAvgTrainDensityRMSE.cpu().detach().numpy())
        unet_loss_dict["rmse_test_density_loss"].append(unetAvgTestDensityRMSE.cpu().detach().numpy())
        
        unet_loss_dict["rmse_train_canopy_loss"].append(unetAvgTrainCanopyRMSE.cpu().detach().numpy())
        unet_loss_dict["rmse_test_canopy_loss"].append(unetAvgTestCanopyRMSE.cpu().detach().numpy())
        
        # print the model training and validation information
        print("[INFO] EPOCH: {}/{}".format(e + 1, config.NUM_EPOCHS))
        
        
        print("UNet Train loss: {}, UNet Test loss: {}".format(
            unetAvgTrainLoss, unetAvgTestLoss))
        
        
        # plot the training loss
        plt.style.use("ggplot")
        plt.figure()
        plt.plot(unet_loss_dict["mse_train_loss"], label="train_loss")
        plt.plot(unet_loss_dict["mse_test_loss"], label="test_loss")
        plt.title("UNet Training MSE Loss on Dataset")
        plt.xlabel("Epoch #")
        plt.ylabel("Loss")
        plt.legend(loc="lower left")
        plt.savefig(unet_plot_path)
        
        
        # plot the training loss
        plt.style.use("ggplot")
        plt.figure()
        plt.plot(unet_loss_dict["rmse_train_density_loss"], label="train_loss")
        plt.plot(unet_loss_dict["rmse_test_density_loss"], label="test_loss")
        plt.title("UNet Training RMSE Density Loss on Dataset")
        plt.xlabel("Epoch #")
        plt.ylabel("Loss")
        plt.legend(loc="lower left")
        plt.savefig(unet_rmse_density_plot_path)
        
        
        # plot the training loss
        plt.style.use("ggplot")
        plt.figure()
        plt.plot(unet_loss_dict["rmse_train_canopy_loss"], label="train_loss")
        plt.plot(unet_loss_dict["rmse_test_canopy_loss"], label="test_loss")
        plt.title("UNet Training RMSE Canopy Loss on Dataset")
        plt.xlabel("Epoch #")
        plt.ylabel("Loss")
        plt.legend(loc="lower left")
        plt.savefig(unet_rmse_canopy_plot_path)
    
        # save model after each epoch to same filename
        torch.save(unet, final_unet_path)
        
        del x, unet_pred  # Replace with your tensor names
        torch.cuda.empty_cache()
        
    # display the total time needed to perform the training
    endTime = time.time()
    print("[INFO] total time taken to train the model: {:.2f}s".format(
        endTime - startTime))
    print("[INFO] serializing network...")
    # save model after each epoch to same filename
    torch.save(unet, final_unet_path)