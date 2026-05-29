from src.dataset import MSImagery
from src.model import UNet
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

from tqdm import tqdm
import matplotlib.pyplot as plt
import time
import os
import pickle
import datetime
import cv2

def train(config):
    # determine the device to be used for training and evaluation
    print(f"[INFO] Training using device: {config.DEVICE}")
    
    final_model_path = f"{config.MODEL_PATH.split('.')[0]}_{datetime.datetime.now()}.pth"

    quantiles = torch.tensor([0.05, 0.5, 0.95])
    
    # load the image and mask filepaths in a sorted manner
    training_data_file = config.IMAGE_DATASET_PATH

    with open(training_data_file, 'rb') as fr:
        try:
            while True:
                data = pickle.load(fr)
        except EOFError:
            pass
    
    print(f"[INFO] found {len(data)} examples in total...")
    
    # partition the data into training and testing splits using 85% of
    # the data for training and the remaining 15% for testing
    split = train_test_split(data,
        test_size=config.TEST_SPLIT, random_state=42)
    # unpack the data split
    (train_images, test_images) = split[:2]

    split = train_test_split(test_images,
        test_size=config.VALID_SPLIT, random_state=42)
    # unpack the data split
    (test_images, val_images) = split[:2]
    
    # write the testing image paths to disk so that we can use then
    # when evaluating/testing our model
    print("[INFO] saving testing image paths...")
    with open(config.TEST_PATHS, 'wb') as f:
        pickle.dump(test_images, f)
        
    print("[INFO] saving valid image paths...")
    with open(config.VAL_PATHS, 'wb') as f:
        pickle.dump(val_images, f)

    # define transformations
    def apply_augs():
        return A.Compose(
            [
                #A.Transpose(p=1.0),
                A.CoarseDropout(max_holes=8, max_height=50, 
                                max_width=50, min_holes=2, 
                                fill_value=0, p=0.5),
                A.Flip(),
                
                A.ShiftScaleRotate(shift_limit=0.0625, 
                                   scale_limit=0.50, 
                                   rotate_limit=45, p=.75),
            ],
            p=1.0)

    # create the train and test datasets
    trainDS = MSImagery(data=train_images, transforms=None)
    testDS = MSImagery(data=test_images, transforms=None)

    print(f"[INFO] found {len(trainDS)} examples in the training set...")
    print(f"[INFO] found {len(testDS)} examples in the test set...")
    print(f"[INFO] found {len(val_images)} examples in the val set...")
    # create the training and test data loaders

    trainLoader = DataLoader(trainDS, shuffle=True,
        batch_size=config.BATCH_SIZE, pin_memory=False,
        num_workers=os.cpu_count())

    testLoader = DataLoader(testDS, shuffle=False,
        batch_size=config.BATCH_SIZE, pin_memory=False,
        num_workers=os.cpu_count())

    # initialize our UNet model
    unet = UNet(config.NUM_CHANNELS, config.NUM_CLASSES).to(config.DEVICE)
    # initialize loss function and optimizer
    lossFunc = MSELoss() #QuantileLoss(quantiles) #MSELoss() # l
    opt = Adam(unet.parameters(), lr=config.INIT_LR)
    # calculate steps per epoch for training and test set
    trainSteps = len(trainDS) // config.BATCH_SIZE
    testSteps = len(testDS) // config.BATCH_SIZE
    # initialize a dictionary to store training history
    H = {"train_loss": [], "test_loss": []}
    label_smoothing = 0.2

    # loop over epochs
    print("[INFO] training the network...")
    startTime = time.time()
    for e in tqdm(range(config.NUM_EPOCHS)):
        # set the model in training mode
        unet.train()
        # initialize the total training and validation loss
        totalTrainLoss = 0
        totalTestLoss = 0
        # loop over the training set
        for (i, (x, y)) in tqdm(enumerate(trainLoader, 0), 
                                unit="batch", total=len(trainLoader), 
                                desc=f"Epoch {e}"):
            
            # send the input to the device
            (x, y) = (x.to(config.DEVICE), y.to(config.DEVICE))
            # perform a forward pass and calculate the training loss
            pred = unet(x)
            #y = torch.clamp(y, min=label_smoothing, max=1 - label_smoothing)
            loss = lossFunc(pred, y)
            # first, zero out any previously accumulated gradients, then
            # perform backpropagation, and then update model parameters
            opt.zero_grad()
            loss.backward()
            opt.step()
            # add the loss to the total training loss so far
            totalTrainLoss += loss
            
        # switch off autograd
        with torch.no_grad():
            # set the model in evaluation mode
            unet.eval()
            # loop over the validation set
            for (x, y) in tqdm(testLoader, unit="batch", total=len(testLoader)):
                # send the input to the device
                (x, y) = (x.to(config.DEVICE), y.to(config.DEVICE))
                # make the predictions and calculate the validation loss
                pred = unet(x)
                totalTestLoss += lossFunc(pred, y)
                
        # calculate the average training and validation loss
        avgTrainLoss = totalTrainLoss / trainSteps
        avgTestLoss = totalTestLoss / testSteps
        if e > 0:
            if avgTestLoss.cpu().detach().numpy() < min(H["test_loss"]):
                print(f"[INFO] Saving model at epoch {e}...")
                state_dict = unet.state_dict()
                torch.save(state_dict, 
                           f"{final_model_path[:-4]}_{str(avgTestLoss.cpu().detach().numpy()).replace('.','')}_chekpoint_{e}.pth")
    
        # update our training history
        H["train_loss"].append(avgTrainLoss.cpu().detach().numpy())
        H["test_loss"].append(avgTestLoss.cpu().detach().numpy())
        # print the model training and validation information
        print("[INFO] EPOCH: {}/{}".format(e + 1, config.NUM_EPOCHS))
        print("Train loss: {:.6f}, Test loss: {:.4f}".format(
            avgTrainLoss, avgTestLoss))
        
        # plot the training loss
        plt.style.use("ggplot")
        plt.figure()
        plt.plot(H["train_loss"], label="train_loss")
        plt.plot(H["test_loss"], label="test_loss")
        plt.title("Training Loss on Dataset")
        plt.xlabel("Epoch #")
        plt.ylabel("Loss")
        plt.legend(loc="lower left")
        plt.savefig(config.PLOT_PATH)
        
        # save model after each epoch to same filename
        torch.save(unet, final_model_path)
        
    # display the total time needed to perform the training
    endTime = time.time()
    print("[INFO] total time taken to train the model: {:.2f}s".format(
        endTime - startTime))

    # plot the training loss
    plt.style.use("ggplot")
    plt.figure()
    plt.plot(H["train_loss"], label="train_loss")
    plt.plot(H["test_loss"], label="test_loss")
    plt.title("Training Loss on Dataset")
    plt.xlabel("Epoch #")
    plt.ylabel("Loss")
    plt.legend(loc="lower left")
    plt.savefig(config.PLOT_PATH)
    
    # serialize the model to disk
    torch.save(unet, final_model_path)