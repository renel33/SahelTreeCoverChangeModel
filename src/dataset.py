# import the necessary packages
from re import M
from torch.utils.data import Dataset
import torch
import rasterio
from rasterio.windows import Window
import numpy as np
import matplotlib.pyplot as plt
from . import config
from torchvision.transforms import Resize
from sklearn.preprocessing import MaxAbsScaler
import os


class MSImagery(Dataset):
    def __init__(self, data, transforms, normalize=False):
        super().__init__()
        
        self.data = data
        self.transforms = transforms

        ## Use data with  N,1,H,W
        #self.data = self.data.view(self.data.shape[0], 1, self.data.shape[1], self.data.shape[2])  

    def __len__(self):
        ### Method to return number of data points
        return len(self.data)

    def __getitem__(self, idx):
        ### Method to fetch indexed element

        raster = self.data[idx][[0,1,2,3,4,5,6,9]]
        target = self.data[idx][-2:]
        
        raster = np.transpose(raster, (1, 2, 0))
        target = np.transpose(target, (1, 2, 0))
        
        # check to see if we are applying any transformations
        if self.transforms is not None:
            # apply the transformations to both image and its mask
            
            transformed = self.transforms[0](image=raster, masks=[target[:,:,0], target[:,:,1]])
            transformed_image = transformed['image']
            transformed_masks = transformed['masks']
            
            transformed_image_only = self.transforms[1](image=transformed_image)
            transformed_image = transformed_image_only['image']
            
            #print(transformed_image.shape, transformed_masks[0].shape, transformed_masks[1].shape)
            raster = torch.Tensor(np.transpose(transformed_image, (2, 0, 1)))
            target = torch.Tensor(transformed_masks)
            #target = torch.Tensor(np.transpose(transformed_masks, (2, 0, 1)))
            #print(raster.shape, target.shape)
            return (raster, target)
        
        else:
            raster, target = torch.Tensor(np.transpose(raster, (2, 0, 1))), torch.Tensor(np.transpose(target, (2, 0, 1)))
            return (raster, target)


class LargeRasterDataset(Dataset):
    def __init__(self, image_paths, transforms, 
                 median, iqr, normalize=False, 
                 bands='ALL', target='ALL', 
                 mask_mismatch=False, fractional_cover=False, 
                 return_fps=False):
        super().__init__()
        
        self.image_paths = image_paths
        self.transforms = transforms
        self.median = median.reshape(7, 1, 1)
        self.iqr = iqr.reshape(7, 1, 1)
        self.normalize = normalize
        self.bands = bands
        self.target = target
        self.mask_mismatch = mask_mismatch
        self.fractional_cover = fractional_cover
        self.return_fps = return_fps

    def __len__(self):
        ### Method to return number of data points
        return len(self.image_paths)

    def __getitem__(self, idx):
        ### Method to fetch indexed element

        image = rasterio.open(self.image_paths[idx]).read()
        #image = self.image_paths[idx]
        
        # Calculate the starting indices for the crop
        start_x = (image.shape[2] - 128) // 2
        start_y = (image.shape[1] - 128) // 2

        # Crop the image from the center
        image = image[:, start_y:start_y+128, start_x:start_x+128]

        raster = image[:-3]
        target = image[-3:-1]
        
        if self.fractional_cover:
            target[0] = target[0]/225
        
        mask = torch.Tensor(image[-1].astype(np.float16))
        
        if self.mask_mismatch:
            raster = np.where(mask == 1, 0, raster)
        
        if self.bands == 'PAN':
            raster = raster[-2:]
        
        if self.target == 'COVER':
            target = np.expand_dims(target[0], axis=0)
            
        elif self.target == 'DENSITY':
            target = np.expand_dims(target[1], axis=0)
        
        if self.normalize:
            if self.bands == 'ALL':
                cloud_mask = raster[-1]
                spectral_bands = raster[:-1]
                norm_raster = (spectral_bands - self.median) / self.iqr
                scaled_raster = (norm_raster - np.min(norm_raster)) / (np.max(norm_raster) - np.min(norm_raster))
                raster = np.concatenate((scaled_raster, np.expand_dims(cloud_mask, axis=0)), axis=0)
            else:
                cloud_mask = raster[1]
                spectral_bands = raster[0]
                norm_raster = (spectral_bands - self.median[-1]) / self.iqr[-1]
                scaled_raster = (norm_raster - np.min(norm_raster)) / (np.max(norm_raster) - np.min(norm_raster))
                raster = np.concatenate((np.expand_dims(scaled_raster, axis=0), np.expand_dims(cloud_mask, axis=0)), axis=0)
        
        # check to see if we are applying any transformations
        if self.transforms is not None:
            raster = np.transpose(raster, (1, 2, 0))
            target = np.transpose(target, (1, 2, 0))
            # apply the transformations to both image and its mask
            transformed = self.transforms[0](image=raster, masks=[target[:,:,0], target[:,:,1]])
            transformed_image = transformed['image']
            transformed_masks = transformed['masks']
            
            transformed_image_only = self.transforms[1](image=transformed_image)
            transformed_image = transformed_image_only['image']
            
            raster = torch.Tensor(np.transpose(transformed_image, (2, 0, 1)))
            target = torch.Tensor(transformed_masks)
            
            return (raster, target, mask)
        
        else:
            
            if self.return_fps:
                raster, target = torch.Tensor(raster.astype(np.float16)), torch.Tensor(target.astype(np.float16))
                return (raster, target, mask, self.image_paths[idx])
            
            raster, target = torch.Tensor(raster.astype(np.float16)), torch.Tensor(target.astype(np.float16))
            return (raster, target, mask)


class ExternalPredictionDataset(Dataset):
    def __init__(self, image_paths, transforms, median, iqr, normalize=False, bands='ALL', target='ALL', mask_mismatch=False, fractional_cover=False):
        super().__init__()
        
        self.image_paths = image_paths[:,0]
        self.ps_validation = image_paths[:,1]
        self.transforms = transforms
        self.median = median.reshape(7, 1, 1)
        self.iqr = iqr.reshape(7, 1, 1)
        self.normalize = normalize
        self.bands = bands
        self.target = target
        self.mask_mismatch = mask_mismatch
        self.fractional_cover = fractional_cover

    def __len__(self):
        ### Method to return number of data points
        return len(self.image_paths)

    def __getitem__(self, idx):
        ### Method to fetch indexed element

        image = rasterio.open(self.image_paths[idx]).read()
        ps_validation = rasterio.open(self.ps_validation[idx]).read().astype(np.float16)
        
        # Calculate the starting indices for the crop
        start_x = (image.shape[2] - 128) // 2
        start_y = (image.shape[1] - 128) // 2

        # Crop the image from the center
        image = image[:, start_y:start_y+128, start_x:start_x+128]
        
        start_x = (ps_validation.shape[2] - 128) // 2
        start_y = (ps_validation.shape[1] - 128) // 2
        
        ps_validation = ps_validation[:, start_y:start_y+128, start_x:start_x+128]
        
        raster = image[:-3]
        target = image[-3:-1]
        
        if self.fractional_cover:
            target[0] = target[0]/225
        
        mask = torch.Tensor(image[-1].astype(np.float16))
        
        if self.mask_mismatch:
            raster = np.where(mask == 1, 0, raster)
        
        if self.bands == 'PAN':
            raster = raster[-2:]
        
        if self.target == 'COVER':
            target = np.expand_dims(target[0], axis=0)
            
        elif self.target == 'DENSITY':
            target = np.expand_dims(target[1], axis=0)
        
        if self.normalize:
            if self.bands == 'ALL':
                cloud_mask = raster[-1]
                spectral_bands = raster[:-1]
                norm_raster = (spectral_bands - self.median) / self.iqr
                scaled_raster = (norm_raster - np.min(norm_raster)) / (np.max(norm_raster) - np.min(norm_raster))
                raster = np.concatenate((scaled_raster, np.expand_dims(cloud_mask, axis=0)), axis=0)
            else:
                cloud_mask = raster[1]
                spectral_bands = raster[0]
                norm_raster = (spectral_bands - self.median[-1]) / self.iqr[-1]
                scaled_raster = (norm_raster - np.min(norm_raster)) / (np.max(norm_raster) - np.min(norm_raster))
                raster = np.concatenate((np.expand_dims(scaled_raster, axis=0), np.expand_dims(cloud_mask, axis=0)), axis=0)
        
        # check to see if we are applying any transformations
        if self.transforms is not None:
            raster = np.transpose(raster, (1, 2, 0))
            target = np.transpose(target, (1, 2, 0))
            # apply the transformations to both image and its mask
            transformed = self.transforms[0](image=raster, masks=[target[:,:,0], target[:,:,1]])
            transformed_image = transformed['image']
            transformed_masks = transformed['masks']
            
            transformed_image_only = self.transforms[1](image=transformed_image)
            transformed_image = transformed_image_only['image']
            
            raster = torch.Tensor(np.transpose(transformed_image, (2, 0, 1)))
            target = torch.Tensor(transformed_masks)
            
            return (raster, target, mask, ps_validation)
        
        else:
            raster, target = torch.Tensor(raster.astype(np.float16)), torch.Tensor(target.astype(np.float16))
            return (raster, target, mask, ps_validation)


class LoadLowAndCoarse(Dataset):
    def __init__(self, image_paths, transforms, normalize=False):
        super().__init__()
        
        self.image_paths = image_paths
        self.transforms = transforms

    def __len__(self):
        ### Method to return number of data points
        return len(self.data)

    def __getitem__(self, idx):
        ### Method to fetch indexed element

        raster = self.data[idx][[0,1,2,3,4,5,6,9]]
        target = self.data[idx][-2:]
        
        raster = np.transpose(raster, (1, 2, 0))
        target = np.transpose(target, (1, 2, 0))
        
        # check to see if we are applying any transformations
        if self.transforms is not None:
            # apply the transformations to both image and its mask
            
            transformed = self.transforms[0](image=raster, masks=[target[:,:,0], target[:,:,1]])
            transformed_image = transformed['image']
            transformed_masks = transformed['masks']
            
            transformed_image_only = self.transforms[1](image=transformed_image)
            transformed_image = transformed_image_only['image']
            
            #print(transformed_image.shape, transformed_masks[0].shape, transformed_masks[1].shape)
            raster = torch.Tensor(np.transpose(transformed_image, (2, 0, 1)))
            target = torch.Tensor(transformed_masks)
            #target = torch.Tensor(np.transpose(transformed_masks, (2, 0, 1)))
            #print(raster.shape, target.shape)
            return (raster, target)
        
        else:
            raster, target = torch.Tensor(np.transpose(raster, (2, 0, 1))), torch.Tensor(np.transpose(target, (2, 0, 1)))
            return (raster, target)


class ShortestPath(Dataset):
    def __init__(self, data, transforms, normalize=False):
        super().__init__()
        
        self.data = data
        self.transforms = transforms

        ## Use data with  N,1,H,W
        #self.data = self.data.view(self.data.shape[0], 1, self.data.shape[1], self.data.shape[2])  

    def __len__(self):
        ### Method to return number of data points
        return len(self.data)

    def __getitem__(self, idx):
        ### Method to fetch indexed element
        data = self.data[idx]

        image_path = list(data.keys())[0]
        target = list(data.values())[0]
        
        raster = rasterio.open(image_path).read().astype(np.float32)
        
        # Convert to torch tensor
        target = torch.tensor(raster[4:,:,:], dtype=torch.float)
        
        
        raster = torch.tensor(raster[0:4:,:,:], dtype=torch.float)
        #print(f"[INFO] Loading image with shape {raster.shape}")
        
        # check to see if we are applying any transformations
        if self.transforms is not None:
            # apply the transformations to both image and its mask
            raster = self.transforms(raster)
            target = self.transforms(target)
        # return a tuple of the image and its mask
        
        return (raster, target)


class PredictionDataset(Dataset):
    def __init__(self, image_paths, transforms, normalize=False):
        super().__init__()
        
        self.image_paths = image_paths
        self.transforms = transforms
        self.images_to_exclude = [f"download.cloudMask{i}.tif" for i in range(0, 100)]
        

        ## Use data with  N,1,H,W
        #self.data = self.data.view(self.data.shape[0], 1, self.data.shape[1], self.data.shape[2])  

    def __len__(self):
        ### Method to return number of data points
        return len(self.image_paths)

    def __getitem__(self, idx):
        ### Method to fetch indexed element

        image_path = self.image_paths[idx]
            
        raster_paths = [image for image in image_path
                        if os.path.basename(image) not in self.images_to_exclude]
        
        raster_paths = [raster_paths[2], raster_paths[1], raster_paths[5], 
                        raster_paths[6], raster_paths[3], raster_paths[7], 
                        raster_paths[4], raster_paths[0]]
        
        rasters = [rasterio.open(image).read() for image in raster_paths]
        
        min_width = min(array.shape[2] for array in rasters if array.shape[2] > 0)
        min_height = min(array.shape[1] for array in rasters if array.shape[1] > 0)
        
        rasters[6] = (rasters[6]*10000).astype(np.uint16)
        
        # Resize each array to the minimum width and height
        rasters = [array[:, :min_height, :min_width] for array in rasters]
        
        raster = np.concatenate(rasters, axis=0).astype(np.float32)
        
        raster = torch.Tensor(raster).unsqueeze(0)
        
        image_dir = raster_paths[0]
        
        with rasterio.open(image_dir) as src:
            out_meta = src.meta.copy()
        
        # check to see if we are applying any transformations
        if self.transforms is not None:
            # apply the transformations to both image and its mask
            raster = self.transforms(raster)
        
        # return a tuple of the image and its mask
        return (raster, image_dir, out_meta)