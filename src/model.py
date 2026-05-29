# import the necessary packages
from . import config
from torch.nn import ConvTranspose2d
from torch.nn import Conv2d
from torch.nn import MaxPool2d
from torch.nn import Module
from torch.nn import ModuleList
from torch.nn import ReLU
from torchvision.transforms import CenterCrop
from torch.nn import functional as F
import torch
from .core import *


'''class Block(Module):
	def __init__(self, inChannels, outChannels):
		super().__init__()
		# store the convolution and RELU layers
		self.conv1 = Conv2d(inChannels, outChannels, 3)
		self.relu = ReLU()
		self.conv2 = Conv2d(outChannels, outChannels, 3)
	def forward(self, x):
		# apply CONV => RELU => CONV block to the inputs and return it
		return self.conv2(self.relu(self.conv1(x)))


class Encoder(Module):
	def __init__(self, channels=(3, 16, 32, 64)):
		super().__init__()
		# store the encoder blocks and maxpooling layer
		self.encBlocks = ModuleList(
			[Block(channels[i], channels[i + 1])
			 	for i in range(len(channels) - 1)])
		self.pool = MaxPool2d(2)
	def forward(self, x):
		# initialize an empty list to store the intermediate outputs
		blockOutputs = []
		# loop through the encoder blocks
		for block in self.encBlocks:
			# pass the inputs through the current encoder block, store
			# the outputs, and then apply maxpooling on the output
			x = block(x)
			blockOutputs.append(x)
			x = self.pool(x)
		# return the list containing the intermediate outputs
		return blockOutputs


class Decoder(Module):
	def __init__(self, channels=(64, 32, 16)):
		super().__init__()
		# initialize the number of channels, upsampler blocks, and
		# decoder blocks
		self.channels = channels
		self.upconvs = ModuleList(
			[ConvTranspose2d(channels[i], channels[i + 1], 2, 2)
			 	for i in range(len(channels) - 1)])
		self.dec_blocks = ModuleList(
			[Block(channels[i], channels[i + 1])
			 	for i in range(len(channels) - 1)])
	def forward(self, x, encFeatures):
		# loop through the number of channels
		for i in range(len(self.channels) - 1):
			# pass the inputs through the upsampler blocks
			x = self.upconvs[i](x)
			# crop the current features from the encoder blocks,
			# concatenate them with the current upsampled features,
			# and pass the concatenated output through the current
			# decoder block
			encFeat = self.crop(encFeatures[i], x)
			x = torch.cat([x, encFeat], dim=1)
			x = self.dec_blocks[i](x)
		# return the final decoder output
		return x
	def crop(self, encFeatures, x):
		# grab the dimensions of the inputs, and crop the encoder
		# features to match the dimensions
		(_, _, H, W) = x.shape
		encFeatures = CenterCrop([H, W])(encFeatures)
		# return the cropped features
		return encFeatures


class UNet(Module):
	def __init__(self, encChannels=(3, 16, 32, 64),
		 decChannels=(64, 32, 16),
		 nbClasses=1, retainDim=True,
		 outSize=(config.INPUT_IMAGE_HEIGHT,  config.INPUT_IMAGE_WIDTH)):
		super().__init__()
		# initialize the encoder and decoder
		self.encoder = Encoder(encChannels)
		self.decoder = Decoder(decChannels)
		# initialize the regression head and store the class variables
		self.head = Conv2d(decChannels[-1], nbClasses, 1)
		self.retainDim = retainDim
		self.outSize = outSize
  
  
def forward(self, x):
		# grab the features from the encoder
		encFeatures = self.encoder(x)
		# pass the encoder features through decoder making sure that
		# their dimensions are suited for concatenation
		decFeatures = self.decoder(encFeatures[::-1][0],
			encFeatures[::-1][1:])
		# pass the decoder features through the regression head to
		# obtain the segmentation mask
		map = self.head(decFeatures)
		# check to see if we are retaining the original output
		# dimensions and if so, then resize the output to match them
		if self.retainDim:
			map = F.interpolate(map, self.outSize)
		# return the segmentation map
		return map'''


class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.batch2 = nn.BatchNorm2d(128)
        self.down2 = Down(128, 256)
        #self.dropout2 = nn.Dropout(0.2)
        self.batch3 = nn.BatchNorm2d(256)
        self.down3 = Down(256, 512)
        #self.dropout3 = nn.Dropout(0.2)
        self.batch4 = nn.BatchNorm2d(512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        #self.dropout4 = nn.Dropout(0.2)
        self.batch5 = nn.BatchNorm2d(1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        #self.dropout5 = nn.Dropout(0.2)
        self.batch6 = nn.BatchNorm2d(512 // factor)
        self.up2 = Up(512, 256 // factor, bilinear)
        #self.dropout6 = nn.Dropout(0.2)
        self.batch7 = nn.BatchNorm2d(256 // factor)
        self.up3 = Up(256, 128 // factor, bilinear)
        #self.dropout7 = nn.Dropout(0.2)
        self.batch8 = nn.BatchNorm2d(128 // factor)
        self.up4 = Up(128, 64, bilinear)
        self.dropout8 = nn.Dropout(0.2)
        self.outc = OutConv(64, self.n_classes)
        

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x2 = self.batch2(x2)
        x3 = self.down2(x2)
        #x3 = self.dropout2(x3)
        x3 = self.batch3(x3)
        x4 = self.down3(x3)
        #x4 = self.dropout3(x4)
        x4 = self.batch4(x4)
        x5 = self.down4(x4)
        #x5 = self.dropout4(x5)
        x5 = self.batch5(x5)
        x = self.up1(x5, x4)
        #x = self.dropout5(x)
        x = self.batch6(x)
        x = self.up2(x, x3)
        #x = self.dropout6(x)
        x = self.batch7(x)
        x = self.up3(x, x2)
        #x = self.dropout7(x)
        x = self.batch8(x)
        x = self.up4(x, x1)
        x = self.dropout8(x)
        logits = self.outc(x)
        return logits

    def use_checkpointing(self):
        self.inc = torch.utils.checkpoint(self.inc)
        self.down1 = torch.utils.checkpoint(self.down1)
        self.down2 = torch.utils.checkpoint(self.down2)
        self.down3 = torch.utils.checkpoint(self.down3)
        self.down4 = torch.utils.checkpoint(self.down4)
        self.up1 = torch.utils.checkpoint(self.up1)
        self.up2 = torch.utils.checkpoint(self.up2)
        self.up3 = torch.utils.checkpoint(self.up3)
        self.up4 = torch.utils.checkpoint(self.up4)
        self.outc = torch.utils.checkpoint(self.outc)

        
class UNetQR(nn.Module):
    def __init__(self, n_channels, n_classes, quantiles, bilinear=False):
        super(UNetQR, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.quantiles = quantiles
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.batch2 = nn.BatchNorm2d(128)
        self.down2 = Down(128, 256)
        #self.dropout2 = nn.Dropout(0.2)
        self.batch3 = nn.BatchNorm2d(256)
        self.down3 = Down(256, 512)
        #self.dropout3 = nn.Dropout(0.2)
        self.batch4 = nn.BatchNorm2d(512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        #self.dropout4 = nn.Dropout(0.2)
        self.batch5 = nn.BatchNorm2d(1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        #self.dropout5 = nn.Dropout(0.2)
        self.batch6 = nn.BatchNorm2d(512 // factor)
        self.up2 = Up(512, 256 // factor, bilinear)
        #self.dropout6 = nn.Dropout(0.2)
        self.batch7 = nn.BatchNorm2d(256 // factor)
        self.up3 = Up(256, 128 // factor, bilinear)
        #self.dropout7 = nn.Dropout(0.2)
        self.batch8 = nn.BatchNorm2d(128 // factor)
        self.up4 = Up(128, 64, bilinear)
        self.dropout8 = nn.Dropout(0.2)
        self.outc = OutConvQR(64, self.n_classes, len(self.quantiles))
        
        #dropout2d

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x2 = self.batch2(x2)
        x3 = self.down2(x2)
        #x3 = self.dropout2(x3)
        x3 = self.batch3(x3)
        x4 = self.down3(x3)
        #x4 = self.dropout3(x4)
        x4 = self.batch4(x4)
        x5 = self.down4(x4)
        #x5 = self.dropout4(x5)
        x5 = self.batch5(x5)
        x = self.up1(x5, x4)
        #x = self.dropout5(x)
        x = self.batch6(x)
        x = self.up2(x, x3)
        #x = self.dropout6(x)
        x = self.batch7(x)
        x = self.up3(x, x2)
        #x = self.dropout7(x)
        x = self.batch8(x)
        x = self.up4(x, x1)
        x = self.dropout8(x)
        logits = self.outc(x)
        return logits

    def use_checkpointing(self):
        self.inc = torch.utils.checkpoint(self.inc)
        self.down1 = torch.utils.checkpoint(self.down1)
        self.down2 = torch.utils.checkpoint(self.down2)
        self.down3 = torch.utils.checkpoint(self.down3)
        self.down4 = torch.utils.checkpoint(self.down4)
        self.up1 = torch.utils.checkpoint(self.up1)
        self.up2 = torch.utils.checkpoint(self.up2)
        self.up3 = torch.utils.checkpoint(self.up3)
        self.up4 = torch.utils.checkpoint(self.up4)
        self.outc = torch.utils.checkpoint(self.outc)