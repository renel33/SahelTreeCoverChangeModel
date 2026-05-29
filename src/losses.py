import torch 
from torch import nn
from torch.nn import functional
import numpy as np
from src import config as cfg


class PinballLoss(nn.Module):
    """
    Calculates the quantile loss function.

    Attributes
    ----------
    self.pred : torch.tensor
        Predictions.
    self.target : torch.tensor
        Target to predict.
    self.quantiles : torch.tensor
    """
    def __init__(self, quantiles):
        super(PinballLoss, self).__init__()
        self.pred = None
        self.targes = None
        self.quantiles = quantiles
        
    def forward(self, pred, target):
        """
        Computes the loss for the given prediction.
        """
        error = target - pred
        upper =  self.quantiles * error
        lower = (self.quantiles - 1) * error 

        losses = torch.max(lower, upper)
        loss = torch.mean(torch.sum(losses, dim=1))
        return loss

class SmoothPinballLoss(nn.Module):
    """
    Smoth version of the pinball loss function.

    Parameters
    ----------
    quantiles : torch.tensor
    alpha : int
        Smoothing rate.

    Attributes
    ----------
    self.pred : torch.tensor
        Predictions.
    self.target : torch.tensor
        Target to predict.
    self.quantiles : torch.tensor
    """
    def __init__(self, quantiles, alpha=0.001):
        super(SmoothPinballLoss,self).__init__()
        self.pred = None
        self.targes = None
        self.quantiles = quantiles
        self.alpha = alpha

    def forward(self, pred, target):
        """
        Computes the loss for the given prediction.
        """
        error = target - pred
        q_error = self.quantiles * error
        beta = 1 / self.alpha
        soft_error = functional.softplus(-error, beta)

        losses = q_error + soft_error
        loss = torch.mean(torch.sum(losses, dim=1))
        return loss
    

class QuantileLoss(nn.Module):
    def __init__(self, quantiles):
        super().__init__()
        self.quantiles = quantiles # [0.05, 0.5, 0.95]
        
    def forward(self, preds, target):
        assert not target.requires_grad
        assert preds.size(0) == target.size(0)
        losses = []
        # loop through quantiles and calculate loss for each
        for i, q in enumerate(self.quantiles):
            # preds shape (batch_size, channel*len(quantiles), height, width)
            preds_sub = preds[:, i*target.shape[1]:(i+1)*target.shape[1], ...]
            errors = target - preds_sub
            losses.append(torch.max((q-1) * errors, q * errors).unsqueeze(1))
        loss = torch.mean(torch.sum(torch.cat(losses, dim=1), dim=1))
        return loss
        
            
class SampleWeightedLoss(nn.Module):
    def __init__(self, loss_key='MSE', norm_batch=True):
        super(SampleWeightedLoss, self).__init__()
        self.norm_batch = norm_batch

        if loss_key == 'MSE':
            self.loss_fun = torch.nn.MSELoss(reduction='none')
        elif loss_key == 'GNLL':
            self.loss_fun = torch.nn.GaussianNLL(reduction='none')
        elif loss_key == 'SL1':
            self.loss_fun = torch.nn.SmoothL1Loss(reduction='none')
        else:
            raise ValueError('Sample weighted loss is not yet implemented for loss_key={}'.format(loss_key))

    def __call__(self, output, target, sample_weights, variance=None):
        if self.norm_batch:
            # normalize sample weights over batch
            sample_weights = sample_weights / sample_weights.sum()

        if variance is None:
            loss_values = self.loss_fun(output, target)
        else:
            loss_values = self.loss_fun(output, variance, target)

        sample_weights = torch.Tensor(np.take(sample_weights[1], target.cpu())).cuda()
        
        if loss_values.dim() == 2:  # FocalLoss returns 2D tensor with reduction='none'
            sample_weights = sample_weights[:, None]
            sample_weights = sample_weights.expand_as(loss_values)
            
        loss = torch.mul(loss_values, sample_weights).sum()
        return loss
    

class MaskedLoss(nn.Module):
    def __init__(self, loss_key='MSE', norm_batch=True):
        super(MaskedLoss, self).__init__()
        self.norm_batch = norm_batch

        if loss_key == 'MSE':
            self.loss_fun = torch.nn.MSELoss(reduction='none')
        elif loss_key == 'GNLL':
            self.loss_fun = torch.nn.GaussianNLL(reduction='none')
        elif loss_key == 'SL1':
            self.loss_fun = torch.nn.SmoothL1Loss(reduction='none')
        else:
            raise ValueError('Sample weighted loss is not yet implemented for loss_key={}'.format(loss_key))
        
    def forward(self, preds, target, mask=None, mask_loss=True):
        #assert not target.requires_grad
        assert preds.size(0) == target.size(0)

        loss_values = self.loss_fun(preds, target)
        if mask_loss:
            if loss_values.shape[1] == 2:
                mask = torch.concatenate((mask.unsqueeze(1), mask.unsqueeze(1)), dim=1)
                masked = torch.where(mask==0, torch.nan, loss_values)
                loss = torch.nanmean(masked)
            else:
                mask = torch.Tensor(mask).unsqueeze(1)
                masked = torch.where(mask==0, torch.nan, loss_values)
                loss = torch.nanmean(masked)
        else:
            loss = torch.mean(loss_values)
        
        return loss