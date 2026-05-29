# import the necessary packages
import torch
import os
import datetime

def print_config_summary(config):
    print("Configuration Summary:")
    for key in dir(config):
        if key.isupper():
            print(f"{key}: {getattr(config, key)}")

# dataset parameters
image_dataset_dir = "/home/rene1337/RSCPH/Data/combined_training_masked"
utm_zones = ["ALL"]
calc_stats = False
cluster_dataset = False
rebuild_dataset = True
rebuild_clustered_dataset = False
remove_mismatched = False
training_shape_fp = "/mnt/sdc/tree_density_and_coverage/shapefiles/merged_filtered_clipped_clean_training_no_desert.gpkg"
clustered_training_shape_fp = "/mnt/sdc/tree_density_and_coverage/shapefiles/merged_filtered_clipped_clean_training_no_desert_clustered.pkl"

train_data_dir = "/home/rene1337/RSCPH/Data/vegetation_mask_model/training_data"

num_epochs = 500
num_classes = 2
num_channels = 8
num_levels = 5
batch_size = 128

test_split = 0.3
valid_split = 0.1

device = "cuda" if torch.cuda.is_available() else "cpu"
pin_memory = True if device == "cuda" else False

median_path = "/home/rene1337/RSCPH/vegetation_mask_model/stats/median.npy"
iqr_path = "/home/rene1337/RSCPH/vegetation_mask_model/stats/iqr.npy"
mean_path = "/home/rene1337/RSCPH/vegetation_mask_model/stats/mean.npy"
std_path = "/home/rene1337/RSCPH/vegetation_mask_model/stats/std.npy"

canopy_weights = "/home/rene1337/RSCPH/vegetation_mask_model/stats/canopy_weights.npy"
density_weights = "/home/rene1337/RSCPH/vegetation_mask_model/stats/density_weights.npy"
mismatched_dict_path = "/home/rene1337/RSCPH/vegetation_mask_model/stats/mismatched_dict.pkl"

weights_dir = f"/mnt/sdb/weights/{datetime.datetime.now().date()}"
model_path = weights_dir

# Define sweep config
sweep_config = {
    "method": "bayes",
    "name": "sweep",
    "metric": {"goal": "minimize", "name": "rmse_test_canopy_loss"},
    "parameters": {
        "learning_rate": {"values": [0.1, 0.01, 0.001]},
        "lr_scheduler": {"values": ["StepLR", "MultiStepLR", "ExponentialLR", "CosineAnnealingLR", "ReduceLROnPlateau"]},
        "lr_step_size": {"values": [10, 20, 30, 40, 50]}, #StepLR
        "lr_gamma": {"values": [0.1, 0.5, 0.9, 0.95, 0.99]}, 
        "lr_milestones": {"values": [[10, 20, 30, 40, 50], [20, 40, 60, 80, 100], [5, 10, 15, 20, 25]]}, # "MultiStepLR"
        "lr_T_max": {"values": [10, 20, 30, 40, 50]}, # "CosineAnnealingLR"
        "lr_eta_min": {"values": [0.00001, 0.0001, 0.001, 0.01, 0.1]}, # "CosineAnnealingLR"
        "lr_reduce_mode": {"values": ["min", "max"]}, # "ReduceLROnPlateau"
        "lr_reduce_factor": {"values": [0.1, 0.5, 0.9, 0.95, 0.99]}, # "ReduceLROnPlateau"
        "lr_reduce_patience": {"values": [5, 10, 15, 20, 25]}, # "ReduceLROnPlateau"
        "lr_reduce_threshold": {"values": [0.0001, 0.001, 0.01, 0.1, 1]}, # "ReduceLROnPlateau"
        "lr_reduce_cooldown": {"values": [5, 10, 15, 20, 25]}, # "ReduceLROnPlateau"
        "lr_reduce_min_lr": {"values": [0.00001, 0.0001, 0.001, 0.01, 0.1]}, # "ReduceLROnPlateau"
        "optimizer": {"values": ["Adam", "SGD"]},
        "weight_decay": {"values": [0.0000001, 0.000001, 0.00001, 0.0001, 0.001]},
        "momentum": {"values": [0.9, 0.95, 0.99]},
        "augment": {"values": [False, False]},
        "bands": {"values": ["ALL"]},
        "target": {"values": ["ALL"]}, #"CANOPY"
        "loss_function": {"values": ["Masked"]}, #"L1_Smooth", "Weighted", 
        "normalize": {"values": [True, False]},
        "rebuild_clustered_dataset": {"values": [False, False]},
        "remove_mismatched": {"values": [True, True]},
        "mask_scanlines": {"values": [True, True]},
        "mask_mismatch": {"values": [True, True]},
        "mismatch_threshold": {"values": [5, 10, 20, 30, 50]}, #, 10, 20, 30, 50
        }

    }

run_config = {"architecture": "CNN",
        "batch_size": 128,
        "epochs": num_epochs,
        "device": device,
        "num_classes": num_classes,
        "num_channels": num_channels,
        "num_levels": num_levels,
        "input_image_width": 128,
        "input_image_height": 128,
        "median_path": median_path,
        "iqr_path": iqr_path,
        "mean_path": mean_path,
        "std_path": std_path,
        "image_dataset_dir": image_dataset_dir,
        "model_path": model_path,
        "training_data_path": train_data_dir,
        "canopy_weights": canopy_weights,
        "density_weights": density_weights,
        "utm_zones": utm_zones,
        "calc_stats": calc_stats,
        "cluster_dataset": cluster_dataset,
        "rebuild_dataset": rebuild_dataset,
        "training_shape_fp": training_shape_fp,
        "clustered_training_shape_fp": clustered_training_shape_fp,
        "test_split": test_split,
        "valid_split": valid_split,
        "weights_dir": weights_dir,
        "mismatched_dict_path": mismatched_dict_path,}


os.makedirs(weights_dir, exist_ok=True)
os.makedirs(image_dataset_dir, exist_ok=True)