from argparse import ArgumentParser
from collections import OrderedDict
import numpy as np
import os
from sklearn.model_selection import train_test_split
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
# from torchsummary import summary as torchsummary_summary
from torch.utils.data import Dataset, Subset, DataLoader, WeightedRandomSampler, random_split
from timesfm.model import TimesFM 
import wandb

#_____________________________________________ Datasets Libraries Load ______________________________________________________________#
from dataloaders.load_utsd import UTSDataset
from dataloaders.load_nyiso import NYISODataset

#_____________________________________________ Models Libraries Load ______________________________________________________________#
#from models.

#_____________________________________________ Training Libraries Load ______________________________________________________________#
from trainers.train_ts import TrainValidsTestTimeSeriesForecasting

#_____________________________________________ Utils Libraries Load ______________________________________________________________#
from utils.configs_timeseries import get_timeseries_args


def main():
    args = get_timeseries_args()

    # Set random seed for reproducibility
    seed_value = 42
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    # Create a dedicated generator for random_split
    generator = torch.Generator().manual_seed(seed_value)

    is_cuda = torch.cuda.is_available()
    print(torch.cuda.device_count())

    if is_cuda:
        device = torch.device("cuda:"+args.device)
        print("GPU is available")
    else:
        device = torch.device("cpu")
        print("GPU not available, CPU used")
    print(device)
    
    ###################################################################################################################
    ### Define the model ##############################################################################################
    ###################################################################################################################
    model = TimesFM.from_pretrained("google/timesfm-1.0-200m-pytorch")
    model.eval()

    ###################################################################################################################
    ### Load the dataset ##############################################################################################
    ###################################################################################################################
    # Instantiate the full dataset
    nyiso_dataset = NYISODataset(
        data_path='lbmp_dam_h',
        input_seq_len=24,
        output_seq_len=24,
        stride=24
    )

    # Compute train / valid / test split sizes
    n = len(nyiso_dataset)
    n_train = int(n * 0.7)
    n_valid   = int(n * 0.2)
    n_test  = n - n_train - n_valid

    # Define index ranges (contiguous to preserve time order)
    train_idx = list(range(0, n_train))
    valid_idx   = list(range(n_train, n_train + n_valid))
    test_idx  = list(range(n_train + n_valid, n))

    train_ds = Subset(nyiso_dataset, train_idx)
    valid_ds   = Subset(nyiso_dataset, valid_idx)
    test_ds  = Subset(nyiso_dataset, test_idx)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)
    valid_loader   = DataLoader(valid_ds,   batch_size=args.batch_size, shuffle=False, drop_last=False)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, drop_last=False)

    # now you have 70%/20%/10% of your sliding-window samples in order
    print(f"Train samples: {len(train_ds)}, Validation samples: {len(valid_ds)}, Test samples: {len(test_ds)}")
    # Check the first batch
    for batch in train_loader:
        print(f"Input shape: {batch['input'].shape}, Target shape: {batch['target'].shape}")
        break

    ###################################################################################################################
    ### Define the training method ####################################################################################
    ###################################################################################################################

    results_name = args.model_name + "_age_estimation_"
    if args.split == 'train_test':
        if args.train_or_results == "train":
            print("Training with train_test split - train under construction...")
        elif args.train_or_results == "results":
            print("Training with train_test split - results under construction...")
    elif args.split == "train_valid_test":
        if args.train_or_results == "train":
            wandb_run = wandb.init(project="age-estimation", config={
                "architecture": args.model_name,
                "dataset": args.dataset_combination,
                "age_groups": args.age_groups,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "optimizer": args.optimizer,
                "learning_rate": args.learning_rate,
                "lr_scheduler": args.learning_rate_scheduler,
                "criterion": nn.MSELoss()
            })
            tvt_trainer = TrainValidsTestTimeSeriesForecasting(
                age_groups=args.age_groups,
                wandb_run=wandb_run,
                model=model, 
                train_loader=train_loader, 
                valid_loader=valid_loader,
                test_loaders=test_loader,
                epochs=args.epochs, 
                optimizer=args.optimizer, 
                criterion=nn.MSELoss(),
                lr=args.learning_rate, 
                lr_scheduler=args.learning_rate_scheduler,
                model_state=results_name + "model_" + args.date, 
                csv_results_filename=results_name + args.date,
                checkpoint=args.checkpoint, 
                pretrained_or_simple=args.pretrained_or_scratch_model,
                device=device,
                early_stopping=args.early_stopping,
                in_media_train=args.in_media_train,
                pretrained_model_path=None, 
                production_or_development=args.production_or_development
            )

            for i in range(0, args.epochs):
                if tvt_trainer.get_stop_training() == False:
                    tvt_trainer.train_one_epoch(epoch=i)
                    # print(100*"=")
                    # tvt_trainer.validate(epoch=i)
            tvt_trainer.evaluate()
            tvt_trainer.close_trainer()
                
        elif args.train_or_results == "results":
            print("Training with train_valid_test split - results under construction...")
        
        else:
            print("Wrong choice for the type of the problem! Options are : train, results")
            sys.exit()
    else:
        print("Wrong choice for the type of the problem! Options are : train_test, train_valid_test")
        sys.exit()

    ###################################################################################################################
    ### Define the evaluation method ##################################################################################
    ###################################################################################################################
     
    # # 4. Inference loop
    # all_preds = []
    # with torch.no_grad():
    #     for batch in test_loader:
    #         x = batch["input"]            # shape [16, 24]
    #         x = x.unsqueeze(-1)           # → [16, 24, 1]  (add feature dim)
            
    #         # TimesFM’s .generate(...) takes context and a horizon
    #         out = model.generate(x, horizon=nyiso_dataset.output_seq_len)
            
    #         # out["predictions"] is [batch, horizon, 1]
    #         preds = out["predictions"].squeeze(-1)  # → [16, 24]
    #         all_preds.append(preds)

    # # concatenate to [num_windows, 24]
    # all_preds = torch.cat(all_preds, dim=0)
    # print(f"Predictions shape: {all_preds.shape}")  # → [num_windows, 24]
    # # Convert to numpy array
    # all_preds = all_preds.cpu().numpy()
    # print(f"Predictions shape: {all_preds.shape}")  # → [num_windows, 24]
    # # print predictions
    # print(all_preds)
    
    
    return None 

if __name__ == "__main__":
    main()