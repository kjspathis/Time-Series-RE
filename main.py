from argparse import ArgumentParser
from collections import OrderedDict
from datasets import DatasetDict
import numpy as np
import os
from sklearn.model_selection import train_test_split
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
# from torchsummary import summary as torchsummary_summary
from torch.utils.data import Dataset, Subset, DataLoader, WeightedRandomSampler, random_split
import timesfm
import wandb

# from transformers import Trainer, TrainingArguments
# from transformers import AutoModelForTimeSeriesForecasting, TimeSeriesTransformerConfig


#_____________________________________________ Datasets Libraries Load ______________________________________________________________#
#from dataloaders.load_utsd import UTSDataset # ModuleNotFoundError: No module named 'datasets'
#from dataloaders.load_nyiso import NYISODataset
from dataloaders.load_dam_price_data import TimeSeriesDatasetPT, TimeSeriesDatasetHF

#_____________________________________________ Models Libraries Load ______________________________________________________________#
from models.lstm import LSTM
#from transformers import AutoModelForCausalLM
from models.epf_transformer import BaseDailyElectricTransformer

#_____________________________________________ Training Libraries Load ______________________________________________________________#
from trainers.train_ts import TrainValidsTestTimeSeriesForecasting
from trainers.results_onthefly import ResultsOnTheFlyTSForecasting

#_____________________________________________ Utils Libraries Load ______________________________________________________________#
from utils.configs_timeseries import get_timeseries_args
from utils.load_config_ts import load_timeseries_args


def main():
    # args = get_timeseries_args()
    args = load_timeseries_args()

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
        # print(f"GPU is available - {torch.cuda.get_device_name(int(args.device))} used")
        print(f"GPU is available - {device} used")
    else:
        device = torch.device("cpu")
        print("GPU not available, CPU used")
    
    ###################################################################################################################
    ### Define the model ##############################################################################################
    ###################################################################################################################
    if args.model_arch.model_name == "timesfm":
        model = timesfm.TimesFm(
            hparams=timesfm.TimesFmHparams(
                backend=device,          
                horizon_len=args.model_arch.timesfm.output_size,      
                # context_len is auto-chosen, but since Xs are length 24, the model will see exactly 24
            ),
            checkpoint=timesfm.TimesFmCheckpoint(
                huggingface_repo_id="google/timesfm-1.0-200m-pytorch"
            ),
        )
        
    elif args.model_arch.model_name == "informer":
        print("Using Informer model for time series forecasting")
        # # Define the configuration for the Informer model
        # config = TimeSeriesTransformerConfig(
        #     d_model=512,
        #     nhead=8,
        #     num_encoder_layers=6,
        #     num_decoder_layers=6,
        #     dim_feedforward=2048,
        #     dropout=0.1,
        #     activation='relu',
        #     output_attention=True,
        #     normalize_before=True,
        #     return_dict=True
        # )
        # model = AutoModelForTimeSeriesForecasting.from_config(config)
        
        model = AutoModelForTimeSeriesForecasting.from_pretrained("huggingface/informer-energy")

    elif args.model_arch.model_name == "transformer":
        print("Using Transformer model for time series forecasting")
    
    elif args.model_arch.model_name == "lstm":
        # Define the LSTM model here
        # model = LSTMModel(input_size, hidden_size, num_layers, output_size)
        model = LSTM(
            input_size=args.model_arch.lstm.input_size, 
            output_size=args.model_arch.lstm.output_size, 
            hidden_size=args.model_arch.lstm.hidden_size, 
            num_layers=args.model_arch.lstm.num_layers
        )

    else:
        print("Wrong choice for the model name! Options are : timesfm, informer, transformer")
        sys.exit()

    ###################################################################################################################
    ### Load the dataset ##############################################################################################
    ###################################################################################################################
    # Instantiate the NYUISO dataset
    # nyiso_dataset = NYISODataset(
    #     data_path='lbmp_dam_h',
    #     input_seq_len=24,
    #     output_seq_len=24,
    #     stride=24
    # )

    # # Compute train / valid / test split sizes
    # n = len(nyiso_dataset)
    # n_train = int(n * 0.7)
    # n_valid   = int(n * 0.2)
    # n_test  = n - n_train - n_valid

    # # Define index ranges (contiguous to preserve time order)
    # train_idx = list(range(0, n_train))
    # valid_idx   = list(range(n_train, n_train + n_valid))
    # test_idx  = list(range(n_train + n_valid, n))

    # train_ds = Subset(nyiso_dataset, train_idx)
    # valid_ds   = Subset(nyiso_dataset, valid_idx)
    # test_ds  = Subset(nyiso_dataset, test_idx)

    # train_loader = DataLoader(train_ds, batch_size=args.train.batch_size, shuffle=False, drop_last=False)
    # valid_loader   = DataLoader(valid_ds,   batch_size=args.train.batch_size, shuffle=False, drop_last=False)
    # test_loader  = DataLoader(test_ds,  batch_size=args.train.batch_size, shuffle=False, drop_last=False)

    # # now you have 70%/20%/10% of your sliding-window samples in order
    # print(f"Train samples: {len(train_ds)}, Validation samples: {len(valid_ds)}, Test samples: {len(test_ds)}")
    # # Check the first batch
    # for batch in train_loader:
    #     print(f"Input shape: {batch['input'].shape}, Target shape: {batch['target'].shape}")
    #     break

    if args.dataset.ds_name == "Rener": 
        if args.pytorch_or_huggingface == "pytorch":
            pt_dataset = TimeSeriesDatasetPT(
                data_filename=args.dataset.path_to_datasets+'samples/Rener/All_Markets_merged.xlsx',
                x_len=24,
                y_len=24
            )

            # Compute split sizes
            n_pt_dataset = len(pt_dataset)
            n_train_pt = int(n_pt_dataset * 0.7)
            n_valid_pt = int(n_pt_dataset * 0.2)
            n_test = n_pt_dataset - n_train_pt - n_valid_pt

            # Define index ranges
            train_idx_pt = list(range(0, n_train_pt))
            valid_idx_pt = list(range(n_train_pt, n_train_pt + n_valid_pt))
            test_idx_pt  = list(range(n_train_pt + n_valid_pt, n_pt_dataset))

            # Create subset datasets
            train_ds_pt = Subset(pt_dataset, train_idx_pt)
            valid_ds_pt = Subset(pt_dataset, valid_idx_pt)
            test_ds_pt  = Subset(pt_dataset, test_idx_pt)

            # Create data loaders
            train_loader_pt = DataLoader(train_ds_pt, batch_size=args.train.batch_size, shuffle=False)
            valid_loader_pt = DataLoader(valid_ds_pt, batch_size=args.train.batch_size, shuffle=False)
            test_loader_pt  = DataLoader(test_ds_pt, batch_size=args.train.batch_size, shuffle=False)
            
            # Print dataset sizes
            print(f"Train samples: {len(train_ds_pt)}, Validation samples: {len(valid_ds_pt)}, Test samples: {len(test_ds_pt)}")
            # Check the first batch
            # for pt_x, pt_y in train_loader_pt:
            #     print(f"Input shape: {pt_x.shape}, Target shape: {pt_y.shape}")
            #     print(f"Input sample: {pt_x[0]}, Target sample: {pt_y[0]}")
            #     break

        elif args.pytorch_or_huggingface == "huggingface":
            hf_dataset_obj = TimeSeriesDatasetHF(
                data_filename=args.dataset.path_to_datasets+'samples/Rener/All_Markets_merged.xlsx',
                x_len=24,
                y_len=24
            )
            hf_dataset = hf_dataset_obj.to_hf_dataset()

            # Total number of samples
            n_hf_dataset = len(hf_dataset)

            # Compute sizes
            n_train_hf = int(n_hf_dataset * 0.7)
            n_valid_hf = int(n_hf_dataset * 0.2)
            n_test_hf  = n_hf_dataset - n_train_hf - n_valid_hf

            # Create index ranges
            train_idx_hf = list(range(0, n_train_hf))
            valid_idx_hf = list(range(n_train_hf, n_train_hf + n_valid_hf))
            test_idx_hf  = list(range(n_train_hf + n_valid_hf, n_hf_dataset))

            # Perform splits
            train_ds_hf = hf_dataset.select(train_idx_hf)
            valid_ds_hf = hf_dataset.select(valid_idx_hf)
            test_ds_hf  = hf_dataset.select(test_idx_hf)

            # Optionally wrap in DatasetDict (for Hugging Face compatibility)
            split_dataset = DatasetDict({
                "train": train_ds_hf,
                "validation": valid_ds_hf,
                "test": test_ds_hf
            })
        else:
            print("Wrong choice for the pytorch or huggingface option! Options are : pytorch, huggingface")
            sys.exit()

    elif args.dataset.ds_name == "UTSD":
        print("Loading UTSD dataset...")
    elif args.dataset.ds_name == "NYISO":
        print("Loading NYISO dataset...")
    else:
        print("Wrong choice for the dataset! Options are : Rener, UTS, NYISO")
        sys.exit()

    ###################################################################################################################
    ### Define the training method ####################################################################################
    ###################################################################################################################

    results_name = args.model_name + "_energy_market_"
    if args.dataset.split == 'train_test':
        if args.train_or_results == "train":
            print("Training with train_test split - train under construction...")
        elif args.train_or_results == "results":
            print("Training with train_test split - results under construction...")
        else:
            print("Wrong choice for the type of the problem! Options are : train, results")
            sys.exit()
            
    elif args.dataset.split == "train_valid_test":
        if args.train.loss_method == "MSE":
            criterion = nn.MSELoss()
        elif args.train.loss_method == "MAE":
            criterion = nn.L1Loss()
        else:
            print("Wrong choice for the loss method! Options are : MSE, MAE")
            sys.exit()

        if args.train_or_results == "train":
            if args.pytorch_or_huggingface == "pytorch":
                wandb_run = wandb.init(project="dam-energy-market", config={
                    "architecture": args.model_name,
                    "dataset": args.dataset.ds_name,
                    "batch_size": args.train.batch_size,
                    "epochs": args.train.epochs,
                    "optimizer": args.train.optimizer,
                    "learning_rate": args.train.learning_rate,
                    "lr_scheduler": args.train.learning_rate_scheduler,
                    "criterion": criterion
                })
                tvt_trainer = TrainValidsTestTimeSeriesForecasting(
                    wandb_run=wandb_run,
                    model=model, 
                    train_loader=train_loader_pt, 
                    valid_loader=valid_loader_pt,
                    test_loader=test_loader_pt,
                    epochs=args.train.epochs, 
                    optimizer=args.train.optimizer, 
                    criterion=criterion,
                    lr=args.train.learning_rate, 
                    lr_scheduler=args.train.learning_rate_scheduler,
                    model_state=results_name + "model_" + args.date, 
                    csv_results_filename=results_name + args.date,
                    checkpoint=args.train.checkpoint, 
                    pretrained_or_simple=args.train.pretrained_or_scratch_model,
                    device=device,
                    early_stopping=args.train.early_stopping,
                    in_media_train=args.train.in_media_train,
                    pretrained_model_path=None, 
                    production_or_development=args.production_or_development
                )

                for i in range(0, args.train.epochs):
                    if tvt_trainer.get_stop_training() == False:
                        tvt_trainer.train_one_epoch(epoch=i)
                        # print(100*"=")
                        # tvt_trainer.validate(epoch=i)
                tvt_trainer.evaluate()
                tvt_trainer.close_trainer()

            elif args.pytorch_or_huggingface == "huggingface":
                training_args = TrainingArguments(
                    output_dir="./output",
                    per_device_train_batch_size=args.train.batch_size,
                    num_train_epochs=args.train.epochs,
                    learning_rate=args.train.learning_rate,
                    logging_dir="./logs",
                    save_total_limit=2,
                    logging_steps=10,
                )

                trainer = Trainer(
                    model=model,
                    args=training_args,
                    train_dataset=train_ds_hf
                )

                trainer.train()

            else:
                print("Wrong choice for the pytorch or huggingface option! Options are : pytorch, huggingface")
                sys.exit()
                
        elif args.train_or_results == "results":
            print("Training with train_valid_test split - results under construction...")
            if args.pytorch_or_huggingface == "pytorch":
                wandb_run = wandb.init(project="dam-energy-market", config={
                    "architecture": args.model_name,
                    "dataset": args.dataset.ds_name,
                    "batch_size": args.train.batch_size,
                    "epochs": args.train.epochs,
                    "optimizer": args.train.optimizer,
                    "learning_rate": args.train.learning_rate,
                    "lr_scheduler": args.train.learning_rate_scheduler,
                    "criterion": criterion
                })
                tvt_trainer = TrainValidsTestTimeSeriesForecasting(
                    wandb_run=wandb_run,
                    model=model, 
                    train_loader=train_loader_pt, 
                    valid_loader=valid_loader_pt,
                    test_loader=test_loader_pt,
                    epochs=args.train.epochs, 
                    optimizer=args.train.optimizer, 
                    criterion=criterion,
                    lr=args.train.learning_rate, 
                    lr_scheduler=args.train.learning_rate_scheduler,
                    model_state=results_name + "model_" + args.date, 
                    csv_results_filename=results_name + args.date,
                    checkpoint=args.train.checkpoint, 
                    pretrained_or_simple=args.train.pretrained_or_scratch_model,
                    device=device,
                    early_stopping=args.train.early_stopping,
                    in_media_train=args.train.in_media_train,
                    pretrained_model_path=None, 
                    production_or_development=args.production_or_development
                )

                # for i in range(0, args.train.epochs):
                #     if tvt_trainer.get_stop_training() == False:
                #         tvt_trainer.train_one_epoch(epoch=i)
                #         # print(100*"=")
                #         # tvt_trainer.validate(epoch=i)
                tvt_trainer.evaluate()
                tvt_trainer.close_trainer()

            elif args.pytorch_or_huggingface == "huggingface":
                print("Hugging Face results generation under construction...")
                # last_input = normalized_series[-x_len:].reshape(1, -1)

                # outputs = model.generate(torch.tensor(last_input, dtype=torch.float32))
                # forecast = scaler.inverse_transform(outputs.detach().numpy())

            elif args.pytorch_or_huggingface == "timesfm_hc":
                print("TimesFM results generation under construction...")
            else:
                print("Wrong choice for the pytorch or huggingface option! Options are : pytorch, huggingface")
                sys.exit()

        elif args.train_or_results == "load_n_show":
            if args.pytorch_or_huggingface == "pytorch":
                results_generator = ResultsOnTheFlyTSForecasting(
                    model=model,
                    test_loader=test_loader_pt,
                    criterion=nn.MSELoss(),
                    model_state=results_name + "model_" + args.date, 
                    csv_results_filename=results_name + args.date,
                    device=device,
                    date=args.date,
                    production_or_development=args.production_or_development
                )
                
                #results_generator.evaluate_model()
                results_generator.plot_representative_predictions()

            elif args.pytorch_or_huggingface == "huggingface":
                print("Loading model and showing results under construction...")
            else:
                print("Wrong choice for the pytorch or huggingface option! Options are : pytorch, huggingface")
                sys.exit()   

        else:
            print("Wrong choice for the type of the problem! Options are : train, results")
            sys.exit()

    else:
        print("Wrong choice for the type of the problem! Options are : train_test, train_valid_test")
        sys.exit()
    
    return None 

if __name__ == "__main__":
    main()