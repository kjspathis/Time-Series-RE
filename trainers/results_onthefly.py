from collections import OrderedDict
import csv
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn
from tqdm import tqdm
from typing import Tuple, List
from torch.utils.data import Dataset, DataLoader
import torch.nn.parallel
import torch.distributed as dist
import wandb
from torch.nn import functional as F
import sys
import pandas as pd


class ResultsOnTheFlyTSForecasting:
    def __init__(
            self,
            model,
            test_loader,
            criterion,
            model_state, 
            csv_results_filename,
            device,
            date,
            production_or_development="production"
        ):

        self.model = model
        self.test_loader = test_loader
        self.criterion = criterion
        self.model_state = model_state
        self.csv_results_filename = csv_results_filename
        self.device = device
        self.date = date
        self.production_or_development = production_or_development
        
        self.total_test_steps = len(test_loader)
        self.samples_lowest_losses = None

        # self.total_model_state = "/Time-Series-RE/logs/trained_models/" + model_state + ".pth"   
        # self.dir_to_save = "/Time-Series-RE/logs/training_stats/" + csv_results_filename + "/"

        self.total_model_state = "/home/kjspa/NTUA/vs_workspace/Time-Series-RE/logs/trained_models/" + model_state + ".pth"   
        self.dir_to_save = "/home/kjspa/NTUA/vs_workspace/Time-Series-RE/logs/training_stats/" + csv_results_filename + "/"

        model_checkpoint = torch.load(self.total_model_state, map_location=self.device)
        self.model.load_state_dict(model_checkpoint)
        self.model = self.model.to(device)

        self.train_file_path = self.dir_to_save + csv_results_filename + '_train.csv'
        self.valid_file_path = self.dir_to_save + csv_results_filename + '_validation.csv'
        self.eval_file_path = self.dir_to_save + csv_results_filename + '_evaluation.csv'
        self.track_model_saves = self.dir_to_save + csv_results_filename + '_model_saves.csv'
 
    def read_training_stats(self, file_to_read) -> Tuple[List[float], List[float]]:
        """ Reads training stats from the CSV file and returns lists of training and validation losses.

        Returns:
            _type_: _description_
        
        Notes:
            - The *_train.csv and *_validation.csv files should be in the format: Epoch, Loss
            - The *_evaluation.csv file should be in the format: Model, Epoch, Loss
            - The *_model_saves.csv file should be in the format: Valid Iteration,Number of Model Saves

        """
        if file_to_read == "train":
            file_path = self.train_file_path

        train_losses, valid_losses = [], []
        
        if not os.path.exists(self.train_file_path):
            print(f"Training stats file {self.train_file_path} does not exist.")
            return train_losses, valid_losses
        
        with open(self.train_file_path, 'r') as csvfile:
            reader = csv.reader(csvfile)
            next(reader)
            for row in reader:
                if len(row) < 3:
                    continue
                epoch, train_loss, valid_loss = row[0], float(row[1]), float(row[2])
                train_losses.append(train_loss)
                valid_losses.append(valid_loss)
        return train_losses, valid_losses
    
    def load_n_show_training_stats(self, file_to_read: str) -> None:
        """Plots training and validation losses."""
        if file_to_read == "train":
            file_to_read = self.train_file_path
        elif file_to_read == "valid":
            file_to_read = self.valid_file_path
        else:
            raise ValueError("Invalid file_to_read. Use 'train' or 'valid'.")
        
        stats_df = pd.read_csv(file_to_read)

        plt.figure(figsize=(10, 5))
        plt.plot(stats_df['Epoch'], stats_df['Loss'], marker='o', linestyle='-')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title('Training and Validation Losses')
        plt.legend()
        plt.grid()
        plt.show()
        return None
    
    def evaluate_model(self):

        self.model.eval()
        
        samples_all = OrderedDict()
        eval_batch_losses = []
        with torch.no_grad():
            for idx, batch in enumerate(tqdm(self.test_loader, desc="Evaluation of set")):
                # inputs, targets = batch["inputs"], batch["inputs"]
                inputs, targets = batch
                
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                # Forward pass and loss calculation
                predictions = self.model(inputs)
                loss = self.criterion(predictions, targets)
                eval_batch_losses.append(loss.item())
                
                samples_all[idx] = {
                    "inputs": inputs.cpu().numpy(),
                    "targets": targets.cpu().numpy(),
                    "predictions": predictions.cpu().numpy(),
                    "loss": loss.item()
                }

                # if idx % self.checkpoint == 0 and idx != 0:
                #     if self.production_or_development == "development":
                #         break

        eval_loss = np.mean(eval_batch_losses)
        print(f"Evaluation Loss: {eval_loss:.6f}")
        
        # find the five samples with the lowest losses 
        sorted_samples = sorted(samples_all.items(), key=lambda x: x[1]['loss'])
        top_samples = sorted_samples[:5]
        # for idx, sample in top_samples:
        #     print(f"Sample {idx} - Loss: {sample['loss']:.6f}")
        #     print(f"Inputs: {sample['inputs']}")
        #     print(f"Targets: {sample['targets']}")
        #     print(f"Predictions: {sample['predictions']}")
        self.samples_lowest_losses = top_samples
        return None 
    
    def plot_representative_predictions(self):
        """
        Plot the samples in self.samples_lowest_loss:
        each entry is (loss_val, input_tensor, target_tensor, prediction_tensor).
        If self.samples_lowest_loss is not set, call evaluate_model() first.
        """
        
        if not hasattr(self, "samples_lowest_loss") or self.samples_lowest_losses is None:
            self.evaluate_model()

        if self.samples_lowest_losses is None:
            raise RuntimeError(
                "evaluate_model() did not set self.samples_lowest_loss. "
                "Make sure your criterion is reduction='none' and "
                "evaluate_model() assigns self.samples_lowest_loss."
            )

        # for idx, sample in self.samples_lowest_losses:
        _, sample = self.samples_lowest_losses[0]
        inputs = sample['inputs'].squeeze()[0]  # Convert (batch, seq_len, features) to (seq_len, features)
        targets = sample['targets'][0]
        predictions = sample['predictions'][0]
        
        self.plot_one_sample(inputs, targets, predictions)
        return None

    def plot_one_sample(self, inputs, targets, predictions):
        """
        inputs:       numpy array, shape (24,)
        targets:      numpy array, shape (24,)
        predictions:  numpy array, shape (24,)
        
        We plot:
        - A continuous line from t=0..23 using `inputs`
        - Continuing at t=24..47 using `targets`
        - Dots at t=24..47 for `predictions`
        """
        
        x_input  = np.arange(0, inputs.shape[0])      
        x_target = np.arange(inputs.shape[0], inputs.shape[0] + targets.shape[0])  
        
        y_true_full = np.concatenate([inputs, targets])  
        x_true_full = np.arange(0, 48)                    
        
        plt.figure(figsize=(10, 5))
        plt.plot(
            x_true_full,
            y_true_full,
            linestyle='-', 
            marker=None,
            label='Time Series Data',
        )
        
        plt.scatter(
            x_target,
            predictions,
            color='red',
            marker='o',
            label='Predictions',
            zorder=5,  
        )
        
        plt.xlabel("Time Step")
        plt.ylabel("Price")
        plt.title("Day-ahead Market Forecasting Sample")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(f"/home/kjspa/NTUA/vs_workspace/Time-Series-RE/plots/sample_plot_{self.date}.png", dpi=300)
        plt.show()

        return None
    
    # def plot_representative_predictions(self):
    #     """Plots the representative predictions from the samples with the lowest losses."""
    #     if self.samples_lowest_loss is None:
    #         self.evaluate_model()
    #         self.plot_representative_predictions()
    #     else:
    #         for idx, sample in self.samples_lowest_loss.items():
    #             inputs = sample['inputs']
    #             targets = sample['targets']
    #             predictions = sample['predictions']
                
    #             plt.figure(figsize=(12, 6))
    #             plt.plot(inputs, label='Inputs', color='blue')
    #             plt.plot(targets, label='Targets', color='orange')
    #             plt.plot(predictions, label='Predictions', color='green')
    #             plt.title(f'Sample {idx} - Loss: {sample["loss"]:.6f}')
    #             plt.xlabel('Time Steps')
    #             plt.ylabel('Values')
    #             plt.legend()
    #             plt.show()
    #     return None
