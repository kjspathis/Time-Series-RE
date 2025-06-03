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


class ResultsOnTheFlyTSForecasting:
    def __init__(
            self,
            model,
            model_path, 
            test_loader,
            model_state, 
            csv_results_filename,
            device,
            production_or_development="production"
        ):

        self.model = model
        self.model_path = model_path
        self.test_loader = test_loader
        self.model_state = model_state
        self.csv_results_filename = csv_results_filename
        self.device = device
        self.production_or_development = production_or_development
        
        self.total_test_steps = len(test_loader)

        model_checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(model_checkpoint)
        self.model = self.model.to(device)

        self.total_model_state = "/Time-Series-RE/logs/trained_models/" + model_state + ".pth"   
        self.dir_to_save = "/Time-Series-RE/logs/training_stats/" + csv_results_filename + "/"

        self.train_file_path = self.dir_to_save + csv_results_filename + '_train.csv'
        self.valid_file_path = self.dir_to_save + csv_results_filename + '_validation.csv'
        self.eval_file_path = self.dir_to_save + csv_results_filename + '_evaluation.csv'
        self.track_model_saves = self.dir_to_save + csv_results_filename + '_model_saves.csv'
 
    def evaluate(self):

        self.model.eval()
        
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

                if idx % self.checkpoint == 0 and idx != 0:
                    if self.production_or_development == "development":
                        break

        eval_loss = np.mean(eval_batch_losses)
        eval_results_row = [self.model_name, self.current_epoch, eval_loss]
        with open(self.eval_file_path, 'a', newline='') as csv_eval:
            eval_writer = csv.writer(csv_eval)
            eval_writer.writerow(eval_results_row)

        print(f"Evaluation Loss: {eval_loss:.6f}")
        
        return None 