import csv
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import confusion_matrix
import sys
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn import functional as F
import torch.nn.parallel
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from typing import Tuple, List
import wandb


class TrainValidsTestTimeSeriesForecasting:
    def __init__(
            self, 
            wandb_run: wandb.sdk.wandb_run.Run,
            model: nn.Module, 
            train_loader: DataLoader, 
            valid_loader: DataLoader,
            test_loader: DataLoader,
            epochs: int, 
            optimizer: str, 
            criterion: nn.Module,
            lr: float, 
            lr_scheduler: str,
            model_state: str, 
            csv_results_filename: str,
            checkpoint: int, 
            pretrained_or_simple: str,
            device: torch.device,
            early_stopping: int,
            in_media_train: bool = False,
            pretrained_model_path: str = None,
            production_or_development: str = "production"
        ) -> None:
        """ Training method for time series forecasting models.

        Args:
            wandb_run (wandb.sdk.wandb_run.Run): The wandB run object for logging.
            model (nn.Module): The model to be trained.
            train_loader (DataLoader): The training data loader.
            valid_loader (DataLoader): The validation data loader.
            test_loader (DataLoader): The test data loader.
            epochs (int): Number of training epochs.
            optimizer (str): The optimizer of the model (e.g., 'SGD', 'Adam').
            criterion (nn.Module): The loss function (e.g., nn.MSELoss(), nn.L1Loss()).
            lr (float): Learning rate.
            lr_scheduler (str): The learning rate scheduler (e.g., 'ReduceLROnPlateau', 'StepLR', 'MultiStepLR').
            model_state (str): The name of the model state file to save.
            csv_results_filename (str): The name of the CSV file to save training results.
            checkpoint (int): The interval for logging training progress.
            pretrained_or_simple (str): Whether the model is 'pretrained' or 'simple'.
            device (torch.device): The device to run the training on (CPU or GPU).
            early_stopping (int): Number of epochs with no improvement after which training will be stopped.
            in_media_train (bool, optional): Whether to load a pretrained model. Defaults to False.
            pretrained_model_path (str, optional): Path to the pretrained model. Required if in_media_train is True. Defaults to None.
            production_or_development (str, optional): Mode of operation, either 'production' or 'development'. Defaults to "production".
        """
        self.wandb_run = wandb_run

        # Get total training, validation and test steps
        self.total_train_steps = len(train_loader)
        # self.total_valid_steps = [len(valid_loader) for valid_loader in valid_loaders]
        self.total_valid_steps = len(valid_loader)
        self.total_test_steps = len(test_loader)

        # Declare loaders
        # self.train_loader = iter(train_loader)
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loader = test_loader
        #print("The test loaders are ", self.test_loaders)
        
        # Declare epochs
        self.epochs = epochs
        self.current_epoch = 0

        # Declare pretrained or simple choser variable
        self.pretrained_or_simple = pretrained_or_simple

        ## Declare checkpoint
        self.checkpoint = checkpoint

        ## Declare device
        self.device = device

        # Choose the production or development mode
        self.production_or_development = production_or_development
        
        # Choose if this model is pretrained or not
        if in_media_train == "False":
            in_media_train = False
        elif in_media_train == "True":
            in_media_train = True
        else:
            raise Exception("in_media_train must be either True or False")
        
        # Pass model to device
        if in_media_train:
            self.model = model
            model_checkpoint = torch.load(pretrained_model_path, map_location=self.device)
            self.model.load_state_dict(model_checkpoint)
            self.model = self.model.to(device)
        else:
            self.model = model.to(device)

        ## Declare optimizer
        self.lr = lr
        if (optimizer == 'SGD'): 
            # 5e-4
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr, momentum=0.9, weight_decay=1e-3)                  # for SGD
        elif (optimizer == 'Adam'): 
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=5e-4)                                    # for Adam
        else:
            print("Wrong optimizer")
            sys.exit()
        
        # Declare loss function
        if criterion == "MSE":
            self.criterion = nn.MSELoss()
        elif criterion == "MAE":
            self.criterion = nn.L1Loss()
        else:
            print("Wrong choice for the loss method! Options are : MSE, MAE")
            sys.exit()

        ## Declare LR scheduler
        self.lr_scheduler = lr_scheduler
        if lr_scheduler == "ReduceLROnPlateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=self.optimizer, mode='min', factor=0.1, patience=4)
        elif lr_scheduler == "StepLR":
            self.scheduler = torch.optim.lr_scheduler.StepLR(optimizer=self.optimizer, step_size=7, gamma=0.1)  
        elif lr_scheduler == "MultiStepLR":
            self.scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=self.optimizer, milestones=[7,15], gamma=0.1) 
        else:
            print("No Scheduler declared")
        
        self.model_name = model_state
        #self.total_model_state = "/Time-Series-RE/logs/trained_models/" + model_state + ".pth"
        self.total_model_state = "/home/kjspa/NTUA/vs_workspace/Time-Series-RE/logs/trained_models/" + model_state + ".pth"   
        print("The model will be saved in ", self.total_model_state)
        
        self.csv_results_filename = csv_results_filename
        #self.dir_to_save = "/Time-Series-RE/logs/training_stats/" + csv_results_filename + "/"
        self.dir_to_save = "/home/kjspa/NTUA/vs_workspace/Time-Series-RE/logs/training_stats/" + csv_results_filename + "/"

        os.makedirs(self.dir_to_save, exist_ok=True)
        if not in_media_train:
            # Initialize the csv files to save the training and validation stats
            # self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
            self.train_file_path = self.dir_to_save + csv_results_filename + '_train.csv'
            train_header = ['Epoch', 'Loss']
            with open(self.train_file_path, 'w', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_header) 
            
            # self.valid_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
            self.valid_file_path = self.dir_to_save + csv_results_filename + '_validation.csv'
            valid_header = ['Model', 'Epoch', 'Loss']
            with open(self.valid_file_path, 'w', newline='') as csv_valid:
                valid_writer = csv.writer(csv_valid)
                valid_writer.writerow(valid_header)
            
            self.eval_file_path = self.dir_to_save + csv_results_filename + '_evaluation.csv'
            eval_header = ['Model', 'Epoch', 'Loss']
            with open(self.eval_file_path, 'w', newline='') as csv_eval:
                eval_writer = csv.writer(csv_eval)
                eval_writer.writerow(eval_header)

            self.model_saves_count = 0
            self.track_model_saves = self.dir_to_save + csv_results_filename + '_model_saves.csv'
            model_saves = ['Valid Iteration', 'Number of Model Saves']
            with open(self.track_model_saves, 'w', newline='') as csv_model_saves:
                model_saves_writer = csv.writer(csv_model_saves)
                model_saves_writer.writerow(model_saves)
        
        else:
            # self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
            # self.valid_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
            # # self.eval_file_path = "/training_stats/" + csv_results_filename + self.choose_eval_sets + '_evaluation.csv'
            # self.track_model_saves = "/training_stats/" + csv_results_filename + '_model_saves.csv'
            
            self.train_file_path = self.dir_to_save + csv_results_filename + '_train.csv'
            self.valid_file_path = self.dir_to_save + csv_results_filename + '_validation.csv'
            self.eval_file_path = self.dir_to_save + csv_results_filename + '_evaluation.csv'
            self.track_model_saves = self.dir_to_save + csv_results_filename + '_model_saves.csv'

            last_iteration = 0
            try:
                with open(self.track_model_saves, 'r') as csv_model_saves:
                    model_saves_reader = csv.reader(csv_model_saves)
                    # Skip the header row
                    next(model_saves_reader)
                    # Iterate through the rows to find the last one
                    for row in model_saves_reader:
                        last_iteration = int(row[0])  # Assuming "Iteration" is the first column
            except FileNotFoundError:
                print(f"File not found: {self.track_model_saves}")
            except Exception as e:
                print(f"An error occurred: {e}")

            # Print or use the last iteration value
            if last_iteration is not None:
                self.model_saves_count = last_iteration
                print(f"Last iteration: {last_iteration}")
            else:
                print("No data found in the 'Iteration' column.")

        ## Declare lists to track the losses
        self.train_losses, self.val_losses, self.val_metrics = [], [], []

        self.val_counter = 0

        self.train_losses, self.val_losses = [], []
        self.train_batch_losses, self.val_batch_losses = [], [] 
        self.all_train_batch_losses, self.all_val_batch_losses = [], [] 
        self.min_val_loss, self.model_state_update = np.inf, 0
        self.early_stopping, self.early_stopping_counter = early_stopping, 0 
        self.stop_the_training = False

        self.wandb_run.watch(self.model) 

    def get_stop_training(self):
        return self.stop_the_training 
    
    def train_one_epoch(self, epoch: int) -> None:
        """ Train the model for one epoch.

        Args:
            epoch (int): Current epoch number.
        """
        self.current_epoch = epoch       
        print("*"*100)
        print("*****"," "*31,"Train Loop Epoch [{}/{}]".format(self.current_epoch + 1, self.epochs)," "*31,"*****")
        print("*"*100)
        
        self.model.train()

        train_batch_losses_helper = []
        for idx, batch in enumerate(self.train_loader):
            # inputs, targets = batch["inputs"], batch["inputs"]
            inputs, targets = batch
            #print("Shape of inputs:", inputs.shape, "Shape of targets:", targets.shape)
            
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            # zero the parameter gradients
            self.optimizer.zero_grad()
            # forward -> predictions
            predictions = self.model(inputs)
            
            # print("Shape of predictions:", predictions.shape, "Shape of targets:", targets.shape)
            # print("Type of predictions:", type(predictions), "Type of targets:", type(targets))
            # print("predictions:", predictions, "targets:", targets)
            
            #print("Criterion is:", self.criterion)
            # print(
            #     f"predictions → min {predictions.min().item():.3e}, "
            #     f"max {predictions.max().item():.3e}, "
            #     f"has_nan {torch.isnan(predictions).any().item()}, "
            #     f"has_inf {torch.isinf(predictions).any().item()}"
            # )
            # print(
            #     f"targets     → min {targets.min().item():.3e}, "
            #     f"max {targets.max().item():.3e}, "
            #     f"has_nan {torch.isnan(targets).any().item()}, "
            #     f"has_inf {torch.isinf(targets).any().item()}"
            # )
            
            # find the loss
            train_loss = self.criterion(predictions, targets)
            if torch.isnan(train_loss).item():
                print("Loss is already NaN right after forward + criterion!")

            train_batch_losses_helper.append(train_loss.item())
            if idx % self.checkpoint == 0 and idx != 0:
                checkpoint_loss = sum(train_batch_losses_helper[idx-self.checkpoint:idx])/self.checkpoint
                print('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}'.format(self.current_epoch+1, self.epochs, idx+1, self.total_train_steps, checkpoint_loss))
                # train_results_row = [idx+1, self.current_epoch + 1, checkpoint_loss]
                # with open(self.train_file_path, 'a', newline='') as csv_train:
                #     train_writer = csv.writer(csv_train)
                #     train_writer.writerow(train_results_row)
                if self.production_or_development == "development":
                    break
            # calculate the parameters gradient  
            train_loss.backward()
            # parameter update
            self.optimizer.step()
            
        self.train_batch_losses.append(train_batch_losses_helper)
        self.all_train_batch_losses.extend(train_batch_losses_helper)
        self.train_losses.append(np.mean(self.train_batch_losses[self.current_epoch]))

        train_results_row = [self.current_epoch, self.train_losses[self.current_epoch]]
        with open(self.train_file_path, 'a', newline='') as csv_train:
            train_writer = csv.writer(csv_train)
            train_writer.writerow(train_results_row)

        wandb.log({
            "train_epoch": self.current_epoch,
            "train_loss": self.train_losses[self.current_epoch-1]
        })

        self.save_the_model()
        if self.lr_scheduler == "StepLR" or self.lr_scheduler == "MultiStepLR":
            self.scheduler.step()
            
        return None
    
    def validate(self, epoch: int) -> None:
        """ Validate the model.

        Args:
            epoch (int): Current epoch number.
        """
        self.val_counter = epoch
        self.model.eval()
         
        val_batch_losses_helper = []
        with torch.no_grad():
            for idx, batch in enumerate(tqdm(self.valid_loader, desc="Validation")):
                # inputs, targets = batch["inputs"], batch["inputs"]
                inputs, targets = batch

                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                # Forward pass and loss calculation
                predictions = self.model(inputs)
                loss = self.criterion(predictions, targets)
                val_batch_losses_helper.append(loss.item())
                
                if idx % self.checkpoint == 0 and idx != 0:
                    if self.production_or_development == "development":
                        break

        self.val_batch_losses.append(val_batch_losses_helper)
        self.all_val_batch_losses.extend(val_batch_losses_helper)
        self.val_losses.append(np.mean(self.val_batch_losses[self.val_counter]))
        
        val_results_row = [self.model_name, self.val_counter+1, self.val_losses[self.val_counter]]
        with open(self.valid_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        
        if self.val_losses[self.val_counter] < self.min_val_loss:
            print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
            self.min_val_loss = self.val_losses[self.val_counter]
            self.model_state_update+=1
            if "DONT SAVE" not in self.total_model_state:
                #torch.save(self.model.state_dict(), self.total_model_state)
                self.save_the_model()
            self.early_stopping_counter = 0 # reset counter when there's improvement
        else:
            self.early_stopping_counter += 1 # increment counter if no improvement
            if self.early_stopping_counter >= self.early_stopping:
                print("$"*100)
                print("$$$$$"," "*28,"Early stopping at epoch",self.val_counter+1," "*29,"$$$$$")
                print("$"*100)
                self.stop_the_training = True

        # if self.lr_scheduler == "ReduceLROnPlateau":
        #     scheduler.step(val_losses[epoch])

        if self.lr_scheduler == "StepLR" or self.lr_scheduler == "MultiStepLR":
            self.scheduler.step()

        #self.val_counter += 1

        wandb.log({
            "valid_epoch": self.val_counter,
            "validation_loss": self.val_losses[self.val_counter]
        })

        return None 
    
    def evaluate(self):
        """ Evaluate the model on the test set. """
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
        
        # if "DONT SAVE" not in self.total_model_state:
        #     torch.save(self.model.state_dict(), self.total_model_state)

        self.get_train_valid_loss_curve(train_or_valid="train")
        self.get_train_valid_loss_curve(train_or_valid="valid")

        #self.wandb_run.finish()
        
        return None 

    def close_trainer(self):
        """ Clean up resources and finish the wandb run. """
        self.wandb_run.finish()
        return None
    
    def save_the_model(self):
        """ Save the model state to a file and log the save event. """
        torch.save(self.model.state_dict(), self.total_model_state)
        self.model_saves_count += 1
        model_saves = [self.val_counter, self.model_saves_count]
        with open(self.track_model_saves, 'a', newline='') as csv_model_saves:
            model_saves_writer = csv.writer(csv_model_saves)
            model_saves_writer.writerow(model_saves)
        print("Saved the model successfully!",self.model_saves_count)
        return None
    
    def get_train_valid_loss_curve(self, train_or_valid: str) -> None:
        """ Generate and save the training or validation loss curve.

        Args:
            train_or_valid (str): Specify whether to plot 'train' or 'valid' loss curve.
        """
        if train_or_valid == "train":
            epochs = list(range(1, len(self.train_losses) + 1))
            plt.figure(figsize=(8, 6))
            plt.plot(epochs, self.train_losses, marker='o', linestyle='-')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Training Loss')
            plt.grid(True)
            fig_filename = self.dir_to_save + self.csv_results_filename +'_training_loss_curve.png'
            plt.savefig(fig_filename)
            
            self.wandb_run.log({"training_loss_curve": wandb.Image(fig_filename)})
            
            plt.close()

        elif train_or_valid == "valid":
            epochs = list(range(1, len(self.val_losses) + 1))
            plt.figure(figsize=(8, 6))
            plt.plot(epochs, self.val_losses, marker='o', linestyle='-')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Validation Loss')
            plt.grid(True)
            fig_filename = self.dir_to_save + self.csv_results_filename +'_validation_loss_curve.png'
            plt.savefig(fig_filename)
            
            self.wandb_run.log({"validation_loss_curve": wandb.Image(fig_filename)})
            
            plt.close()

        else: 
            print("Wrong input for the train_or_valid ! Options are 'train' or 'valid'.")
        
        return None