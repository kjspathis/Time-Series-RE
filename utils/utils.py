import matplotlib.pyplot as plt 
import numpy as np
import random
from torch.utils.data import Dataset
from typing import List


def get_the_dataset_statistics(
        dataset: Dataset, 
        dataset_name: str = "", 
        ages_groups: List[str] = ['0-11','12-16', '17-20', '21-'], 
        plot_distribution: str = True
    ) -> None:
    """ Get the statistical information of the dataset. 

    Args:
        dataset (Dataset): 
        dataset_name (str, optional): . Defaults to "".
        plot_distribution (str, optional): . Defaults to True.

    Returns:
        None: -
    """
    dataset_total_length = len(dataset)
    
    # Get indices and corresponding labels (age groups)
    dataset_indices = np.arange(dataset_total_length)
    
    # dataset_labels = [dataset.samples[i][1] for i in utkface_dataset_indices]
    dataset_labels = [dataset[i][1] for i in dataset_indices]
    
    unique_labels, counts = np.unique(dataset_labels, return_counts=True)

    # Calculate and print the percentage for each unique label
    for label, count in zip(unique_labels, counts):
        percentage = count / dataset_total_length * 100
        print(f"Label {label}: {percentage:.2f}%")
    
    # Plot the distribution of labels (total counts)
    if (plot_distribution):
        plt.figure(figsize=(8, 6))
        plt.bar(unique_labels, counts)
        plt.xlabel("Age Group")
        plt.ylabel("Samples")
        # plt.title("Distribution of Labels in the " + dataset_name)
        plt.xticks(unique_labels, ages_groups)  
        plt.show()
    return None

def save_confusion_matrix(
        confusion_mat: np.ndarray, 
        class_names: List[str], 
        output_path: str
    ) -> None:
    plt.figure(figsize=(20, 20))
    plt.imshow(confusion_mat, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()

    num_classes = len(class_names)
    plt.xticks(np.arange(num_classes), class_names)
    plt.yticks(np.arange(num_classes), class_names)

    fmt = 'd'
    thresh = confusion_mat.max() / 2.
    for i in range(num_classes):
        for j in range(num_classes):
            plt.text(j, i, format(confusion_mat[i, j], fmt),
                     ha="center", va="center",
                     color="white" if confusion_mat[i, j] > thresh else "black")

    plt.tight_layout()
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(output_path, format='png')
    plt.close()

    return None

