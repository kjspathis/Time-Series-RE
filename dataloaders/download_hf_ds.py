import argparse
import datasets
import os


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and save a dataset.")
    parser.add_argument("-cn", "--config_name", type=str, default="UTSD-1G", help="Configuration name of the dataset")
    parser.add_argument("-dn", "--dataset_name", type=str, default="thuml/UTSD", help="Name of the dataset to download")
    parser.add_argument("-gp", "--global_path", type=str, default="/Users/kspathis/Documents/vs_code_space/Time-Series-RE/", help="Path the global directory")
    parser.add_argument("-los", "--load_or_save", type=str, default="load", help="Choose if you want to load or to save the dataset")
    parser.add_argument("-sp", "--save_path", type=str, default="assets/datasets/UTSD_2", help="Path to save the dataset")
    args = parser.parse_args()
    
    config_name = args.config_name
    dataset_name = args.dataset_name
    global_path = args.global_path
    load_or_save = args.load_or_save
    save_path = args.save_path

    if load_or_save == "save":

        ds = datasets.load_dataset(dataset_name, config_name)
        
        save_path = os.path.join(global_path, save_path)
        print("save_path", save_path)
        os.makedirs(save_path, exist_ok=True)
        
        ds.save_to_disk(save_path)
        print("Dataset saved to", save_path)

    elif load_or_save == "load":

        ds = datasets.load_from_disk("/Users/kspathis/Documents/vs_code_space/Time-Series-RE/assets/datasets/UTSD_2")
        print(len(ds['train'])) 

        df = ds['train'].to_pandas()
        print(df.head(5))
        print(df.columns)

    else:
        print("Wrong option for load_or_save: ",load_or_save, " . Options are 'save' and 'load'.")
