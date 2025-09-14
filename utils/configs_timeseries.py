from argparse import ArgumentParser


def get_timeseries_args() -> ArgumentParser:
    """ Get the arguments from the command line

    Returns:
        ArgumentParser: The arguments
    """
    parser = ArgumentParser()

    parser.add_argument('-bs', '--batch_size', default=128, type=int, help='choose the batch size')
    parser.add_argument('-ckp', '--checkpoint', default=20, type=int, help='choose the checkpoint')
    parser.add_argument('-dat', '--dateset_augmentation_times', default=3, type=int, help='choose the number of times to augment the dataset')
    parser.add_argument('-dc', '--dataset_combination', default="imdb_wiki_utkface", type=str, help='choose the combination of the datasets')
    parser.add_argument('-dt', '--date', default="0", type=str, help='date to save the file')
    parser.add_argument('-dts', '--dataset', default="Rener", type=str, help='choose dataset')
    parser.add_argument('-dvc', '--device', default="2", type=str, help='choose deivice')
    parser.add_argument('-ep', '--epochs', default=1000, type=int, help='choose the epochs for training')
    parser.add_argument('-ers', '--early_stopping', default=50, type=int, help='choose the epochs for early stopping')
    parser.add_argument('-fl', '--frozen_layers', default=3, type=int, help='choose the number of frozen layers for multitask training')
    parser.add_argument('-imt', '--in_media_train', default='False', type=str, help='choose if the model is trained in media')
    parser.add_argument('-lm', '--loss_method', default='average', type=str, help='choose the loss method for multitask training')
    parser.add_argument('-lr', '--learning_rate', default=0.0001, type=float, help='choose the learning rate for training')
    parser.add_argument('-lrs', '--learning_rate_scheduler', default="MultiStepLR", type=str, help='choose the learning rate scheduler for training')
    parser.add_argument('-mn', '--model_name', default="lstm", type=str, help='choose the model name')
    parser.add_argument('-opt', '--optimizer', default='Adam', type=str, help='choose an optimizer')
    parser.add_argument('-ptd', '--path_to_datasets', default='/Time-Series-RE/assets/datasets/', type=str, help='define the path to the datasets')
    parser.add_argument('-pmn', '--pretrained_model_name', default='no_pretrained', type=str, help='choose the pretrained model name')
    parser.add_argument('-posm', '--pretrained_or_scratch_model', default="pretrained", type=str, help='choose between pretrained or scratch model')
    parser.add_argument('-ptp', '--path_to_pretrained', default="", type=str, help='choose the path to the pretrained model')
    parser.add_argument('-pod', '--production_or_development', default='production', type=str, help='choose if the model will be trained in production or development mode')
    parser.add_argument('-poh', '--pytorch_or_huggingface', default='pytorch', type=str, help='choose if the model will be developed in pytorch or huggingface')
    parser.add_argument('-spl', '--split', default="train_valid_test", type=str, help='choose split of the dataset')
    parser.add_argument('-tor', '--train_or_results', default='train', type=str, help='choose if the model will be trained or if you will test it')
    
    args = parser.parse_args()
    return args
