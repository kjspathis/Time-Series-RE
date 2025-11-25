import sys
from omegaconf import OmegaConf

def load_timeseries_args():
    """ Load configuration from a YAML file and merge with command-line arguments.   
    The first command-line argument is expected to be the path to the YAML config file.
    Subsequent command-line arguments can override specific configuration values.
    Returns:
        OmegaConf: Merged configuration object.
    
    Note:
        Example command to run a script with this configuration loader:
        python train.py config.yaml --batch_size=64 --learning_rate=5e-4
    """
    conf = OmegaConf.load(sys.argv[1])
    OmegaConf.set_struct(conf, True)
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    conf.merge_with_cli()
    return conf
