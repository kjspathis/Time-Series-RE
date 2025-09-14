import sys
from omegaconf import OmegaConf

def load_timeseries_args():
    # Load base config from the first CLI arg (YAML file)
    conf = OmegaConf.load(sys.argv[1])

    # Make config strict: no new keys allowed after this point
    OmegaConf.set_struct(conf, True)

    # Drop the YAML path so subsequent CLI args are clean (--batch_size 64, etc.)
    sys.argv = [sys.argv[0]] + sys.argv[2:]

    # Merge remaining CLI flags into the config (only existing keys allowed)
    conf.merge_with_cli()
    return conf

##############################################
##### Example usage in a training script #####
##############################################
# # base
# python train.py config.yaml

# # override anything on the fly
# python train.py config.yaml --batch_size=64 --learning_rate=5e-4 --model_name=transformer
