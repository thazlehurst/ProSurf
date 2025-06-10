import argparse
from deepscf import LOGGING_PATH
import yaml

from argparse import ArgumentParser, _ArgumentGroup
from pathlib import Path
from typing import Union

from deepscf.utils.args.base_args import BaseArgs
from deepscf.utils.utils import str2bool

class TrainingArgs(BaseArgs):
    def __init__(self,
                 dataset_path: Union[str, Path],
                 logging: bool = True,
                 tensorboard: bool = False,

                 model: str = 'LSTM',
                 lstm_layers: int = 2,
                 epochs: int = 10,
                 esm_layer: int = 33,
                 # esmfold: bool = True,
                 **kwargs
                 ):

        if isinstance(dataset_path, str):
            dataset_path = Path(dataset_path)
        self.dataset_path = dataset_path
        self.logging = logging
        self.tensorboard = tensorboard
        self.model = model
        self.lstm_layers = lstm_layers
        self.epochs = epochs
        self.esm_layer = esm_layer
        # self.esmfold = esmfold


    @classmethod
    def add_args(cls, parser: ArgumentParser) -> _ArgumentGroup:
        """
        Adds arguments to an argument parser
        """
        group = parser.add_argument_group('Dataset Args')
        group.add_argument('--dataset-path',
                           type=str,
                           help='Path to the processed scf data')

        # logging
        group.add_argument('--logging', type=str2bool,
                           default=True,
                           help='Logging or not.')

        group.add_argument("--tensorboard",
                            default=False,
                            type= str2bool,
                            help="Tensorboard log file")
        group.add_argument("--model",
                        type=str,
                        default='LSTM',
                        help="Choose model type")

        group.add_argument("--lstm-layers",
                            default=2,
                            type=int,
                            help="Number of LSTM layers")

        group.add_argument("--epochs",
                            default=10,
                            type=int,
                            help="Number of training epochs")
        group.add_argument("--esm-layer",
                           default=33,
                           type=int,
                           help="ESM layer to use")
        # group.add_argument("--esmfold",
        #                    default=True,
        #                    type=str2bool,
        #                    help="ESM fold or not.")

        return group

def save_to_yaml(args):
    """Convert arguments to a dictionary and save as a YAML file."""
    args_dict = vars(args)  # Convert argparse.Namespace to dictionary
    yaml_filename = LOGGING_PATH / 'args.yaml'
    with open(yaml_filename, "w") as yaml_file:
        yaml.dump(args_dict, yaml_file, default_flow_style=False, sort_keys=False)

    print(f"Arguments saved to {yaml_filename}")

    # Automatically save to YAML after parsing
    save_to_yaml(args)

    return args


