import argparse
from deepscf import LOGGING_PATH
import yaml

from argparse import ArgumentParser, _ArgumentGroup
from pathlib import Path
from typing import Union

from deepscf.utils.args.base_args import BaseArgs
from deepscf.utils.utils import str2bool
from deepscf import CACHE_PATH

class DatasetArgs(BaseArgs):
    def __init__(self,
                 cache_path: Union[str, Path],
                 force_recache: bool = False,
                 esm_model: str = None,
                 **kwargs
                 ):

        if isinstance(cache_path, str):
            cache_path = Path(cache_path)
        self.cache_path = cache_path
        self.force_recache = force_recache
        self.esm_model = esm_model


    @classmethod
    def add_args(cls, parser: ArgumentParser) -> _ArgumentGroup:
        """
        Adds arguments to an argument parser
        """
        group = parser.add_argument_group('Dataset Args')
        group.add_argument('--cache-path', type=Path, default=CACHE_PATH,
                           help='Path to the dataset.')
        group.add_argument('--force-recache', type=bool, default=False,
                           help='Path to the dataset.')
        group.add_argument("--esm-model",
                           default=None,
                           help="ESM fold or not.")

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


