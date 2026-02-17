import hashlib
import distutils.util
import json
from json import JSONEncoder
from torch import Tensor
import numpy as np
from pathlib import Path
from deepscf import logger
from argparse import Namespace


def to_numpy(t: Tensor) -> np.ndarray:
    """Converts a torch tensor to a numpy array."""
    return t.detach().cpu().numpy().copy()


def to_dict(obj) -> dict:
    """Returns a dictionary representation of an object"""
    # Get any attrs defined on the instance (self)
    inst_vars = vars(obj)
    # Filter out private attributes
    public_vars = {k: v for k, v in inst_vars.items() if not k.startswith("_")}
    # Replace any Paths with their string representations
    for k, v in public_vars.items():
        if isinstance(v, Path):
            public_vars[k] = str(v)
    return public_vars


def str2bool(v: str) -> bool:
    """Converts truthy and falsey strings to their boolean values."""
    return bool(distutils.util.strtobool(v))


class FlexibleJSONEncoder(JSONEncoder):
    def default(self, obj):
        if isinstance(obj, Tensor):
            obj = to_numpy(obj)
        if isinstance(obj, np.generic) or isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        return JSONEncoder.default(self, obj)


def print_args(args: Namespace):
    """Logs all the keys and values present in an argument namespace."""
    log = "--- Arguments ---\n"
    for arg_name, arg_value in vars(args).items():
        log += f"{arg_name}: {arg_value}\n"
    log += "-----------------\n"
    logger.info(log)


def hash_data(data) -> str:
    """Generates a generic md5 hash string for arbitrary data."""
    return hashlib.md5(
        json.dumps(data, sort_keys=True, cls=FlexibleJSONEncoder).encode("utf-8")
    ).hexdigest()
