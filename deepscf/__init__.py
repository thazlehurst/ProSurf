import time
from pathlib import Path

import torch
from loguru import logger

# Timestamp for when the script was started, can be used for log names
START_TIMESTAMP = time.strftime('%Y%m%d_%H%M')


# Set base path to point to the repository root
ROOT_PATH = Path(__file__).parent.parent

LOGGING_PATH = (ROOT_PATH / 'logs' / f'{START_TIMESTAMP}')
LOGGING_PATH.mkdir(parents=True, exist_ok=True)
LOGGING_FILE = (LOGGING_PATH / f'{START_TIMESTAMP}.log')
logger.add(LOGGING_FILE, level='DEBUG')
# logger.add(lambda msg: print(msg, end=""), level='DEBUG')

DATA_PATH = ROOT_PATH / 'data'
CACHE_PATH = DATA_PATH / 'cache'

logger.info('deepscf __init__.py loaded')

# Enable GPU if available
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logger.info(f"Using device: {DEVICE}")