import shutil
import time
from typing import Tuple
from argparse import ArgumentParser, Namespace

import yaml

from deepscf import ROOT_PATH, START_TIMESTAMP, logger, LOGGING_PATH, DATA_PATH
from deepscf.utils.args.dataset_args import DatasetArgs
from deepscf.utils.data_utils import process_raw_data, process_formated_data
from deepscf.utils.utils import print_args, str2bool, to_dict

def parse_args(printout: bool = True) -> Tuple[DatasetArgs, Namespace]:
    """
    Parse command line arguments and built in parameters
    """
    parser = ArgumentParser(description="Preprocess raw scf data")
    DatasetArgs.add_args(parser)
    parser.add_argument('--raw-path', type=str, default=ROOT_PATH / 'data' / 'raw',
                        help='Path to the raw scf data')
    parser.add_argument('--ds-name', type=str,
                        help='Set a dataset name to use for setting multiple workers on the same dataset.')
    parser.add_argument('--overwrite-existing', type=str2bool, default=False,
                        help='Overwrite an existing dataset if it exists.')

    # Do the parsing
    args = parser.parse_args()
    if printout:
        print_args(args)

    # Instantiate the parameter holders
    dataset_args = DatasetArgs.from_args(args)
    runtime_args = Namespace(
        raw_path=args.raw_path,
        ds_name=args.ds_name,
        overwrite_existing=args.overwrite_existing,
    )

    return dataset_args, runtime_args


def preprocess_data():
    """ Preprocess the raw data """
    dataset_args, runtime_args = parse_args()
    save_dir = DATA_PATH / 'processed' / runtime_args.ds_name

    if save_dir.exists():
        if runtime_args.overwrite_existing:
            logger.warning(f'Overwriting existing dataset at {save_dir}.')
            shutil.rmtree(save_dir)
        else:
            # Load arguments
            assert (save_dir / 'options.yml').exists(), f'Options file does not exist: {save_dir / "options.yml"}'
            with open(save_dir / 'options.yml', 'r') as f:
                args = yaml.load(f, Loader=yaml.FullLoader)
                dataset_args = DatasetArgs.from_args(args['dataset_args'])

    save_dir.mkdir(parents=True, exist_ok=True)



        # Set a timer going to record how long this takes
    start_time = time.time()#

    # Create a directory to save dataset and logs
    param_path = save_dir / 'parameters.csv'

    # Save arguments to json file
    with open(save_dir / 'options.yml', 'w') as f:
        spec = {
            'created': START_TIMESTAMP,
            'dataset_args': to_dict(dataset_args),
        }
        yaml.dump(spec, f)

    logger.info('Processing raw scf data.')
    data_pickle = save_dir / runtime_args.ds_name
    logger.info(f'Raw data path: {runtime_args.raw_path}')
    process_raw_data(runtime_args.raw_path,cache_path=data_pickle.with_suffix('.pickle'))
    logger.info('Preprocessing complete.')
    logger.info(f'Processed {data_pickle}.')
    elapsed_time = time.time() - start_time
    logger.info(f'Finished in {elapsed_time // 60:.0f}m {elapsed_time % 60:.0f}s.')

def preproccess_data_v2():
    """ Preprocess the given new format data """

    dataset_args, runtime_args = parse_args()
    save_dir = DATA_PATH / 'processed' / runtime_args.ds_name

    if save_dir.exists():
        if runtime_args.overwrite_existing:
            logger.warning(f'Overwriting existing dataset at {save_dir}.')
            shutil.rmtree(save_dir)
        else:
            # Load arguments
            assert (save_dir / 'options.yml').exists(), f'Options file does not exist: {save_dir / "options.yml"}'
            with open(save_dir / 'options.yml', 'r') as f:
                args = yaml.load(f, Loader=yaml.FullLoader)
                dataset_args = DatasetArgs.from_args(args['dataset_args'])

    save_dir.mkdir(parents=True, exist_ok=True)



        # Set a timer going to record how long this takes
    start_time = time.time()#

    # Create a directory to save dataset and logs
    param_path = save_dir / 'parameters.csv'

    # Save arguments to json file
    with open(save_dir / 'options.yml', 'w') as f:
        spec = {
            'created': START_TIMESTAMP,
            'dataset_args': to_dict(dataset_args),
        }
        yaml.dump(spec, f)

    logger.info('Processing raw scf data.')
    data_pickle = save_dir / runtime_args.ds_name
    logger.info(f'Raw data path: {runtime_args.raw_path}')
    process_formated_data(runtime_args.raw_path, cache_path=data_pickle.with_suffix('.pickle'))
    logger.info('Preprocessing complete.')
    logger.info(f'Processed {data_pickle}.')
    elapsed_time = time.time() - start_time
    logger.info(f'Finished in {elapsed_time // 60:.0f}m {elapsed_time % 60:.0f}s.')


if __name__ == '__main__':
    preproccess_data_v2()