import argparse
from pafs.config import load_config, ensure_dirs
from pafs.reconstruction import reconstruct_one_target
from pafs.utils import get_device, set_seed

parser = argparse.ArgumentParser()
parser.add_argument('--config', default='configs/cifar100_demo.yaml')
parser.add_argument('--defense', default='none', choices=['none', 'multikrum', 'fang'])
args = parser.parse_args()

cfg = load_config(args.config)
ensure_dirs(cfg)
set_seed(int(cfg['seed']))
device = get_device(cfg.get('device'))
out_dir = reconstruct_one_target(cfg, device, defense=args.defense)
print(f'Results saved to: {out_dir}')
