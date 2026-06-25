import argparse
from pafs.config import load_config, ensure_dirs
from pafs.federated import train_malicious_model
from pafs.utils import get_device, set_seed

parser = argparse.ArgumentParser()
parser.add_argument('--config', default='configs/cifar100_demo.yaml')
args = parser.parse_args()

cfg = load_config(args.config)
ensure_dirs(cfg)
set_seed(int(cfg['seed']))
device = get_device(cfg.get('device'))
out = train_malicious_model(cfg, device)
print(f'Saved malicious model to: {out}')
