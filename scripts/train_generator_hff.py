from pathlib import Path
import argparse
from pafs.config import load_config, ensure_dirs
from pafs.generator import train_generator_hff
from pafs.models import load_resnet50_frozen
from pafs.utils import get_device, set_seed

parser = argparse.ArgumentParser()
parser.add_argument('--config', default='configs/cifar100_demo.yaml')
args = parser.parse_args()

cfg = load_config(args.config)
ensure_dirs(cfg)
set_seed(int(cfg['seed']))
device = get_device(cfg.get('device'))
backbone = load_resnet50_frozen(cfg['model']['num_classes'], device)
out = Path(cfg['paths']['checkpoint_dir']) / 'generator_hff.pth'
path = train_generator_hff(cfg, backbone, device, out)
print(f'Saved generator to: {path}')
