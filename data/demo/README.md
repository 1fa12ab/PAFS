# Datasets

## CIFAR-100 (Demo & Paper Settings)
The CIFAR-100 workflows download the dataset automatically via `torchvision.datasets.CIFAR100` into the configured `paths.data_root` directory.

## ImageNet (Paper Settings & Auxiliary Generator Data)
No raw ImageNet images or pretrained generator weights are bundled in this repository.
For ImageNet federated experiments and HFF generator training, prepare a standard `ImageFolder` layout locally:

```text
/path/to/imagenet/
├── train/
│   ├── n01440764/
│   └── ...
└── val/
    ├── n01440764/
    └── ...
```

Update `paths.data_root` and `generator.aux_data_root` in the corresponding YAML configuration before running.
