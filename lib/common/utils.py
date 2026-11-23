import numpy as np
import torch


def get_device():
    # every batch of a run has the same grid shape: let cuDNN pick its fastest 3D convolutions
    torch.backends.cudnn.benchmark = True
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def in_notebook():
    try:
        from IPython import get_ipython

        ip = get_ipython()
        return ip is not None and "IPKernelApp" in ip.config
    except Exception:
        return False


def show_png(path, width=1100):
    if not in_notebook():
        return
    from IPython.display import Image, display

    display(Image(filename=path, width=width))


def apply_overrides(config, overrides):
    """Reset a model's config module to its defaults, then apply the given overrides."""
    defaults = config.__dict__.setdefault(
        "_DEFAULTS", {k: v for k, v in vars(config).items() if k.isupper()}
    )
    for key, value in defaults.items():
        setattr(config, key, value)
    for key, value in overrides.items():
        if key not in defaults:
            raise KeyError(f"{config.__name__} has no setting {key}")
        setattr(config, key, value)


def print_metrics_table(rows, keys):
    print(f"{'estimator':<28}" + "".join(f"{k:>16}" for k in keys))
    for name, m in rows:
        print(f"{name:<28}" + "".join(f"{m.get(k, float('nan')):>16.4f}" for k in keys))


def json_default(obj):
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)
