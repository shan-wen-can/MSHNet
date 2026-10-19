import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent

# ===== 输入路径：按项目根目录的相对路径填写 =====
METRIC_LOG = 'weight/NUAA-SIRST-2026-10-19-11/metric.log'

METRICS = [
    # key, y-label, color, fixed 0~1 axis
    ('IoU', 'IoU (global)', '#2a78d6', True),
    ('mIoU', 'mIoU (per-image mean)', '#eb6834', True),
    ('PD', 'PD', '#1baf7a', True),
    ('FA', 'FA (×10⁻⁶)', '#8b5cf6', False),
]

FIELD_RE = re.compile(r'(mIoU|IoU|PD|FA)\s+([0-9.]+)')
EPOCH_RE = re.compile(r'-\s*(\d+)\s*$')
CONFIG_RE = re.compile(r'(\w+)=([^\s,]+)')


def parse_metric_log(path):
    config = {}
    epochs = []
    series = {key: [] for key, _, _, _ in METRICS}
    test_values = {}

    with open(path, 'r', encoding='utf-8') as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith('#'):
                config.update(dict(CONFIG_RE.findall(line)))
                continue

            fields = {k: float(v) for k, v in FIELD_RE.findall(line)}
            if not fields:
                continue

            # Legacy logs: the "IoU" column was actually the per-image mean.
            if 'mIoU' not in fields and 'IoU' in fields:
                fields['mIoU'] = fields['IoU']
                fields['IoU'] = None

            if line.startswith('test'):
                test_values = fields
                continue

            head = line.split('\t', 1)[0].strip()
            match = EPOCH_RE.search(head)
            if not match:
                continue

            epochs.append(int(match.group(1)))
            for key in series:
                series[key].append(fields.get(key))

    return config, epochs, series, test_values


def plot_metric(run_name, key, ylabel, color, fixed, epochs, values,
                test_value, out_dir, config_text=''):
    pairs = [(e, v) for e, v in zip(epochs, values) if v is not None]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)

    if pairs:
        xs, ys = zip(*pairs)
        ax.plot(xs, ys, color=color, linewidth=1.6, marker='o', markersize=3)
    else:
        ax.text(0.5, 0.5, 'No data in this log', transform=ax.transAxes,
                ha='center', va='center', color='#666666')

    if test_value is not None:
        ax.axhline(test_value, color='#666666', linestyle='--', linewidth=1,
                   label='test')
        ax.legend(frameon=False)

    ax.set_title('%s - %s' % (run_name, key))
    ax.set_xlabel('Epoch')
    ax.set_ylabel(ylabel)
    ax.grid(True, which='both', alpha=0.25)

    if fixed and pairs:
        ax.set_ylim(0, 1.02)

    # FA often spans several orders of magnitude (early epochs are very noisy),
    # so use a symlog scale to keep both the spike and the later trend visible.
    if key == 'FA' and pairs:
        positive = [v for _, v in pairs if v > 0]
        if positive and max(positive) / min(positive) >= 100:
            ax.set_yscale('symlog', linthresh=1)
            ax.set_ylim(bottom=0)

    if config_text:
        ax.text(0.5, -0.24, config_text, transform=ax.transAxes,
                ha='center', va='top', fontsize=7, color='#666666')

    fig.tight_layout()
    fig.savefig(out_dir / ('%s.png' % key), bbox_inches='tight')
    plt.close(fig)


def main():
    log_path = Path(METRIC_LOG)
    if not log_path.is_absolute():
        log_path = ROOT / log_path

    if not log_path.is_file():
        raise SystemExit('metric.log not found: %s' % log_path)

    run_name = log_path.parent.name
    out_dir = ROOT / 'chart' / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    config, epochs, series, test_values = parse_metric_log(log_path)
    config_text = ' '.join(
        '%s=%s' % (key, config[key])
        for key in ['batch_size', 'eval_batch_size', 'epochs', 'lr',
                    'warm_epoch', 'seed', 'pd_fa_threshold']
        if key in config)
    if config_text:
        print('Config:', config_text)

    if not epochs:
        print('WARNING: no epoch rows found in %s; writing empty charts.'
              % log_path)

    for key, ylabel, color, fixed in METRICS:
        plot_metric(
            run_name, key, ylabel, color, fixed,
            epochs, series[key], test_values.get(key), out_dir, config_text)

    print('Saved 4 charts to %s' % out_dir)


if __name__ == '__main__':
    main()
