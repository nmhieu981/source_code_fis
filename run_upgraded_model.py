"""Run V9 by default, or pass --mode pfs_a / pfs_b for the experimental PFS model."""
from pathlib import Path
import sys
import yaml
from run_model import main as run_model


def main(argv=None):
    root = Path(__file__).resolve().parent
    path = root/'configs/experiments.yaml'
    suite = yaml.safe_load(path.read_text(encoding='utf-8'))
    sequence = next(item for item in suite['datasets'] if item['id'] == 'picture')
    # User-confirmed timestamps/cadence from the existing sequence configuration.
    args = ['--mode','thesis_ch2','--dataset',str((path.parent/sequence['images']).resolve()),
            '--start-time',sequence['start_time'],'--interval-minutes',str(sequence['interval_minutes'])]
    args.extend(sys.argv[1:] if argv is None else argv)
    return run_model(args)


if __name__ == '__main__':
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    raise SystemExit(main())
