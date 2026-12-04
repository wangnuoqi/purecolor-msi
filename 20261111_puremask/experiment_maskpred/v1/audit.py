"""Audit the shared dataset without changing its existing split or dimensions."""
import argparse
import json
from pathlib import Path
from maskpred.config import load_config
from maskpred.data import audit_dataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default=str(Path(__file__).with_name('config.json')))
    p.add_argument('--output', default='data_audit.json')
    a = p.parse_args()
    result = audit_dataset(load_config(a.config).split_csv)
    Path(a.output).write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'source_cross_split'}, indent=2))


if __name__ == '__main__':
    main()
