"""Export installed package versions and runtime details for the current environment."""
from __future__ import annotations
import argparse
import importlib.metadata as metadata
import json
import platform
import sys
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    packages=sorted({(d.metadata['Name'],d.version) for d in metadata.distributions() if d.metadata.get('Name')})
    (args.output/'requirements-exact.txt').write_text(''.join(f'{n}=={v}\n' for n,v in packages),encoding='utf-8')
    data={'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'packages':dict(packages)}
    try:
        import torch
        data['torch_cuda']=torch.version.cuda
        data['cudnn']=torch.backends.cudnn.version()
    except ImportError:
        pass
    (args.output/'environment.json').write_text(json.dumps(data,indent=2),encoding='utf-8')


if __name__=='__main__':main()
