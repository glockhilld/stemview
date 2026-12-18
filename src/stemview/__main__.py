"""python -m stemview serve CONFIG [CONFIG ...] [options]  /  python -m stemview convert-config OLD.toml OUTDIR"""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
