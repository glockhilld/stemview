"""python -m stemview serve CONFIG [CONFIG ...] [options]"""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
