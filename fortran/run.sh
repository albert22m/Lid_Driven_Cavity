#!/bin/bash
set -e
cd "$(dirname "$0")"

make clean && make MODE=release && ./cavity
python3 plot.py mag
python3 plot.py p
python3 plot.py u
python3 plot.py v
