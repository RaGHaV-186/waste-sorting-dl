set -e
export PYTHONUNBUFFERED=1
source .venv/bin/activate
python trash/tdata.py
python trash/tclassical.py
python trash/tnets.py T4 T5 T2 T3 T1
python trash/tsummary.py
python trash/tcharts.py
