set -e
export PYTHONUNBUFFERED=1
source .venv/bin/activate
echo "== data cache (12 categories)"
python src/data.py
echo "== shortcut score"
python src/shortcut.py
echo "== E0 classical"
python src/classical.py
echo "== E4 ResNet-18 frozen"
python src/supervised.py E4
echo "== E6 PatchCore-lite"
python src/patchcore.py
echo "== E1 MLP, E2 SimpleCNN"
python src/supervised.py E1 E2
echo "== ALL DONE"
