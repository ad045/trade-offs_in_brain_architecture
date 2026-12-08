# Make the repository importable, then activate the conda environment.
#   source env.sh
#
# Both the repository root and `src/` go on PYTHONPATH, because the pipeline uses
# both import styles (`from src.config.path import ...` and `from config.path import ...`).
REPO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export PYTHONPATH="$REPO:$REPO/src:$PYTHONPATH"

# Where data/ and output/ physically live (override if you relocate them).
export FOURD_LAB_ROOT="${FOURD_LAB_ROOT:-$REPO}"
