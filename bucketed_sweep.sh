set -euo pipefail
cd "$(dirname "$0")"

for G in 8 16 32; do
    python exp/run_grpo.py --group_size "${G}" --n_steps 20 --n_prompts 500 --output_dir results --bucket
done

python exp/disaggregated.py --results_dir results --output_dir results
