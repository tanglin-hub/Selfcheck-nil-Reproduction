#!/usr/bin/env bash
set -euo pipefail
source /home/dataset-assist-0/tanglin/nlp/work/clash/proxy_env.sh
unset ALL_PROXY all_proxy
export HF_HOME=/home/dataset-assist-0/tanglin/nlp/work/hf_home
export HUGGINGFACE_HUB_CACHE=/home/dataset-assist-0/tanglin/nlp/work/hf_cache
export HF_DATASETS_CACHE=/home/dataset-assist-0/tanglin/nlp/work/datasets_cache
export TMPDIR=/home/dataset-assist-0/tanglin/nlp/work/tmpbuild
export PYTHONUNBUFFERED=1
setsid /opt/conda/envs/nlp/bin/python -u /home/dataset-assist-0/tanglin/nlp/work/code/eval_selfcheck_nli_sentence_ap.py > /home/dataset-assist-0/tanglin/nlp/work/runtime/eval_selfcheck_nli.log 2>&1 < /dev/null &
echo $! > /home/dataset-assist-0/tanglin/nlp/work/runtime/eval_selfcheck_nli.pid
sleep 2
cat /home/dataset-assist-0/tanglin/nlp/work/runtime/eval_selfcheck_nli.pid
