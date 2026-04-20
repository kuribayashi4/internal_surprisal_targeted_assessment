#!/bin/bash

# internal surprisal
python src/calc_ppp.py -m "gpt2"
python src/calc_ppp.py -m "gpt2-medium"
python src/calc_ppp.py -m "gpt2-large"
python src/calc_ppp.py -m "gpt2-xl"

python src/calc_ppp.py -m "gpt2" -l "tuned-lens"
python src/calc_ppp.py -m "gpt2-large" -l "tuned-lens"
python src/calc_ppp.py -m "gpt2-xl" -l "tuned-lens"

python src/calc_ppp.py -m "opt-125m"
python src/calc_ppp.py -m "opt-350m"
python src/calc_ppp.py -m "opt-1.3b"
python src/calc_ppp.py -m "opt-2.7b"
python src/calc_ppp.py -m "opt-6.7b"
python src/calc_ppp.py -m "opt-13b"
python src/calc_ppp.py -m "opt-30b"
python src/calc_ppp.py -m "opt-66b"

python src/calc_ppp.py -m "opt-125m" -l "tuned-lens"
python src/calc_ppp.py -m "opt-1.3b" -l "tuned-lens"
python src/calc_ppp.py -m "opt-6.7b" -l "tuned-lens"

python src/calc_ppp.py -m "pythia-70m-deduped"
python src/calc_ppp.py -m "pythia-160m-deduped"
python src/calc_ppp.py -m "pythia-410m-deduped"
python src/calc_ppp.py -m "pythia-1b-deduped"
python src/calc_ppp.py -m "pythia-1.4b-deduped"
python src/calc_ppp.py -m "pythia-2.8b-deduped"
python src/calc_ppp.py -m "pythia-6.9b-deduped"
python src/calc_ppp.py -m "pythia-12b-deduped"

python src/calc_ppp.py -m "pythia-70m-deduped" -l "tuned-lens"
python src/calc_ppp.py -m "pythia-160m-deduped" -l "tuned-lens"
python src/calc_ppp.py -m "pythia-410m-deduped" -l "tuned-lens"
python src/calc_ppp.py -m "pythia-1b-deduped-v0" -l "tuned-lens"
python src/calc_ppp.py -m "pythia-1.4b-deduped" -l "tuned-lens"
python src/calc_ppp.py -m "pythia-2.8b-deduped" -l "tuned-lens"
python src/calc_ppp.py -m "pythia-6.9b-deduped" -l "tuned-lens"
python src/calc_ppp.py -m "pythia-12b-deduped" -l "tuned-lens"

# surprisal update
python src/calc_ppp_surprisal_update.py -m "gpt2"
python src/calc_ppp_surprisal_update.py -m "gpt2-medium"
python src/calc_ppp_surprisal_update.py -m "gpt2-large"
python src/calc_ppp_surprisal_update.py -m "gpt2-xl"

python src/calc_ppp_surprisal_update.py -m "opt-125m"
python src/calc_ppp_surprisal_update.py -m "opt-350m"
python src/calc_ppp_surprisal_update.py -m "opt-1.3b"
python src/calc_ppp_surprisal_update.py -m "opt-2.7b"
python src/calc_ppp_surprisal_update.py -m "opt-6.7b"
python src/calc_ppp_surprisal_update.py -m "opt-13b"
python src/calc_ppp_surprisal_update.py -m "opt-30b"
python src/calc_ppp_surprisal_update.py -m "opt-66b"

python src/calc_ppp_surprisal_update.py -m "pythia-70m-deduped"
python src/calc_ppp_surprisal_update.py -m "pythia-160m-deduped"
python src/calc_ppp_surprisal_update.py -m "pythia-410m-deduped"
python src/calc_ppp_surprisal_update.py -m "pythia-1b-deduped"
python src/calc_ppp_surprisal_update.py -m "pythia-1.4b-deduped"
python src/calc_ppp_surprisal_update.py -m "pythia-2.8b-deduped"
python src/calc_ppp_surprisal_update.py -m "pythia-6.9b-deduped"
python src/calc_ppp_surprisal_update.py -m "pythia-12b-deduped"

# KL divergence
python src/calc_ppp_kl.py -m "gpt2"
python src/calc_ppp_kl.py -m "gpt2-medium"
python src/calc_ppp_kl.py -m "gpt2-large"
python src/calc_ppp_kl.py -m "gpt2-xl"

python src/calc_ppp_kl.py -m "opt-125m"
python src/calc_ppp_kl.py -m "opt-350m"
python src/calc_ppp_kl.py -m "opt-1.3b"
python src/calc_ppp_kl.py -m "opt-2.7b"
python src/calc_ppp_kl.py -m "opt-6.7b"
python src/calc_ppp_kl.py -m "opt-13b"
python src/calc_ppp_kl.py -m "opt-30b"
python src/calc_ppp_kl.py -m "opt-66b"

python src/calc_ppp_kl.py -m "pythia-70m-deduped"
python src/calc_ppp_kl.py -m "pythia-160m-deduped"
python src/calc_ppp_kl.py -m "pythia-410m-deduped"
python src/calc_ppp_kl.py -m "pythia-1b-deduped"
python src/calc_ppp_kl.py -m "pythia-1.4b-deduped"
python src/calc_ppp_kl.py -m "pythia-2.8b-deduped"
python src/calc_ppp_kl.py -m "pythia-6.9b-deduped"
python src/calc_ppp_kl.py -m "pythia-12b-deduped"

# JS divergence
python src/calc_ppp_kl.py -m "gpt2" --divergence js
python src/calc_ppp_kl.py -m "gpt2-medium" --divergence js
python src/calc_ppp_kl.py -m "gpt2-large" --divergence js
python src/calc_ppp_kl.py -m "gpt2-xl" --divergence js

python src/calc_ppp_kl.py -m "opt-125m" --divergence js
python src/calc_ppp_kl.py -m "opt-350m" --divergence js
python src/calc_ppp_kl.py -m "opt-1.3b" --divergence js
python src/calc_ppp_kl.py -m "opt-2.7b" --divergence js
python src/calc_ppp_kl.py -m "opt-6.7b" --divergence js
python src/calc_ppp_kl.py -m "opt-13b" --divergence js
python src/calc_ppp_kl.py -m "opt-30b" --divergence js
python src/calc_ppp_kl.py -m "opt-66b" --divergence js

python src/calc_ppp_kl.py -m "pythia-70m-deduped" --divergence js
python src/calc_ppp_kl.py -m "pythia-160m-deduped" --divergence js
python src/calc_ppp_kl.py -m "pythia-410m-deduped" --divergence js
python src/calc_ppp_kl.py -m "pythia-1b-deduped" --divergence js
python src/calc_ppp_kl.py -m "pythia-1.4b-deduped" --divergence js
python src/calc_ppp_kl.py -m "pythia-2.8b-deduped" --divergence js
python src/calc_ppp_kl.py -m "pythia-6.9b-deduped" --divergence js
python src/calc_ppp_kl.py -m "pythia-12b-deduped" --divergence js

# JS + surprisal
python src/calc_ppp_kl_delta.py -m "gpt2" --divergence js
python src/calc_ppp_kl_delta.py -m "gpt2-medium" --divergence js
python src/calc_ppp_kl_delta.py -m "gpt2-large" --divergence js
python src/calc_ppp_kl_delta.py -m "gpt2-xl" --divergence js

python src/calc_ppp_kl_delta.py -m "opt-125m" --divergence js
python src/calc_ppp_kl_delta.py -m "opt-350m" --divergence js
python src/calc_ppp_kl_delta.py -m "opt-1.3b" --divergence js
python src/calc_ppp_kl_delta.py -m "opt-2.7b" --divergence js
python src/calc_ppp_kl_delta.py -m "opt-6.7b" --divergence js
python src/calc_ppp_kl_delta.py -m "opt-13b" --divergence js
python src/calc_ppp_kl_delta.py -m "opt-30b" --divergence js
python src/calc_ppp_kl_delta.py -m "opt-66b" --divergence js

python src/calc_ppp_kl_delta.py -m "pythia-70m-deduped" --divergence js
python src/calc_ppp_kl_delta.py -m "pythia-160m-deduped" --divergence js
python src/calc_ppp_kl_delta.py -m "pythia-410m-deduped" --divergence js
python src/calc_ppp_kl_delta.py -m "pythia-1b-deduped" --divergence js
python src/calc_ppp_kl_delta.py -m "pythia-1.4b-deduped" --divergence js
python src/calc_ppp_kl_delta.py -m "pythia-2.8b-deduped" --divergence js
python src/calc_ppp_kl_delta.py -m "pythia-6.9b-deduped" --divergence js
python src/calc_ppp_kl_delta.py -m "pythia-12b-deduped" --divergence js