#!/bin/bash

python src/run_kl.py --divergence both -m gpt2 
python src/run_kl.py --divergence both -m gpt2-medium 
python src/run_kl.py --divergence both -m gpt2-large -b 2 
python src/run_kl.py --divergence both -m gpt2-xl -b 2 

python src/run_kl.py --divergence both -m facebook/opt-125m 
python src/run_kl.py --divergence both -m facebook/opt-1.3b 
python src/run_kl.py --divergence both -m facebook/opt-2.7b 
python src/run_kl.py --divergence both -m facebook/opt-6.7b 
python src/run_kl.py --divergence both -m facebook/opt-13b -q 8bit 
python src/run_kl.py --divergence both -m facebook/opt-30b -q 4bit 
python src/run_kl.py --divergence both -m facebook/opt-66b -q 4bit 

python src/run_kl.py --divergence both -m EleutherAI/pythia-70m-deduped 
python src/run_kl.py --divergence both -m EleutherAI/pythia-160m-deduped 
python src/run_kl.py --divergence both -m EleutherAI/pythia-410m-deduped 
python src/run_kl.py --divergence both -m EleutherAI/pythia-1b-deduped 
python src/run_kl.py --divergence both -m EleutherAI/pythia-1.4b-deduped 
python src/run_kl.py --divergence both -m EleutherAI/pythia-2.8b-deduped  -q 8bit 
python src/run_kl.py --divergence both -m EleutherAI/pythia-6.9b-deduped  -q 8bit 
python src/run_kl.py --divergence both -m EleutherAI/pythia-12b-deduped  -q 8bit 

python src/run_kl.py --divergence both --aggregation sum -m gpt2 
python src/run_kl.py --divergence both --aggregation sum -m gpt2-medium 
python src/run_kl.py --divergence both --aggregation sum -m gpt2-large -b 2 
python src/run_kl.py --divergence both --aggregation sum -m gpt2-xl -b 2 

python src/run_kl.py --divergence both --aggregation sum -m facebook/opt-125m 
python src/run_kl.py --divergence both --aggregation sum -m facebook/opt-1.3b 
python src/run_kl.py --divergence both --aggregation sum -m facebook/opt-2.7b 
python src/run_kl.py --divergence both --aggregation sum -m facebook/opt-6.7b 
python src/run_kl.py --divergence both --aggregation sum -m facebook/opt-13b -q 8bit 
python src/run_kl.py --divergence both --aggregation sum -m facebook/opt-30b -q 4bit 
python src/run_kl.py --divergence both --aggregation sum -m facebook/opt-66b -q 4bit 

python src/run_kl.py --divergence both --aggregation sum -m EleutherAI/pythia-70m-deduped 
python src/run_kl.py --divergence both --aggregation sum -m EleutherAI/pythia-160m-deduped 
python src/run_kl.py --divergence both --aggregation sum -m EleutherAI/pythia-410m-deduped 
python src/run_kl.py --divergence both --aggregation sum -m EleutherAI/pythia-1b-deduped 
python src/run_kl.py --divergence both --aggregation sum -m EleutherAI/pythia-1.4b-deduped 
python src/run_kl.py --divergence both --aggregation sum -m EleutherAI/pythia-2.8b-deduped  -q 8bit 
python src/run_kl.py --divergence both --aggregation sum -m EleutherAI/pythia-6.9b-deduped  -q 8bit 
python src/run_kl.py --divergence both --aggregation sum -m EleutherAI/pythia-12b-deduped  -q 8bit 