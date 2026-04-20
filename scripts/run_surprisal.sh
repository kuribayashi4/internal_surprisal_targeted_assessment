#!/bin/bash

python src/run_surprisal.py -m gpt2 -d SAP_SPR
python src/run_surprisal.py -m gpt2-medium -d SAP_SPR
python src/run_surprisal.py -m gpt2-large -b 2 -d SAP_SPR
python src/run_surprisal.py -m gpt2-xl -b 2 -d SAP_SPR

python src/run_surprisal.py -m facebook/opt-125m -d SAP_SPR
python src/run_surprisal.py -m facebook/opt-1.3b -d SAP_SPR
python src/run_surprisal.py -m facebook/opt-2.7b -d SAP_SPR
python src/run_surprisal.py -m facebook/opt-6.7b -d SAP_SPR
python src/run_surprisal.py -m facebook/opt-13b -q 8bit -d SAP_SPR
python src/run_surprisal.py -m facebook/opt-30b -q 4bit -d SAP_SPR
python src/run_surprisal.py -m facebook/opt-66b -q 4bit -d SAP_SPR

python src/run_surprisal.py -m EleutherAI/pythia-70m-deduped -d SAP_SPR
python src/run_surprisal.py -m EleutherAI/pythia-160m-deduped -d SAP_SPR
python src/run_surprisal.py -m EleutherAI/pythia-410m-deduped -d SAP_SPR
python src/run_surprisal.py -m EleutherAI/pythia-1b-deduped -d SAP_SPR
python src/run_surprisal.py -m EleutherAI/pythia-1.4b-deduped -d SAP_SPR
python src/run_surprisal.py -m EleutherAI/pythia-2.8b-deduped -d SAP_SPR -q 8bit 
python src/run_surprisal.py -m EleutherAI/pythia-6.9b-deduped -d SAP_SPR -q 8bit 
python src/run_surprisal.py -m EleutherAI/pythia-12b-deduped -d SAP_SPR -q 8bit 


python src/run_surprisal.py -m gpt2 -d SAP_SPR --method tuned-lens
python src/run_surprisal.py -m gpt2-large -d SAP_SPR --method tuned-lens
python src/run_surprisal.py -m gpt2-xl -d SAP_SPR --method tuned-lens

python src/run_surprisal.py -m facebook/opt-125m -d SAP_SPR --method tuned-lens
python src/run_surprisal.py -m facebook/opt-1.3b -d SAP_SPR --method tuned-lens
python src/run_surprisal.py -m facebook/opt-6.7b -d SAP_SPR --method tuned-lens

python src/run_surprisal.py -m EleutherAI/pythia-70m-deduped -d SAP_SPR --method tuned-lens
python src/run_surprisal.py -m EleutherAI/pythia-160m-deduped -d SAP_SPR --method tuned-lens
python src/run_surprisal.py -m EleutherAI/pythia-410m-deduped -d SAP_SPR --method tuned-lens
python src/run_surprisal.py -m EleutherAI/pythia-1b-deduped-v0 -d SAP_SPR --method tuned-lens
python src/run_surprisal.py -m EleutherAI/pythia-1.4b-deduped -d SAP_SPR --method tuned-lens
python src/run_surprisal.py -m EleutherAI/pythia-2.8b-deduped -d SAP_SPR --method tuned-lens
python src/run_surprisal.py -m EleutherAI/pythia-6.9b-deduped -d SAP_SPR --method tuned-lens
python src/run_surprisal.py -m EleutherAI/pythia-12b-deduped -d SAP_SPR --method tuned-lens -q 8bit