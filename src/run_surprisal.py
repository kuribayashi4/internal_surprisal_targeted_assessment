import json
import os
import argparse
import torch

from tqdm import tqdm
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.nn import CrossEntropyLoss
from tuned_lens import TunedLens

from config import HUFFINGFACE_KEY, CACHE_DIR

os.environ["TOKENIZERS_PARALLELISM"] = "false"
parser = argparse.ArgumentParser()
parser.add_argument("-m", "--model", required=True)
parser.add_argument("-b", "--batchsize", default=4, type=int)
parser.add_argument("-q", "--quantize", default="")
parser.add_argument("-d", "--data", default="SAP_SPR")
parser.add_argument("--trial", action="store_true")
parser.add_argument("--method", choices=["tuned-lens", "logit-lens"], default="logit-lens")
parser.add_argument("-c", "--cache", default=CACHE_DIR)
args = parser.parse_args()

def get_space_subword_idx(tokenizer):
    space_idx = []
    subword_idx = []

    for token, idx in tokenizer.vocab.items():
        if token.startswith("Ġ"):
            space_idx.append(idx)
        else:
            subword_idx.append(idx)

    return space_idx, subword_idx

def calc_pure_prob(tok_ls, sent_sup_sub, device):
    sent_sup_words = torch.tensor([sup.sum() for _, sup in zip(tok_ls, torch.tensor_split(sent_sup_sub, torch.cumsum(torch.tensor(tok_ls), dim=0)))]).to(device)
    return sent_sup_words

# def correct_multilingual_prob(tok_ls, sent_sup_words, logit, space_idx, subword_idx, device):

def correct_prob(tok_ls, sent_sup_words, logit, space_idx, device, eps=1e-10):
    eow_ids = torch.cumsum(torch.tensor(tok_ls), dim=0)
    # Convert to float32 for numerical stability with quantized models
    logit_float = logit.float()
    eow_prob_sum = logit_float.softmax(dim=-1)[eow_ids][:,space_idx].sum(dim=-1)
    # Avoid log(0) by clamping to a safe range [eps, 1.0]
    eow_prob_sum = torch.clamp(eow_prob_sum, min=eps, max=1.0)
    eow_prob = eow_prob_sum.log2()
    eow_prob_prev = torch.cat([torch.zeros(1).to(device), eow_prob[:-1]])
    corrected_sent_sup_words = sent_sup_words - eow_prob + eow_prob_prev
    # Additional safety: replace inf/nan with 0 and clamp to reasonable range
    corrected_sent_sup_words = torch.where(
        torch.isfinite(corrected_sent_sup_words),
        corrected_sent_sup_words,
        torch.zeros_like(corrected_sent_sup_words)
    )
    return corrected_sent_sup_words

@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    article2tokens = json.load(open(f"data/{args.data}/tokens.json"))
    loss_fct = CrossEntropyLoss(ignore_index=-100, reduction="none")

    access_token = HUFFINGFACE_KEY
    tokenizer = AutoTokenizer.from_pretrained(args.model, cache_dir=args.cache)
    tokenizer.pad_token = tokenizer.eos_token

    space_idx, subword_idx = get_space_subword_idx(tokenizer)

    path = f"results/{args.method}/{args.data}/{os.path.basename(args.model)}"
    os.makedirs(path, exist_ok=True)

    if args.quantize == "4bit":
        gpt2_model = AutoModelForCausalLM.from_pretrained(args.model, token=access_token, load_in_4bit=True, cache_dir=args.cache)
        gpt2_model.eval()
    elif args.quantize == "8bit":
        gpt2_model = AutoModelForCausalLM.from_pretrained(args.model, token=access_token, load_in_8bit=True, cache_dir=args.cache)
        gpt2_model.eval()
    else:
        gpt2_model = AutoModelForCausalLM.from_pretrained(args.model, token=access_token, cache_dir=args.cache)
        gpt2_model.to(device).eval() 
    

    if "gpt" in args.model.lower():
        last_ln = gpt2_model.transformer.ln_f
        lm_head = gpt2_model.lm_head
    elif "opt" in args.model:
        last_ln = gpt2_model.model.decoder.final_layer_norm
        lm_head = gpt2_model.lm_head
    elif "pythia" in args.model:
        last_ln = gpt2_model.gpt_neox.final_layer_norm
        lm_head = gpt2_model.embed_out
    else:
        raise ValueError("this model is not supported")
    loss_fct = CrossEntropyLoss(ignore_index=-100, reduction="none")
    bos_string = tokenizer.decode(gpt2_model.config.bos_token_id)
    
    article2surprisals = defaultdict(lambda: defaultdict(list))
    article2corrected_surprisals = defaultdict(lambda: defaultdict(list))

    if args.trial:
        article2tokens = {k: v for k, v in list(article2tokens.items())[:1]}

    eps=1e-8
    if args.method == "tuned-lens":
        tuned_lens = TunedLens.from_model_and_pretrained(gpt2_model, cache_dir=args.cache).to(gpt2_model.device)

    print(args.model)
    for article_id, sents in article2tokens.items():
        print(article_id)
        for i in tqdm(range(0, len(sents), args.batchsize)):
            batch_sents = sents[i:i+args.batchsize]
            tok_lss = []
            for sent in batch_sents:
                tok_ls = [len(tokenizer(" "+tok, return_tensors="pt", add_special_tokens=False)["input_ids"][0]) for tok in sent]
                tok_lss.append(tok_ls)
            encoded_sents = tokenizer([bos_string + " " + " ".join(sent) for sent in batch_sents], return_tensors="pt", padding=True, add_special_tokens=False, padding_side='right')["input_ids"].to(device)

            # (info, layres, batchsize, input_length+1, hidden_size)
            outputs = gpt2_model(encoded_sents, output_hidden_states=True)
            gold_logit = outputs[0]
            reps = torch.stack(outputs[2]).to(gold_logit.device)
            target_ids = encoded_sents[:,1:].to(gold_logit.device)

            if args.method == "tuned-lens":
                tuned_lens = tuned_lens.to(gold_logit.device)

            del outputs

            for layer_id, layer_rep in enumerate(reps):
                if layer_id == len(reps) - 1:
                    layer_logit = lm_head(layer_rep).to(gold_logit.device)
                else:
                    if args.method == "logit-lens":
                        layer_logit = lm_head(last_ln(layer_rep)).to(gold_logit.device)
                    else:
                        layer_logit = tuned_lens(layer_rep, idx=layer_id).to(gold_logit.device)

                surprisal_subwords = loss_fct(layer_logit[:,:-1,:].transpose(1,2), target_ids) + eps

                for sent_sup_sub, tok_ls, logit in zip(surprisal_subwords, tok_lss, layer_logit):
                    sent_sup_words = calc_pure_prob(tok_ls, sent_sup_sub, gold_logit.device)
                    article2surprisals[layer_id][article_id].append(sent_sup_words.detach().cpu().tolist())
                    corrected_sent_sup_words = correct_prob(tok_ls, sent_sup_words, logit, space_idx, gold_logit.device)
                    article2corrected_surprisals[layer_id][article_id].append(corrected_sent_sup_words.detach().cpu().tolist())
            del reps
            del surprisal_subwords

        assert len(article2surprisals[0][article_id]) == len(sents)
        assert len([surprisal for sent_surprisals in article2surprisals[0][article_id] for surprisal in sent_surprisals]) == len([tok for sent in sents for tok in sent])
        
    json.dump(article2surprisals, open(f"{path}/surprisal.json", "w"))
    json.dump(article2corrected_surprisals, open(f"{path}/corrected_surprisal.json", "w"))

if __name__ == "__main__":
    main()