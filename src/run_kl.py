import json
import os
import argparse
import math
import torch

from tqdm import tqdm
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForCausalLM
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
parser.add_argument("--divergence", choices=["kl", "js", "both"], default="kl")
parser.add_argument("--aggregation", choices=["first", "sum"], default="sum")
args = parser.parse_args()

def get_output_suffix(aggregation):
    return "_sum" if aggregation == "sum" else ""

def aggregate_word_scores(tok_ls, sent_subword_scores, device, aggregation):
    subword_splits = torch.tensor_split(sent_subword_scores, torch.cumsum(torch.tensor(tok_ls), dim=0))
    if aggregation == "first":
        word_scores = torch.tensor([subword_scores[0] for _, subword_scores in zip(tok_ls, subword_splits)]).to(device)
    else:
        word_scores = torch.tensor([subword_scores.sum() for _, subword_scores in zip(tok_ls, subword_splits)]).to(device)
    return word_scores

def calc_log_probs(layer_rep, layer_id, reps_len, method, last_ln, lm_head, tuned_lens, device):
    if layer_id == reps_len - 1:
        layer_logit = lm_head(layer_rep).to(device)
    else:
        if method == "logit-lens":
            layer_logit = lm_head(last_ln(layer_rep)).to(device)
        else:
            layer_logit = tuned_lens(layer_rep, idx=layer_id).to(device)
    return torch.log_softmax(layer_logit[:, :-1, :].float(), dim=-1)

def calc_kl_divergence(source_log_probs, target_log_probs):
    source_probs = source_log_probs.exp()
    return (source_probs * (source_log_probs - target_log_probs)).sum(dim=-1) / math.log(2.0)

def calc_js_divergence(log_probs_p, log_probs_q):
    probs_p = log_probs_p.exp()
    probs_q = log_probs_q.exp()
    log_m = torch.logaddexp(log_probs_p, log_probs_q) - math.log(2.0)
    kl_p_m = (probs_p * (log_probs_p - log_m)).sum(dim=-1) / math.log(2.0)
    kl_q_m = (probs_q * (log_probs_q - log_m)).sum(dim=-1) / math.log(2.0)
    return 0.5 * (kl_p_m + kl_q_m)

@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    article2tokens = json.load(open(f"data/{args.data}/tokens.json"))

    access_token = HUFFINGFACE_KEY
    tokenizer = AutoTokenizer.from_pretrained(args.model, cache_dir=args.cache)
    tokenizer.pad_token = tokenizer.eos_token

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
    bos_string = tokenizer.decode(gpt2_model.config.bos_token_id)
    
    article2kl_scores = defaultdict(list)
    article2js_scores = defaultdict(list)

    if args.trial:
        article2tokens = {k: v for k, v in list(article2tokens.items())[:1]}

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

            if args.method == "tuned-lens":
                tuned_lens = tuned_lens.to(gold_logit.device)

            del outputs

            first_layer_id = 1
            last_layer_id = len(reps) - 1
            first_layer_log_probs = calc_log_probs(
                reps[first_layer_id],
                first_layer_id,
                len(reps),
                args.method,
                last_ln,
                lm_head,
                tuned_lens if args.method == "tuned-lens" else None,
                gold_logit.device,
            )
            last_layer_log_probs = calc_log_probs(
                reps[last_layer_id],
                last_layer_id,
                len(reps),
                args.method,
                last_ln,
                lm_head,
                tuned_lens if args.method == "tuned-lens" else None,
                gold_logit.device,
            )

            if args.divergence in ["kl", "both"]:
                kl_subwords = calc_kl_divergence(last_layer_log_probs, first_layer_log_probs)
                for sent_kl_sub, tok_ls in zip(kl_subwords, tok_lss):
                    sent_kl_words = aggregate_word_scores(tok_ls, sent_kl_sub, gold_logit.device, args.aggregation)
                    article2kl_scores[article_id].append(sent_kl_words.detach().cpu().tolist())

            if args.divergence in ["js", "both"]:
                js_subwords = calc_js_divergence(last_layer_log_probs, first_layer_log_probs)
                for sent_js_sub, tok_ls in zip(js_subwords, tok_lss):
                    sent_js_words = aggregate_word_scores(tok_ls, sent_js_sub, gold_logit.device, args.aggregation)
                    article2js_scores[article_id].append(sent_js_words.detach().cpu().tolist())
            del reps
            if args.divergence in ["kl", "both"]:
                del kl_subwords
            if args.divergence in ["js", "both"]:
                del js_subwords

        if args.divergence in ["kl", "both"]:
            assert len(article2kl_scores[article_id]) == len(sents)
            assert len([score for sent_scores in article2kl_scores[article_id] for score in sent_scores]) == len([tok for sent in sents for tok in sent])
        if args.divergence in ["js", "both"]:
            assert len(article2js_scores[article_id]) == len(sents)
            assert len([score for sent_scores in article2js_scores[article_id] for score in sent_scores]) == len([tok for sent in sents for tok in sent])
        
    output_suffix = get_output_suffix(args.aggregation)
    if args.divergence in ["kl", "both"]:
        json.dump(article2kl_scores, open(f"{path}/kl_divergence{output_suffix}.json", "w"))
    if args.divergence in ["js", "both"]:
        json.dump(article2js_scores, open(f"{path}/js_divergence{output_suffix}.json", "w"))

if __name__ == "__main__":
    main()