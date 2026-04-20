import json
import argparse
import pandas as pd
import statsmodels.api as sm
import numpy as np
from scipy import stats

from patsy import dmatrices

parser = argparse.ArgumentParser()
parser.add_argument("-m", "--model", type=str, default="gpt2", help="Model to use for analysis")
parser.add_argument("-l", "--lens", type=str, default="logit-lens", help="Lens to use for analysis")
args = parser.parse_args()  


df = pd.read_csv('data/SAP_SPR/all.txt.averaged_rt.annotation')

MODEL = args.model
METHOD = args.lens

print(MODEL, METHOD)
surprisal = json.load(open(f'results/{METHOD}/SAP_SPR/{MODEL}/corrected_surprisal.json'))

# Get layer IDs and sort them
layer_ids = sorted([int(lid) for lid in surprisal.keys()])
first_layer = "1"
last_layer = str(layer_ids[-1])

print(f"First layer: {first_layer}, Last layer: {last_layer}")

results = []

df_rt = df.copy()

# Collect all surprisal values for normalization
first_layer_surprisals = []
last_layer_surprisals = []

for idx, row in df_rt.iterrows():
    sent_id = str(row["sent_id"])
    token_idx = int(row["tokenN_in_sent"])
    first_layer_surprisals.append(surprisal[first_layer][sent_id][0][token_idx])
    last_layer_surprisals.append(surprisal[last_layer][sent_id][0][token_idx])

# Z-score normalization for each layer
first_mean = np.mean(first_layer_surprisals)
first_std = np.std(first_layer_surprisals)
last_mean = np.mean(last_layer_surprisals)
last_std = np.std(last_layer_surprisals)

# Calculate normalized surprisal difference (normalized_last_layer - normalized_first_layer)
df_rt.loc[:, "interest"] = df_rt.apply(
    lambda x: ((surprisal[last_layer][str(x["sent_id"])][0][int(x["tokenN_in_sent"])] - last_mean) / last_std) - 
                ((surprisal[first_layer][str(x["sent_id"])][0][int(x["tokenN_in_sent"])] - first_mean) / first_std),
    axis=1
)

mean_surprisal = df_rt["interest"].mean()

df_rt.loc[:, "interest_prev_1"] = [mean_surprisal] + list(df_rt["interest"])[:-1]
df_rt.loc[:, "interest_prev_1"] = df_rt.apply(
    lambda x: x["interest_prev_1"] if x["tokenN_in_sent"] > 0 else mean_surprisal,
    axis=1
)

df_rt.loc[:, "interest_prev_2"] = [mean_surprisal, mean_surprisal] + list(df_rt["interest"])[:-2]
df_rt.loc[:, "interest_prev_2"] = df_rt.apply(
    lambda x: x["interest_prev_2"] if x["tokenN_in_sent"] > 1 else mean_surprisal,
    axis=1
)

target_df = df_rt.copy()
filler_df = target_df[target_df["CONSTRUCTION"].isin(["FILLER1", "FILLER2"])]
sap_df = target_df[~target_df["CONSTRUCTION"].isin(["FILLER1", "FILLER2"])]
sap_df["in_roi"] = sap_df["ROI"].apply(lambda x: True if (x >= -2 and x <= 2) else False)
sap_df_in_roi = sap_df[sap_df["in_roi"]].copy()

formula = (
    "time ~ interest + interest_prev_1 + interest_prev_2 + length + length_prev_1 + length_prev_2 + log_gmean_freq + log_gmean_freq_prev_1 + log_gmean_freq_prev_2"
)
formula_base_line = (
    "time ~ length + log_gmean_freq + length_prev_1 + log_gmean_freq_prev_1 + length_prev_2 + log_gmean_freq_prev_2"
)

def calculate_lr_test(res_full, res_base):
    """Calculate Likelihood Ratio Test statistic and p-value"""
    # LR = 2 * (LL_full - LL_base)
    ll_diff = res_full.llf - res_base.llf
    lr_stat = 2 * ll_diff
    
    # Degrees of freedom = number of parameters added
    df = res_base.df_resid - res_full.df_resid
    
    # p-value from chi-square distribution
    p_val = 1 - stats.chi2.cdf(lr_stat, df) if df > 0 else np.nan
    
    return lr_stat, p_val

# Calculate delta_ll for filler data
if len(filler_df) > 0:
    y_filler, X_filler = dmatrices(formula, data=filler_df, return_type='dataframe')
    res_filler = sm.OLS(y_filler, X_filler).fit()
    
    y_filler_base, X_filler_base = dmatrices(formula_base_line, data=filler_df, return_type='dataframe')
    res_filler_base = sm.OLS(y_filler_base, X_filler_base).fit()
    
    ll_filler = res_filler.llf
    ll_filler_base = res_filler_base.llf
    delta_ll_filler = ll_filler - ll_filler_base
    
    lr_stat_filler, lr_p_val_filler = calculate_lr_test(res_filler, res_filler_base)
    
    results.append({
        "layer_diff": f"{first_layer}_{last_layer}", 
        "Type": "FILLER", 
        "model": MODEL,
        "ambiguity": "N/A",
        "in_roi": False,
        "loglikelihood": ll_filler,
        "delta_loglikelihood": delta_ll_filler,
        "lr_statistic": lr_stat_filler,
        "lr_pvalue": lr_p_val_filler
    })

# Define type pairs with their ambiguity status
type_pairs = [
    ("AGREE_UNG", "Agreement", "ambiguous"),
    ("AGREE", "Agreement", "unambiguous"),
    ("AttachHigh", "Attachment", "ambiguous"),
    ("AttachLow", "Attachment", "unambiguous"),
    ("MVRR_AMB", "MVR", "ambiguous"),
    ("MVRR_UAMB", "MVR", "unambiguous"),
    ("NPS_AMB", "NPS", "ambiguous"),
    ("NPS_UAMB", "NPS", "unambiguous"),
    ("NPZ_AMB", "NPZ", "ambiguous"),
    ("NPZ_UAMB", "NPZ", "unambiguous"),
    ("RC_Obj", "RC", "ambiguous"),
    ("RC_Subj", "RC", "unambiguous"),
]

# Calculate delta_ll for each type
for type_name, phenomenon, ambiguity in type_pairs:
    
    # Get full type data (all ROI positions)
    type_df_full = sap_df[sap_df["Type"] == type_name]
    
    if len(type_df_full) > 0:
        # Train model on full type data
        y_type_full, X_type_full = dmatrices(formula, data=type_df_full, return_type='dataframe')
        res_type_full = sm.OLS(y_type_full, X_type_full).fit()
        
        y_type_full_base, X_type_full_base = dmatrices(formula_base_line, data=type_df_full, return_type='dataframe')
        res_type_full_base = sm.OLS(y_type_full_base, X_type_full_base).fit()
        
        ll_type_full = res_type_full.llf
        ll_type_full_base = res_type_full_base.llf
        delta_ll_type_full = ll_type_full - ll_type_full_base
        
        lr_stat_full, lr_p_val_full = calculate_lr_test(res_type_full, res_type_full_base)
        
        results.append({
            "layer_diff": f"{first_layer}_{last_layer}", 
            "Type": phenomenon, 
            "model": MODEL,
            "ambiguity": ambiguity,
            "in_roi": False,
            "loglikelihood": ll_type_full,
            "delta_loglikelihood": delta_ll_type_full,
            "lr_statistic": lr_stat_full,
            "lr_pvalue": lr_p_val_full
        })
    
    # Calculate for after ROI (ROI > 1) for all types
    type_df_in_roi = sap_df_in_roi[sap_df_in_roi["Type"] == type_name]
    
    if len(type_df_in_roi) > 0:
        # Train model on data after ROI
        y_type_in, X_type_in = dmatrices(formula, data=type_df_in_roi, return_type='dataframe')
        res_type_in = sm.OLS(y_type_in, X_type_in).fit()
        
        y_type_in_base, X_type_in_base = dmatrices(formula_base_line, data=type_df_in_roi, return_type='dataframe')
        res_type_in_base = sm.OLS(y_type_in_base, X_type_in_base).fit()
        
        ll_type_in = res_type_in.llf
        ll_type_in_base = res_type_in_base.llf
        delta_ll_type_in = ll_type_in - ll_type_in_base
        
        lr_stat_in, lr_p_val_in = calculate_lr_test(res_type_in, res_type_in_base)
        
        results.append({
            "layer_diff": f"{first_layer}_{last_layer}", 
            "Type": phenomenon, 
            "model": MODEL,
            "ambiguity": ambiguity,
            "in_roi": True,
            "loglikelihood": ll_type_in,
            "delta_loglikelihood": delta_ll_type_in,
            "lr_statistic": lr_stat_in,
            "lr_pvalue": lr_p_val_in
        })

# =============== Phenomenon-level modeling ===============
# Define phenomena with their constituent types
phenomena_types = {
    "Agreement": ["AGREE_UNG", "AGREE"],
    "Attachment": ["AttachHigh", "AttachLow"],
    "MVR": ["MVRR_AMB", "MVRR_UAMB"],
    "NPS": ["NPS_AMB", "NPS_UAMB"],
    "NPZ": ["NPZ_AMB", "NPZ_UAMB"],
    "RC": ["RC_Obj", "RC_Subj"],
}

# Model each phenomenon with all its constituent types combined
for phenomenon, type_list in phenomena_types.items():
    # Full dataset for this phenomenon
    phenom_df_full = sap_df[sap_df["Type"].isin(type_list)]
    
    if len(phenom_df_full) > 0:
        y_phenom_full, X_phenom_full = dmatrices(formula, data=phenom_df_full, return_type='dataframe')
        res_phenom_full = sm.OLS(y_phenom_full, X_phenom_full).fit()
        
        y_phenom_full_base, X_phenom_full_base = dmatrices(formula_base_line, data=phenom_df_full, return_type='dataframe')
        res_phenom_full_base = sm.OLS(y_phenom_full_base, X_phenom_full_base).fit()
        
        ll_phenom_full = res_phenom_full.llf
        ll_phenom_full_base = res_phenom_full_base.llf
        delta_ll_phenom_full = ll_phenom_full - ll_phenom_full_base
        
        lr_stat_phenom_full, lr_p_val_phenom_full = calculate_lr_test(res_phenom_full, res_phenom_full_base)
        
        results.append({
            "layer_diff": f"{first_layer}_{last_layer}", 
            "Type": f"{phenomenon}_combined",
            "model": MODEL,
            "ambiguity": "combined",
            "in_roi": False,
            "loglikelihood": ll_phenom_full,
            "delta_loglikelihood": delta_ll_phenom_full,
            "lr_statistic": lr_stat_phenom_full,
            "lr_pvalue": lr_p_val_phenom_full
        })
    
    # In ROI data for this phenomenon
    phenom_df_in_roi = sap_df_in_roi[sap_df_in_roi["Type"].isin(type_list)]
    
    if len(phenom_df_in_roi) > 0:
        y_phenom_in, X_phenom_in = dmatrices(formula, data=phenom_df_in_roi, return_type='dataframe')
        res_phenom_in = sm.OLS(y_phenom_in, X_phenom_in).fit()
        
        y_phenom_in_base, X_phenom_in_base = dmatrices(formula_base_line, data=phenom_df_in_roi, return_type='dataframe')
        res_phenom_in_base = sm.OLS(y_phenom_in_base, X_phenom_in_base).fit()
        
        ll_phenom_in = res_phenom_in.llf
        ll_phenom_in_base = res_phenom_in_base.llf
        delta_ll_phenom_in = ll_phenom_in - ll_phenom_in_base
        
        lr_stat_phenom_in, lr_p_val_phenom_in = calculate_lr_test(res_phenom_in, res_phenom_in_base)
        
        results.append({
            "layer_diff": f"{first_layer}_{last_layer}", 
            "Type": f"{phenomenon}_combined",
            "model": MODEL,
            "ambiguity": "combined",
            "in_roi": True,
            "loglikelihood": ll_phenom_in,
            "delta_loglikelihood": delta_ll_phenom_in,
            "lr_statistic": lr_stat_phenom_in,
            "lr_pvalue": lr_p_val_phenom_in
        })
    

results_df = pd.DataFrame(results)
results_df.to_csv(f'results/{METHOD}/SAP_SPR/{MODEL}/ppp_surprisal_update.csv', index=False)
print(f"Results saved to results/{METHOD}/SAP_SPR/{MODEL}/ppp_surprisal_update.csv")
