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
parser.add_argument("--divergence", choices=["kl", "js"], default="kl", help="Divergence measure to use")
parser.add_argument("--aggregation", choices=["first", "sum"], default="sum", help="Aggregation method for subword scores")
args = parser.parse_args()  


df = pd.read_csv('data/SAP_SPR/all.txt.averaged_rt.annotation')

MODEL = args.model
METHOD = args.lens
DIVERGENCE = args.divergence
AGGREGATION = "_sum" if args.aggregation == "sum" else ""

print(MODEL, METHOD)
surprisal = json.load(open(f'results/{METHOD}/SAP_SPR/{MODEL}/corrected_surprisal.json'))
divergence = json.load(open(f'results/{METHOD}/SAP_SPR/{MODEL}/{DIVERGENCE}_divergence{AGGREGATION}.json'))

# Get layer IDs and sort them
layer_ids = sorted([int(lid) for lid in surprisal.keys()])
last_layer = str(layer_ids[-1])

results = []

df_rt = df.copy()

# Collect surprisal/js values for normalization
first_layer_surprisals = []
js_values = []

# JS divergence predictor
df_rt.loc[:, "interest"] = df_rt.apply(
    lambda x: divergence[str(x["sent_id"])][0][int(x["tokenN_in_sent"])],
    axis=1
)

# Surprisal baseline predictor
df_rt.loc[:, "surprisal"] = df_rt.apply(
    lambda x: surprisal[last_layer][str(x["sent_id"])][0][int(x["tokenN_in_sent"])],
    axis=1
)

mean_surprisal = df_rt["interest"].mean()
mean_surprisal_last_only = df_rt["surprisal"].mean()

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

# Same for last_only version
df_rt.loc[:, "surprisal_prev_1"] = [mean_surprisal_last_only] + list(df_rt["surprisal"])[:-1]
df_rt.loc[:, "surprisal_prev_1"] = df_rt.apply(
    lambda x: x["surprisal_prev_1"] if x["tokenN_in_sent"] > 0 else mean_surprisal_last_only,
    axis=1
)

df_rt.loc[:, "surprisal_prev_2"] = [mean_surprisal_last_only, mean_surprisal_last_only] + list(df_rt["surprisal"])[:-2]
df_rt.loc[:, "surprisal_prev_2"] = df_rt.apply(
    lambda x: x["surprisal_prev_2"] if x["tokenN_in_sent"] > 1 else mean_surprisal_last_only,
    axis=1
)

target_df = df_rt.copy()
filler_df = target_df[target_df["CONSTRUCTION"].isin(["FILLER1", "FILLER2"])]
sap_df = target_df[~target_df["CONSTRUCTION"].isin(["FILLER1", "FILLER2"])]
sap_df["in_roi"] = sap_df["ROI"].apply(lambda x: True if (x >= -2 and x <= 2) else False)
sap_df_in_roi = sap_df[sap_df["in_roi"]].copy()

# Full model: surprisal baseline + JS divergence
formula = (
    "time ~ interest + interest_prev_1 + interest_prev_2 + surprisal + surprisal_prev_1 + surprisal_prev_2 + length + length_prev_1 + length_prev_2 + log_gmean_freq + log_gmean_freq_prev_1 + log_gmean_freq_prev_2"
)

# Baseline model: surprisal only
formula_last_only = (
    "time ~ length + length_prev_1 + length_prev_2 + log_gmean_freq + log_gmean_freq_prev_1 + log_gmean_freq_prev_2"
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
    print(res_filler.summary())
    ll_filler = res_filler.llf
    
    
    # Calculate for last_only version
    y_filler_last_only, X_filler_last_only = dmatrices(formula_last_only, data=filler_df, return_type='dataframe')
    res_filler_last_only = sm.OLS(y_filler_last_only, X_filler_last_only).fit()
    
    ll_filler_last_only = res_filler_last_only.llf
    delta_ll = ll_filler - ll_filler_last_only

    lr_stat, lr_p_val = calculate_lr_test(res_filler, res_filler_last_only)
    
    results.append({
        "Type": "FILLER", 
        "model": MODEL,
        "ambiguity": "N/A",
        "in_roi": False,
        "loglikelihood": ll_filler,
        "loglikelihood_last_only": ll_filler_last_only,
        "delta_loglikelihood": delta_ll,
        "lr_statistic": lr_stat,
        "lr_pvalue": lr_p_val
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
        # Train model on full type data (difference version)
        y_type_full, X_type_full = dmatrices(formula, data=type_df_full, return_type='dataframe')
        res_type_full = sm.OLS(y_type_full, X_type_full).fit()
        ll_type_full = res_type_full.llf
        
        # Last only version
        y_type_full_last_only, X_type_full_last_only = dmatrices(formula_last_only, data=type_df_full, return_type='dataframe')
        res_type_full_last_only = sm.OLS(y_type_full_last_only, X_type_full_last_only).fit()
        ll_type_full_last_only = res_type_full_last_only.llf

        delta_ll = ll_type_full - ll_type_full_last_only

        lr_stat, lr_p_val = calculate_lr_test(res_type_full, res_type_full_last_only)
        
        results.append({
            "Type": phenomenon, 
            "model": MODEL,
            "ambiguity": ambiguity,
            "in_roi": False,
            "out_roi": False,
            "loglikelihood": ll_type_full,
            "loglikelihood_last_only": ll_type_full_last_only,
            "delta_loglikelihood": delta_ll,
            "lr_statistic": lr_stat,
            "lr_pvalue": lr_p_val
        })
    
    # Calculate for after ROI (ROI > 1) for all types
    type_df_in_roi = sap_df_in_roi[sap_df_in_roi["Type"] == type_name]
    
    if len(type_df_in_roi) > 0:
        # Train model on data after ROI (difference version)
        y_type_in, X_type_in = dmatrices(formula, data=type_df_in_roi, return_type='dataframe')
        res_type_in = sm.OLS(y_type_in, X_type_in).fit()
        ll_type_in = res_type_in.llf
        
        # Last only version
        y_type_in_last_only, X_type_in_last_only = dmatrices(formula_last_only, data=type_df_in_roi, return_type='dataframe')
        res_type_in_last_only = sm.OLS(y_type_in_last_only, X_type_in_last_only).fit()            
        ll_type_in_last_only = res_type_in_last_only.llf

        delta_ll = ll_type_in - ll_type_in_last_only
        lr_stat_in, lr_p_val_in = calculate_lr_test(res_type_in, res_type_in_last_only)
        

        
        results.append({
            "Type": phenomenon, 
            "model": MODEL,
            "ambiguity": ambiguity,
            "in_roi": True,
            "loglikelihood": ll_type_in,
            "loglikelihood_last_only": ll_type_in_last_only,
            "delta_loglikelihood": delta_ll,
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
        ll_phenom_full = res_phenom_full.llf
        
        # Last only version
        y_phenom_full_last_only, X_phenom_full_last_only = dmatrices(formula_last_only, data=phenom_df_full, return_type='dataframe')
        res_phenom_full_last_only = sm.OLS(y_phenom_full_last_only, X_phenom_full_last_only).fit()
        ll_phenom_full_last_only = res_phenom_full_last_only.llf

        delta_ll = ll_phenom_full - ll_phenom_full_last_only
        lr_stat_phenom_full, lr_p_val_phenom_full = calculate_lr_test(res_phenom_full, res_phenom_full_last_only)
        
        results.append({
            "Type": f"{phenomenon}_combined",
            "model": MODEL,
            "ambiguity": "combined",
            "in_roi": False,
            "loglikelihood": ll_phenom_full,
            "loglikelihood_last_only": ll_phenom_full_last_only,
            "delta_loglikelihood": delta_ll,
            "lr_statistic": lr_stat_phenom_full,
            "lr_pvalue": lr_p_val_phenom_full
        })
    
    # In ROI data for this phenomenon
    phenom_df_in_roi = sap_df_in_roi[sap_df_in_roi["Type"].isin(type_list)]
    
    if len(phenom_df_in_roi) > 0:
        y_phenom_in, X_phenom_in = dmatrices(formula, data=phenom_df_in_roi, return_type='dataframe')
        res_phenom_in = sm.OLS(y_phenom_in, X_phenom_in).fit()
        ll_phenom_in = res_phenom_in.llf
        
        # Last only version
        y_phenom_in_last_only, X_phenom_in_last_only = dmatrices(formula_last_only, data=phenom_df_in_roi, return_type='dataframe')
        res_phenom_in_last_only = sm.OLS(y_phenom_in_last_only, X_phenom_in_last_only).fit()            
        ll_phenom_in_last_only = res_phenom_in_last_only.llf

        delta_ll = ll_phenom_in - ll_phenom_in_last_only
        lr_stat_phenom_in, lr_p_val_phenom_in = calculate_lr_test(res_phenom_in, res_phenom_in_last_only)

        
        results.append({
            "Type": f"{phenomenon}_combined",
            "model": MODEL,
            "ambiguity": "combined",
            "in_roi": True,
            "loglikelihood": ll_phenom_in,
            "loglikelihood_last_only": ll_phenom_in_last_only,
            "delta_loglikelihood": delta_ll,
            "lr_statistic": lr_stat_phenom_in,
            "lr_pvalue": lr_p_val_phenom_in
        })

results_df = pd.DataFrame(results)
results_df.to_csv(f'results/{METHOD}/SAP_SPR/{MODEL}/ppp_{DIVERGENCE}{AGGREGATION}_delta.csv', index=False)
print(f"Results saved to results/{METHOD}/SAP_SPR/{MODEL}/ppp_{DIVERGENCE}{AGGREGATION}_delta.csv")