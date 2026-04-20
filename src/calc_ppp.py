import json
import argparse
import pandas as pd
import statsmodels.api as sm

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

results = []
for layer_id in surprisal.keys():
    df_rt = df.copy()

    df_rt.loc[:, "interest"] = df_rt.apply(
        lambda x: surprisal[layer_id][str(x["sent_id"])][0][int(x["tokenN_in_sent"])],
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
    sap_df["out_roi"] = sap_df["ROI"].apply(lambda x: True if (x < -2 or x > 2) else False)
    sap_df_out_roi = sap_df[sap_df["out_roi"]].copy()
    sap_df_in_roi = sap_df[sap_df["in_roi"]].copy()

    formula = (
        "time ~ interest + interest_prev_1 + interest_prev_2 + length + length_prev_1 + length_prev_2 + log_gmean_freq + log_gmean_freq_prev_1 + log_gmean_freq_prev_2"
    )
    formula_base_line = (
        "time ~ length + log_gmean_freq + length_prev_1 + log_gmean_freq_prev_1 + length_prev_2 + log_gmean_freq_prev_2"
    )

    # Calculate delta_ll for filler data
    if len(filler_df) > 0:
        y_filler, X_filler = dmatrices(formula, data=filler_df, return_type='dataframe')
        res_filler = sm.OLS(y_filler, X_filler).fit()
        
        y_filler_base, X_filler_base = dmatrices(formula_base_line, data=filler_df, return_type='dataframe')
        res_filler_base = sm.OLS(y_filler_base, X_filler_base).fit()
        
        ll_filler = res_filler.llf
        ll_filler_base = res_filler_base.llf
        delta_ll_filler = ll_filler - ll_filler_base
        
        results.append({
            "layer": int(layer_id), 
            "Type": "FILLER", 
            "model": MODEL,
            "ambiguity": "N/A",
            "roi_only": False,
            "excluded_roi": False,
            "in_roi": False,
            "out_roi": False,
            "loglikelihood": ll_filler,
            "delta_loglikelihood": delta_ll_filler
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
    
    # # Calculate delta_ll for each type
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
            
            results.append({
                "layer": int(layer_id), 
                "Type": phenomenon, 
                "model": MODEL,
                "ambiguity": ambiguity,
                "in_roi": False,
                "out_roi": False,
                "loglikelihood": ll_type_full,
                "delta_loglikelihood": delta_ll_type_full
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
            
            results.append({
                "layer": int(layer_id), 
                "Type": phenomenon, 
                "model": MODEL,
                "ambiguity": ambiguity,
                "in_roi": True,
                "out_roi": False,
                "loglikelihood": ll_type_in,
                "delta_loglikelihood": delta_ll_type_in
            })
        
        # Calculate for before ROI (ROI < 0) for all types
        type_df_out_roi = sap_df_out_roi[sap_df_out_roi["Type"] == type_name]
        
        if len(type_df_out_roi) > 0:
            # Train model on data before ROI
            y_type_out, X_type_out = dmatrices(formula, data=type_df_out_roi, return_type='dataframe')
            res_type_out = sm.OLS(y_type_out, X_type_out).fit()
            
            y_type_out_base, X_type_out_base = dmatrices(formula_base_line, data=type_df_out_roi, return_type='dataframe')
            res_type_out_base = sm.OLS(y_type_out_base, X_type_out_base).fit()
            
            ll_type_out = res_type_out.llf
            ll_type_out_base = res_type_out_base.llf
            delta_ll_type_out = ll_type_out - ll_type_out_base
            
            results.append({
                "layer": int(layer_id), 
                "Type": phenomenon, 
                "model": MODEL,
                "ambiguity": ambiguity,
                "in_roi": False,
                "out_roi": True,
                "loglikelihood": ll_type_out,
                "delta_loglikelihood": delta_ll_type_out
            })

    # Calculate combined rows at phenomenon level (all constituent types together)
    phenomena_types = {
        "Agreement": ["AGREE_UNG", "AGREE"],
        "Attachment": ["AttachHigh", "AttachLow"],
        "MVR": ["MVRR_AMB", "MVRR_UAMB"],
        "NPS": ["NPS_AMB", "NPS_UAMB"],
        "NPZ": ["NPZ_AMB", "NPZ_UAMB"],
        "RC": ["RC_Obj", "RC_Subj"],
    }

    for phenomenon, type_list in phenomena_types.items():
        # Full ROI positions
        phenom_df_full = sap_df[sap_df["Type"].isin(type_list)]
        if len(phenom_df_full) > 0:
            y_phenom_full, X_phenom_full = dmatrices(formula, data=phenom_df_full, return_type='dataframe')
            res_phenom_full = sm.OLS(y_phenom_full, X_phenom_full).fit()

            y_phenom_full_base, X_phenom_full_base = dmatrices(formula_base_line, data=phenom_df_full, return_type='dataframe')
            res_phenom_full_base = sm.OLS(y_phenom_full_base, X_phenom_full_base).fit()

            ll_phenom_full = res_phenom_full.llf
            ll_phenom_full_base = res_phenom_full_base.llf
            delta_ll_phenom_full = ll_phenom_full - ll_phenom_full_base

            results.append({
                "layer": int(layer_id),
                "Type": f"{phenomenon}_combined",
                "model": MODEL,
                "ambiguity": "combined",
                "in_roi": False,
                "out_roi": False,
                "loglikelihood": ll_phenom_full,
                "delta_loglikelihood": delta_ll_phenom_full
            })

        # In-ROI positions only
        phenom_df_in_roi = sap_df_in_roi[sap_df_in_roi["Type"].isin(type_list)]
        if len(phenom_df_in_roi) > 0:
            y_phenom_in, X_phenom_in = dmatrices(formula, data=phenom_df_in_roi, return_type='dataframe')
            res_phenom_in = sm.OLS(y_phenom_in, X_phenom_in).fit()

            y_phenom_in_base, X_phenom_in_base = dmatrices(formula_base_line, data=phenom_df_in_roi, return_type='dataframe')
            res_phenom_in_base = sm.OLS(y_phenom_in_base, X_phenom_in_base).fit()

            ll_phenom_in = res_phenom_in.llf
            ll_phenom_in_base = res_phenom_in_base.llf
            delta_ll_phenom_in = ll_phenom_in - ll_phenom_in_base

            results.append({
                "layer": int(layer_id),
                "Type": f"{phenomenon}_combined",
                "model": MODEL,
                "ambiguity": "combined",
                "in_roi": True,
                "out_roi": False,
                "loglikelihood": ll_phenom_in,
                "delta_loglikelihood": delta_ll_phenom_in
            })

        # Out-of-ROI positions only
        phenom_df_out_roi = sap_df_out_roi[sap_df_out_roi["Type"].isin(type_list)]
        if len(phenom_df_out_roi) > 0:
            y_phenom_out, X_phenom_out = dmatrices(formula, data=phenom_df_out_roi, return_type='dataframe')
            res_phenom_out = sm.OLS(y_phenom_out, X_phenom_out).fit()

            y_phenom_out_base, X_phenom_out_base = dmatrices(formula_base_line, data=phenom_df_out_roi, return_type='dataframe')
            res_phenom_out_base = sm.OLS(y_phenom_out_base, X_phenom_out_base).fit()

            ll_phenom_out = res_phenom_out.llf
            ll_phenom_out_base = res_phenom_out_base.llf
            delta_ll_phenom_out = ll_phenom_out - ll_phenom_out_base

            results.append({
                "layer": int(layer_id),
                "Type": f"{phenomenon}_combined",
                "model": MODEL,
                "ambiguity": "combined",
                "in_roi": False,
                "out_roi": True,
                "loglikelihood": ll_phenom_out,
                "delta_loglikelihood": delta_ll_phenom_out
            })

results_df = pd.DataFrame(results)
results_df.to_csv(f'results/{METHOD}/SAP_SPR/{MODEL}/ppp.csv', index=False)
