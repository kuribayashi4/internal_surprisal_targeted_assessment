import json
import argparse
import pandas as pd
import statsmodels.api as sm
import numpy as np
from scipy.stats import pearsonr

from patsy import dmatrices

parser = argparse.ArgumentParser()
parser.add_argument("-m", "--model", type=str, default="gpt2", help="Model to use for analysis")
parser.add_argument("-l", "--lens", type=str, default="logit-lens", help="Lens to use for analysis")
parser.add_argument("--recompute", action="store_true", help="Recompute models even if they exist")
parser.add_argument("--roi", type=str, default='01')
args = parser.parse_args()  


df = pd.read_csv('data/SAP_SPR/all.txt.averaged_rt.annotation')

MODEL = args.model
METHOD = args.lens
ROI = [int(c) for c in args.roi]

print(MODEL, METHOD, ROI)
for CORRECTION in ["corrected_"]:
    surprisal = json.load(open(f'results/{METHOD}/SAP_SPR/{MODEL}/{CORRECTION}surprisal.json'))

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
        lambda x: ((surprisal[last_layer][str(x["sent_id"])][0][int(x["tokenN_in_sent"])] - last_mean) / last_std) 
        - ((surprisal[first_layer][str(x["sent_id"])][0][int(x["tokenN_in_sent"])] - first_mean) / first_std) ,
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
    roi_df = sap_df[sap_df["ROI"].isin(ROI)].copy()

    print(filler_df["interest"].describe())
    print(roi_df["interest"].describe())

    formula = (
        "time ~ interest + interest_prev_1 + interest_prev_2 + length + length_prev_1 + length_prev_2 + log_gmean_freq + log_gmean_freq_prev_1 + log_gmean_freq_prev_2"
    )

    y, X = dmatrices(formula, data=filler_df, return_type='dataframe')
    res = sm.OLS(y, X).fit()
    print(res.summary())

    y2, X2 = dmatrices(formula, data=roi_df, return_type='dataframe')
    roi_df.loc[:, "rt_pred"] = res.predict(X2)
    roi_df.loc[:, "diff"] = roi_df["time"] - roi_df["rt_pred"]

    def calculate_correlation(roi_df, type_pair):
        type1, type2 = type_pair
        
        type1_data = roi_df[roi_df["Type"] == type1].groupby("item")[["time", "rt_pred"]].mean()
        type2_data = roi_df[roi_df["Type"] == type2].groupby("item")[["time", "rt_pred"]].mean()
        
        common_items = type1_data.index.intersection(type2_data.index)
        
        if len(common_items) < 3:
            return None, None
        
        type1_data = type1_data.loc[common_items]
        type2_data = type2_data.loc[common_items]
        
        time_diff = type1_data["time"].values - type2_data["time"].values
        pred_diff = type1_data["rt_pred"].values - type2_data["rt_pred"].values
        
        if len(time_diff) > 2:
            corr, p_val = pearsonr(time_diff, pred_diff)
            return corr, p_val
        return None, None

    pivot_df = roi_df[roi_df["Type"].isin(["AGREE_UNG", "AGREE"])].groupby(["item", "Type"])["rt_pred"].mean().unstack()
    diff = pivot_df["AGREE_UNG"] - pivot_df["AGREE"]
    acc = sum(diff > 0)/len(diff)
    agree_ung_rt = roi_df[roi_df["Type"] == "AGREE_UNG"]["rt_pred"].mean()
    agree_rt = roi_df[roi_df["Type"] == "AGREE"]["rt_pred"].mean()
    agree_ung_residual = roi_df[roi_df["Type"] == "AGREE_UNG"]["diff"].mean()
    agree_residual = roi_df[roi_df["Type"] == "AGREE"]["diff"].mean()
    corr, p_val = calculate_correlation(roi_df, ("AGREE_UNG", "AGREE"))
    results.append({
        "layer_diff": f"{first_layer}_{last_layer}", "Type": "Agreement", "model": MODEL,
        "ambiguous_rt": agree_ung_rt,
        "disambiguating_rt": agree_rt,
        "ambiguous_residual": agree_ung_residual,
        "disambiguating_residual": agree_residual,
        "effect_size": agree_ung_rt - agree_rt,
        "accuracy": acc,
        "time_pred_correlation": corr,
        "correlation_pval": p_val,
    })

    pivot_df = roi_df[roi_df["Type"].isin(["AttachHigh", "AttachLow"])].groupby(["item", "Type"])["rt_pred"].mean().unstack()
    diff = pivot_df["AttachHigh"] - pivot_df["AttachLow"]
    acc = sum(diff > 0)/len(diff)
    attach_high_rt = roi_df[roi_df["Type"] == "AttachHigh"]["rt_pred"].mean()
    attach_low_rt = roi_df[roi_df["Type"] == "AttachLow"]["rt_pred"].mean()
    attach_high_residual = roi_df[roi_df["Type"] == "AttachHigh"]["diff"].mean()
    attach_low_residual = roi_df[roi_df["Type"] == "AttachLow"]["diff"].mean()
    corr, p_val = calculate_correlation(roi_df, ("AttachHigh", "AttachLow"))
    results.append({
        "layer_diff": f"{first_layer}_{last_layer}", "Type": "Attachment", "model": MODEL,
        "ambiguous_rt": attach_high_rt,
        "disambiguating_rt": attach_low_rt,
        "ambiguous_residual": attach_high_residual,
        "disambiguating_residual": attach_low_residual,
        "effect_size": attach_high_rt - attach_low_rt,
        "accuracy": acc,
        "time_pred_correlation": corr,
        "correlation_pval": p_val,
    })

    pivot_df = roi_df[roi_df["Type"].isin(["MVRR_AMB", "MVRR_UAMB"])].groupby(["item", "Type"])["rt_pred"].mean().unstack()
    diff = pivot_df["MVRR_AMB"] - pivot_df["MVRR_UAMB"]
    acc = sum(diff > 0)/len(diff)
    mvrr_amb_rt = roi_df[roi_df["Type"] == "MVRR_AMB"]["rt_pred"].mean()
    mvrr_uamb_rt = roi_df[roi_df["Type"] == "MVRR_UAMB"]["rt_pred"].mean()
    mvrr_amb_residual = roi_df[roi_df["Type"] == "MVRR_AMB"]["diff"].mean()
    mvrr_uamb_residual = roi_df[roi_df["Type"] == "MVRR_UAMB"]["diff"].mean()
    corr, p_val = calculate_correlation(roi_df, ("MVRR_AMB", "MVRR_UAMB"))
    results.append({
        "layer_diff": f"{first_layer}_{last_layer}", "Type": "MVR", "model": MODEL,
        "ambiguous_rt": mvrr_amb_rt,
        "disambiguating_rt": mvrr_uamb_rt,
        "ambiguous_residual": mvrr_amb_residual,
        "disambiguating_residual": mvrr_uamb_residual,
        "effect_size": mvrr_amb_rt - mvrr_uamb_rt,
        "accuracy": acc,
        "time_pred_correlation": corr,
        "correlation_pval": p_val,
    })

    pivot_df = roi_df[roi_df["Type"].isin(["NPS_AMB", "NPS_UAMB"])].groupby(["item", "Type"])["rt_pred"].mean().unstack()
    diff = pivot_df["NPS_AMB"] - pivot_df["NPS_UAMB"]
    acc = sum(diff > 0)/len(diff)
    nps_amb_rt = roi_df[roi_df["Type"] == "NPS_AMB"]["rt_pred"].mean()
    nps_uamb_rt = roi_df[roi_df["Type"] == "NPS_UAMB"]["rt_pred"].mean()
    nps_amb_residual = roi_df[roi_df["Type"] == "NPS_AMB"]["diff"].mean()
    nps_uamb_residual = roi_df[roi_df["Type"] == "NPS_UAMB"]["diff"].mean()
    corr, p_val = calculate_correlation(roi_df, ("NPS_AMB", "NPS_UAMB"))
    results.append({
        "layer_diff": f"{first_layer}_{last_layer}", "Type": "NPS", "model": MODEL,
        "ambiguous_rt": nps_amb_rt,
        "disambiguating_rt": nps_uamb_rt,
        "ambiguous_residual": nps_amb_residual,
        "disambiguating_residual": nps_uamb_residual,
        "effect_size": nps_amb_rt - nps_uamb_rt,
        "accuracy": acc,
        "time_pred_correlation": corr,
        "correlation_pval": p_val,
    })

    pivot_df = roi_df[roi_df["Type"].isin(["NPZ_AMB", "NPZ_UAMB"])].groupby(["item", "Type"])["rt_pred"].mean().unstack()
    diff = pivot_df["NPZ_AMB"] - pivot_df["NPZ_UAMB"]
    acc = sum(diff > 0)/len(diff)
    npz_amb_rt = roi_df[roi_df["Type"] == "NPZ_AMB"]["rt_pred"].mean()
    npz_uamb_rt = roi_df[roi_df["Type"] == "NPZ_UAMB"]["rt_pred"].mean()
    npz_amb_residual = roi_df[roi_df["Type"] == "NPZ_AMB"]["diff"].mean()
    npz_uamb_residual = roi_df[roi_df["Type"] == "NPZ_UAMB"]["diff"].mean()
    corr, p_val = calculate_correlation(roi_df, ("NPZ_AMB", "NPZ_UAMB"))
    results.append({
        "layer_diff": f"{first_layer}_{last_layer}", "Type": "NPZ", "model": MODEL,
        "ambiguous_rt": npz_amb_rt,
        "disambiguating_rt": npz_uamb_rt,
        "ambiguous_residual": npz_amb_residual,
        "disambiguating_residual": npz_uamb_residual,
        "effect_size": npz_amb_rt - npz_uamb_rt,
        "accuracy": acc,
        "time_pred_correlation": corr,
        "correlation_pval": p_val,
    })

    pivot_df = roi_df[roi_df["Type"].isin(["RC_Obj", "RC_Subj"])].groupby(["item", "Type"])["rt_pred"].mean().unstack()
    diff = pivot_df["RC_Obj"] - pivot_df["RC_Subj"]
    acc = sum(diff > 0)/len(diff)
    rc_obj_rt = roi_df[roi_df["Type"] == "RC_Obj"]["rt_pred"].mean()
    rc_subj_rt = roi_df[roi_df["Type"] == "RC_Subj"]["rt_pred"].mean()
    rc_obj_residual = roi_df[roi_df["Type"] == "RC_Obj"]["diff"].mean()
    rc_subj_residual = roi_df[roi_df["Type"] == "RC_Subj"]["diff"].mean()
    corr, p_val = calculate_correlation(roi_df, ("RC_Obj", "RC_Subj"))
    results.append({
        "layer_diff": f"{first_layer}_{last_layer}", "Type": "RC", "model": MODEL,
        "ambiguous_rt": rc_obj_rt,
        "disambiguating_rt": rc_subj_rt,
        "ambiguous_residual": rc_obj_residual,
        "disambiguating_residual": rc_subj_residual,
        "effect_size": rc_obj_rt - rc_subj_rt,
        "accuracy": acc,
        "time_pred_correlation": corr,
        "correlation_pval": p_val,
    })

    pivot_df = roi_df[roi_df["Type"].isin(["AGREE_UNG", "AGREE"])].groupby(["item", "Type"])["time"].mean().unstack()
    diff = pivot_df["AGREE_UNG"] - pivot_df["AGREE"]
    acc = sum(diff > 0)/len(diff)
    agree_ung_time = roi_df[roi_df["Type"] == "AGREE_UNG"]["time"].mean()
    agree_time = roi_df[roi_df["Type"] == "AGREE"]["time"].mean()
    results.append({
        "layer_diff": f"{first_layer}_{last_layer}", "Type": "Agreement", "model": "human",
        "ambiguous_rt": agree_ung_time,
        "disambiguating_rt": agree_time,
        "effect_size": agree_ung_time - agree_time,
        "accuracy": acc
    })

    pivot_df = roi_df[roi_df["Type"].isin(["AttachHigh", "AttachLow"])].groupby(["item", "Type"])["time"].mean().unstack()
    diff = pivot_df["AttachHigh"] - pivot_df["AttachLow"]
    acc = sum(diff > 0)/len(diff)
    attach_high_time = roi_df[roi_df["Type"] == "AttachHigh"]["time"].mean()
    attach_low_time = roi_df[roi_df["Type"] == "AttachLow"]["time"].mean()
    results.append({
        "layer_diff": f"{first_layer}_{last_layer}", "Type": "Attachment", "model": "human",
        "ambiguous_rt": attach_high_time,
        "disambiguating_rt": attach_low_time,
        "effect_size": attach_high_time - attach_low_time,
        "accuracy": acc
    })

    pivot_df = roi_df[roi_df["Type"].isin(["MVRR_AMB", "MVRR_UAMB"])].groupby(["item", "Type"])["time"].mean().unstack()
    diff = pivot_df["MVRR_AMB"] - pivot_df["MVRR_UAMB"]
    acc = sum(diff > 0)/len(diff)
    mvrr_amb_time = roi_df[roi_df["Type"] == "MVRR_AMB"]["time"].mean()
    mvrr_uamb_time = roi_df[roi_df["Type"] == "MVRR_UAMB"]["time"].mean()
    results.append({
        "layer_diff": f"{first_layer}_{last_layer}", "Type": "MVR", "model": "human",
        "ambiguous_rt": mvrr_amb_time,
        "disambiguating_rt": mvrr_uamb_time,
        "effect_size": mvrr_amb_time - mvrr_uamb_time,
        "accuracy": acc
    })

    pivot_df = roi_df[roi_df["Type"].isin(["NPS_AMB", "NPS_UAMB"])].groupby(["item", "Type"])["time"].mean().unstack()
    diff = pivot_df["NPS_AMB"] - pivot_df["NPS_UAMB"]
    acc = sum(diff > 0)/len(diff)
    nps_amb_time = roi_df[roi_df["Type"] == "NPS_AMB"]["time"].mean()
    nps_uamb_time = roi_df[roi_df["Type"] == "NPS_UAMB"]["time"].mean()
    results.append({
        "layer_diff": f"{first_layer}_{last_layer}", "Type": "NPS", "model": "human",
        "ambiguous_rt": nps_amb_time,
        "disambiguating_rt": nps_uamb_time,
        "effect_size": nps_amb_time - nps_uamb_time,
        "accuracy": acc
    })

    pivot_df = roi_df[roi_df["Type"].isin(["NPZ_AMB", "NPZ_UAMB"])].groupby(["item", "Type"])["time"].mean().unstack()
    diff = pivot_df["NPZ_AMB"] - pivot_df["NPZ_UAMB"]
    acc = sum(diff > 0)/len(diff)
    npz_amb_time = roi_df[roi_df["Type"] == "NPZ_AMB"]["time"].mean()
    npz_uamb_time = roi_df[roi_df["Type"] == "NPZ_UAMB"]["time"].mean()
    results.append({
        "layer_diff": f"{first_layer}_{last_layer}", "Type": "NPZ", "model": "human",
        "ambiguous_rt": npz_amb_time,
        "disambiguating_rt": npz_uamb_time,
        "effect_size": npz_amb_time - npz_uamb_time,
        "accuracy": acc
    })

    pivot_df = roi_df[roi_df["Type"].isin(["RC_Obj", "RC_Subj"])].groupby(["item", "Type"])["time"].mean().unstack()
    diff = pivot_df["RC_Obj"] - pivot_df["RC_Subj"]
    acc = sum(diff > 0)/len(diff)
    rc_obj_time = roi_df[roi_df["Type"] == "RC_Obj"]["time"].mean()
    rc_subj_time = roi_df[roi_df["Type"] == "RC_Subj"]["time"].mean()
    results.append({
        "layer_diff": f"{first_layer}_{last_layer}", "Type": "RC", "model": "human",
        "ambiguous_rt": rc_obj_time,
        "disambiguating_rt": rc_subj_time,
        "effect_size": rc_obj_time - rc_subj_time,
        "accuracy": acc
    })

    ROI_STR = "_".join([str(r) for r in ROI])
    results_df = pd.DataFrame(results)
    results_df.to_csv(f'results/{METHOD}/SAP_SPR/{MODEL}/effect_surprisal_update.csv', index=False)
    print(f"Results saved to results/{METHOD}/SAP_SPR/{MODEL}/effect_surprisal_update.csv")
