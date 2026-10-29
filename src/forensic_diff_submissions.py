import pandas as pd
import numpy as np

sub_c1 = pd.read_csv("outputs/submission_C1_0.67251.csv")
sub_d1 = pd.read_csv("outputs/submission_D1_0.67993.csv")
sub_v3 = pd.read_csv("submission.csv")

print("=== CROSSTAB D1_v2 (0.67993, rows) vs D1_DualSpace_v3 (0.64067, cols) ===")
print(pd.crosstab(sub_d1["label"], sub_v3["label"], rownames=["D1_0.67993"], colnames=["v3_0.64067"]))

diff_mask = sub_d1["label"] != sub_v3["label"]
print(f"\nTotal changed clips: {diff_mask.sum()} / {len(sub_d1)}")
df_diff = pd.DataFrame({
    "file_id": sub_d1.loc[diff_mask, "file_id"],
    "C1_0.67251": sub_c1.loc[diff_mask, "label"],
    "D1_0.67993": sub_d1.loc[diff_mask, "label"],
    "v3_0.64067": sub_v3.loc[diff_mask, "label"],
})
print("\nBreakdown of transitions (D1_0.67993 -> v3_0.64067):")
print(df_diff.groupby(["C1_0.67251", "D1_0.67993", "v3_0.64067"]).size())
