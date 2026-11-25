import pandas as pd

MIN_AB_EARLY = 10
MIN_AB_REST = 100

early_season = pd.read_csv("data/raw/2026_early_season.csv")
rest_season = pd.read_csv("data/raw/2026_rest_season.csv")

table_pull_early = early_season[["mlbID","Name","AB","H"]]
table_pull_rest = rest_season[["mlbID","Name","AB","H"]]

# print(table_pull_early.shape)
# print(table_pull_rest.shape)
#
# print(table_pull_early.mlbID.is_unique)
# print(table_pull_rest.mlbID.is_unique)

combo_table = table_pull_early.merge(table_pull_rest, how ="inner", on="mlbID", suffixes=("_early", "_rest"))

# print(combo_table.head())
# print(combo_table.shape)
#
# print(combo_table["AB_early"].describe())
# print(combo_table["AB_rest"].describe())

cutoff1 = combo_table[(combo_table["AB_early"] >= 10) & (combo_table["AB_rest"] >= 50)]
cutoff2 = combo_table[(combo_table["AB_early"] >= 10) & (combo_table["AB_rest"] >= 100)]
cutoff3 = combo_table[(combo_table["AB_early"] >= 10) & (combo_table["AB_rest"] >= 150)]
cutoff4 = combo_table[(combo_table["AB_early"] >= 20) & (combo_table["AB_rest"] >= 50)]
cutoff5 = combo_table[(combo_table["AB_early"] >= 20) & (combo_table["AB_rest"] >= 100)]
cutoff6 = combo_table[(combo_table["AB_early"] >= 20) & (combo_table["AB_rest"] >= 150)]

# print("10 and 50", len(cutoff1))
# print("10 and 100", len(cutoff2))
# print("10 and 150", len(cutoff3))
# print("20 and 50", len(cutoff4))
# print("20 and 100", len(cutoff5))
# print("20 and 150", len(cutoff6))

combo_table["Total_AB"] = combo_table["AB_early"] + combo_table["AB_rest"]
combo_table["Total_H"] = combo_table["H_early"] + combo_table["H_rest"]


# print(combo_table.head())

final_table = combo_table[(combo_table["AB_early"] >= MIN_AB_EARLY) & (combo_table["AB_rest"] >= MIN_AB_REST)]
final_table = final_table[["mlbID","Name_early","AB_early","H_early", "AB_rest","H_rest"]]
final_table = final_table.rename(columns={"Name_early" : "Name"})



final_table.to_csv("data/processed/batting_2026_model.csv", index=False)

print(final_table.head())
print(final_table.shape)