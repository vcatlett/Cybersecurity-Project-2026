import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DATA_PATH_S = "/home/vcatlett/Code/Cybersecurity-Project-2026/src/texas_rowhammer/results/blacksmith/adj/"
IMG_SAVE_PATH = "/home/vcatlett/Code/Cybersecurity-Project-2026/src/texas_rowhammer/results/img/"

# Matplotlib formatting
plt.rcParams.update({
    'font.size': 18,
    'axes.labelsize': 20,
    'axes.titlesize': 24,
    'figure.titlesize': 28,
    'text.color': "k",
    'axes.labelcolor': "k",
    'xtick.color': "k",
    'ytick.color': "k",
    'axes.titlecolor': "k",
    'axes.edgecolor': "k",
    'axes.facecolor': "w",
})

# Merge CSVs
for i in range(32):
    if i == 0:
        df = pd.read_csv(f"{DATA_PATH_S}{i}.csv")
    else:
        df_i = pd.read_csv(f"{DATA_PATH_S}{i}.csv")
        df = pd.concat([df, df_i], axis=0, ignore_index=True)

deltas = df["delta"].value_counts().index.tolist()
counts = df["delta"].value_counts().tolist()

fig, ax = plt.subplots(1, figsize=(10, 5))
cax = ax

cax.bar(
    deltas, 
    counts, 
    1, 
    # label=labels[j], 
    color="k", 
    # edgecolor="w",
    bottom=0,
    )

cax.set_xlabel("Distance from Closest Attacker")
cax.set_ylabel("Counts")
cax.set_title("Distance Between Flipped Rows \nand Nearest Attacker")

plt.tight_layout()
plt.savefig(IMG_SAVE_PATH + "adjacency_hist.png")#, transparent=True)