import matplotlib.pyplot as plt 
import pandas as pd 
import numpy as np 

# Define paths
DATA_PATH = "/home/vcatlett/Code/Cybersecurity-Project-2026/src/texas_rowhammer/results/blacksmith/hits_blacksmith.csv"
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

def adjacent_values(vals, q1, q3):
    upper_adjacent_value = q3 + (q3 - q1) * 1.5
    upper_adjacent_value = np.clip(upper_adjacent_value, q3, vals[-1])

    lower_adjacent_value = q1 - (q3 - q1) * 1.5
    lower_adjacent_value = np.clip(lower_adjacent_value, vals[0], q1)
    return lower_adjacent_value, upper_adjacent_value

# Load the CSV
df = pd.read_csv(DATA_PATH)
n_attackers = df["nagg"].sort_values().unique()
n_flips = df["flips"]

# Get flips per attacker number
flips_mean = []
flips_iqr = []
sorted_flips = []
for ni in n_attackers:
    flips_i = n_flips[df["nagg"]==ni]
    iqr = np.percentile(flips_i, [25, 50, 75])
    flips_mean.append(np.mean(flips_i))
    flips_iqr.append(iqr)
    sorted_flips.append(flips_i.values)

# Plot the Figure
fig, ax = plt.subplots(1, figsize=(10, 5))
# Current subplot
cax = ax
# Labels
cax.set_xlabel("Number of Attack Rows")
cax.set_ylabel("Number of Bit Flips")
cax.set_title("Bit Flips per Number of Attack Rows")
# Violin Plots
parts = cax.violinplot(
        sorted_flips, 
        showmeans=False, 
        showmedians=False,
        showextrema=False,
        )
for pc in parts['bodies']:
    pc.set_facecolor("k")
    pc.set_edgecolor("k")
    pc.set_alpha(0.25)
# IQR and Median
med_xs = []
med_ys = []
for i in range(len(n_attackers)):
    med_xs.append(i+1)
    med_ys.append(flips_iqr[i][1])
    cax.plot([i+1, i+1], [flips_iqr[i][0], flips_iqr[i][2]], c="k", lw=2, label="IQR", zorder=3)
    # cax.scatter(i+1, flips_iqr[i][1], c="r", label="Median", zorder=4)
cax.plot(med_xs, med_ys, c="b", marker="o", ls="--", label="Median", zorder=5)
# Legend (removing duplicate entries)
handles, labels = cax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
cax.legend(by_label.values(), by_label.keys(), loc="upper left")
# Set correct x ticks
cax.set_xticks(range(1, len(n_attackers)+1))
cax.set_xticklabels(n_attackers)
cax.set_yscale("log")
# Save the figure
plt.tight_layout()
plt.savefig(IMG_SAVE_PATH + "blacksmith_flips.png")#, transparent=True)