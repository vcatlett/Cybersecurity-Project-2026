import matplotlib.pyplot as plt 
import pandas as pd 
import numpy as np 

# Define paths
DATA_PATH = "/home/vcatlett/Code/Cybersecurity-Project-2026/src/texas_rowhammer/admin/gguf_bitflip_out/flips.csv"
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

# Load the CSV
df = pd.read_csv(DATA_PATH)

# Load KL values
kl_inf_mask = (df["kl"] != np.inf) & (df["kl"] > 0)
kl = df["kl"][kl_inf_mask]
kl_inf = df["kl"][~kl_inf_mask]

# Sort by bit role
kl_mantissa = kl[df["role"] == "mantissa"]
kl_exponent = kl[df["role"] == "exponent"]
kl_sign = kl[df["role"] == "sign"]
kl_q = kl[df["role"] == "q"]

# Get number of infs
kl_mantissa_inf = len(kl_inf[df["role"] == "mantissa"])
kl_exponent_inf = len(kl_inf[df["role"] == "exponent"])
kl_sign_inf = len(kl_inf[df["role"] == "sign"])
kl_q_inf = len(kl_inf[df["role"] == "q"])
infs = [kl_mantissa_inf, kl_exponent_inf, kl_sign_inf, kl_q_inf]

# Bins for histogram
kl_bins = np.logspace(-15, 6, 43)
print(kl_bins)
# Get a histogram for each
kl_sign_hist, _     = np.histogram(kl_sign, bins=kl_bins)
kl_exponent_hist, _ = np.histogram(kl_exponent, bins=kl_bins)
kl_mantissa_hist, _ = np.histogram(kl_mantissa, bins=kl_bins)
kl_q_hist, _        = np.histogram(kl_q, bins=kl_bins)

# Plot the Figure
fig, ax = plt.subplots(1, figsize=(10, 6))
# Current subplot
cax = ax
# Labels
cax.set_xlabel("KL Value")
cax.set_ylabel("Counts")
cax.set_title("Stacked Histogram of KL Divergences \n for Random Sample of 15152 bits (0.0005%)")
# x values for plotting bars
x_plot = [0.5 * (kl_bins[ki+1] + kl_bins[ki]) for ki in range(len(kl_bins)-1)]
x_width = [kl_bins[ki+1] - kl_bins[ki] for ki in range(len(kl_bins)-1)]
# Add each histogram (as stacked bars)
colors = ["r", "g", "b", "k"]
hists = [kl_sign_hist, kl_exponent_hist, kl_mantissa_hist, kl_q_hist]
labels = ["Sign", "Exponent", "Mantissa", "Q"]
for i in range(len(x_plot)):
    bottom_offset = 0
    bottom_offset_inf = 0
    for j in range(len(labels)):
        cax.bar(
            x_plot[i], 
            hists[j][i], 
            x_width[i], 
            label=labels[j], 
            color=colors[j], 
            edgecolor="w",
            bottom=bottom_offset,
            )
        bottom_offset += hists[j][i]
    if i == int(len(x_plot)-1):
        for j in range(len(labels)):
            cax.bar(
                x_plot[i], 
                infs[j], 
                x_width[i], 
                label=labels[j], 
                color=colors[j], 
                edgecolor="k",
                bottom=bottom_offset_inf,
                )
            bottom_offset_inf += infs[j]
# Vertical line
cax.axvline(1, ls="--", c="k")
# Legend (removing duplicate entries)
handles, labels = cax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
cax.legend(by_label.values(), by_label.keys(), loc="upper right")
# Log scale
cax.set_xscale('log')
cax.set_yscale('log')
# Axis labels
cax.set_xticks([1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e5, 1e6])
cax_labels = [label.get_text() for label in cax.get_xticklabels()]
cax_labels[-2] = "..."
cax_labels[-1] = "∞"
cax.set_xticklabels(cax_labels)
# Save the figure
plt.tight_layout()
plt.savefig(IMG_SAVE_PATH + "KL_hist.png")#, transparent=True)