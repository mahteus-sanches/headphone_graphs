import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# All Bluetooth headphones/earbuds used across the other plots
files = {
    "Galaxy Buds2": "raw_data/Galaxy_Buds2_oratory1990.csv",
    "UGREEN HiTune Max5c": "raw_data/UGREEN_Max5c_sai.csv",
}

rew_lr_files = {
    "Moondrop Space Travel 2": (
        "raw_data/Moondrop_SpaceTravel2_ReganCipher_L.txt",
        "raw_data/Moondrop_SpaceTravel2_ReganCipher_R.txt",
    ),
    "QCY T13": (
        "raw_data/QCY_T13_ReganCipher_L.txt",
        "raw_data/QCY_T13_ReganCipher_R.txt",
    ),
}

# Which Harman target each device is scored against (over-ear vs in-ear rig)
device_target = {
    "Galaxy Buds2": "Harman in-ear target",
    "UGREEN HiTune Max5c": "Harman over-ear target",
    "Moondrop Space Travel 2": "Harman in-ear target",
    "QCY T13": "Harman in-ear target",
}

targets = {
    "Harman over-ear target": "raw_data/Harman_OverEar_Target.txt",
    "Harman in-ear target": "raw_data/Harman_InEar_Target.txt",
}

# Approximate street price ranges in Brazil (BRL), as of Aug 2026
prices_brl = {
    "Galaxy Buds2": "R$150-400",
    "UGREEN HiTune Max5c": "R$180-540",
    "Moondrop Space Travel 2": "R$150-360",
    "QCY T13": "R$130-165",
}

BANDS = {
    "Bass (20-250 Hz)": (20, 250),
    "Mid (250-4000 Hz)": (250, 4000),
    "Treble (4000-20000 Hz)": (4000, 20000),
    "Overall (20-20000 Hz)": (20, 20000),
}


def load_target(path):
    df = pd.read_csv(path, sep="\t", header=None, names=["frequency", "raw"]).dropna()
    ref = np.interp(1000, df["frequency"], df["raw"])
    df["raw"] = df["raw"] - ref
    return df


def load_rew(path):
    df = pd.read_csv(path, sep="\t", comment="*", header=None,
                      names=["frequency", "raw", "phase"])
    return df[["frequency", "raw"]]


def load_rew_lr(path_l, path_r):
    l = load_rew(path_l)
    r = load_rew(path_r)
    freq = l["frequency"]
    raw = (l["raw"].values + r["raw"].values) / 2
    df = pd.DataFrame({"frequency": freq, "raw": raw})
    ref = np.interp(1000, df["frequency"], df["raw"])
    df["raw"] = df["raw"] - ref
    return df


fig, ax = plt.subplots(figsize=(11, 6))

target_dfs = {}
for label, path in targets.items():
    df = load_target(path)
    target_dfs[label] = df
    ax.semilogx(df["frequency"], df["raw"], label=label, linewidth=1.2,
                linestyle="--", color="gray" if "over-ear" in label else "black", alpha=0.6)

device_dfs = {}
for label, path in files.items():
    df = pd.read_csv(path)
    device_dfs[label] = df
    ax.semilogx(df["frequency"], df["raw"], label=f"{label} ({prices_brl[label]})",
                linewidth=1.8, alpha=0.7)

for label, (path_l, path_r) in rew_lr_files.items():
    df = load_rew_lr(path_l, path_r)
    device_dfs[label] = df
    ax.semilogx(df["frequency"], df["raw"], label=f"{label} ({prices_brl[label]})",
                linewidth=1.8, alpha=0.7)

# Score each device against its assigned target: RMS deviation in dB per band
grid = np.geomspace(20, 20000, 1000)
scores = {band: {} for band in BANDS}
for label, df in device_dfs.items():
    target_df = target_dfs[device_target[label]]
    device_interp = np.interp(np.log(grid), np.log(df["frequency"]), df["raw"])
    target_interp = np.interp(np.log(grid), np.log(target_df["frequency"]), target_df["raw"])
    deviation = device_interp - target_interp
    for band, (lo, hi) in BANDS.items():
        mask = (grid >= lo) & (grid <= hi)
        rms = np.sqrt(np.mean(deviation[mask] ** 2))
        scores[band][label] = rms

lines = ["Closest to Harman target (RMS dB):"]
for band in BANDS:
    best_label = min(scores[band], key=scores[band].get)
    lines.append(f"{band.split(' (')[0]}: {best_label} ({scores[band][best_label]:.2f} dB)")

ax.text(0.015, 0.03, "\n".join(lines), transform=ax.transAxes, fontsize=9,
        verticalalignment="bottom", horizontalalignment="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="gray"))

ax.set_xlim(20, 20000)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Amplitude (dB)")
ax.set_title("Bluetooth Headphones Frequency Response Comparison")
ax.grid(True, which="both", linestyle="--", alpha=0.4)
ax.legend()
ax.text(0.99, 0.99,
        "Mixes over-ear + in-ear rigs and different reviewers:\n"
        "each device scored against its own matching Harman\n"
        "target. Absolute levels aren't strictly comparable\n"
        "across rigs.",
        transform=ax.transAxes, fontsize=7.5, style="italic", color="gray",
        verticalalignment="top", horizontalalignment="right")

fig.tight_layout()
fig.savefig("fr_comparison_bluetooth.png", dpi=150)
