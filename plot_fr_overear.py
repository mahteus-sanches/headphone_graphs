import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

files = {
    "AKG K52": "raw_data/AKG_K52_oratory1990.csv",
    "AKG K72": "raw_data/AKG_K72_oratory1990.csv",
    "AKG K92": "raw_data/AKG_K92_oratory1990.csv",
    "UGREEN HiTune Max5c": "raw_data/UGREEN_Max5c_sai.csv",
}

# Digitized (pixel-read) from a chart image, not a real measurement rig
digitized_files = {
    "HyperX Cloud Stinger Core*": "raw_data/HyperX_StingerCore_digitized.csv",
}

target_path = "raw_data/Harman_OverEar_Target.txt"

# Approximate street price ranges in Brazil (BRL), as of Aug 2026
prices_brl = {
    "AKG K52": "R$200-260",
    "AKG K72": "R$270-330",
    "AKG K92": "R$400-480",
    "HyperX Cloud Stinger Core*": "R$180-250",
    "UGREEN HiTune Max5c": "R$180-540",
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


fig, ax = plt.subplots(figsize=(11, 6))

target_df = load_target(target_path)
ax.semilogx(target_df["frequency"], target_df["raw"], label="Harman over-ear target",
            linewidth=1.2, linestyle="--", color="black", alpha=0.6)

device_dfs = {}
for label, path in files.items():
    df = pd.read_csv(path)
    device_dfs[label] = df
    ax.semilogx(df["frequency"], df["raw"], label=f"{label} ({prices_brl[label]})",
                linewidth=1.8, alpha=0.7)

for label, path in digitized_files.items():
    df = pd.read_csv(path)
    device_dfs[label] = df
    ax.semilogx(df["frequency"], df["raw"], label=f"{label} ({prices_brl[label]})",
                linewidth=1.8, alpha=0.7, linestyle=":")

# Score each device against the Harman over-ear target: RMS deviation in dB per band
grid = np.geomspace(20, 20000, 1000)
target_interp = np.interp(np.log(grid), np.log(target_df["frequency"]), target_df["raw"])
scores = {band: {} for band in BANDS}
for label, df in device_dfs.items():
    device_interp = np.interp(np.log(grid), np.log(df["frequency"]), df["raw"])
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
ax.set_title("Over-Ear Frequency Response Comparison")
ax.grid(True, which="both", linestyle="--", alpha=0.4)
ax.legend()
ax.text(0.99, 0.99,
        "*Stinger Core: pixel-digitized from a SoundGuys chart\n"
        "(different rig/target, approximate)",
        transform=ax.transAxes, fontsize=7.5, style="italic", color="gray",
        verticalalignment="top", horizontalalignment="right")

fig.tight_layout()
fig.savefig("fr_comparison_overear.png", dpi=150)
