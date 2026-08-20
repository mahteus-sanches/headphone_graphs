import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

files = {
    "AKG K92": "raw_data/AKG_K92_oratory1990.csv",
    "KZ EDC Pro": "raw_data/KZ_EDC_Pro_Jaytiss.csv",
}

targets = {
    "Harman over-ear target": ("raw_data/Harman_OverEar_Target.txt", "tab:gray", "--"),
    "Harman in-ear target": ("raw_data/Harman_InEar_Target.txt", "black", "--"),
    "Diffuse-field target": ("raw_data/DiffuseField_Target.txt", "tab:purple", "-."),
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

for label, (path, color, style) in targets.items():
    df = load_target(path)
    ax.semilogx(df["frequency"], df["raw"], label=label, linewidth=1.4,
                linestyle=style, color=color, alpha=0.8)

device_dfs = {}
for label, path in files.items():
    df = pd.read_csv(path)
    device_dfs[label] = df
    ax.semilogx(df["frequency"], df["raw"], label=label, linewidth=1.8, alpha=0.7)

# Score each device against the diffuse-field target: RMS deviation in dB per band
df_target = load_target(targets["Diffuse-field target"][0])
grid = np.geomspace(20, 20000, 1000)
target_interp = np.interp(np.log(grid), np.log(df_target["frequency"]), df_target["raw"])
scores = {band: {} for band in BANDS}
for label, df in device_dfs.items():
    device_interp = np.interp(np.log(grid), np.log(df["frequency"]), df["raw"])
    deviation = device_interp - target_interp
    for band, (lo, hi) in BANDS.items():
        mask = (grid >= lo) & (grid <= hi)
        rms = np.sqrt(np.mean(deviation[mask] ** 2))
        scores[band][label] = rms

lines = ["RMS deviation from diffuse-field target (dB):"]
for band in BANDS:
    parts = ", ".join(f"{label} {scores[band][label]:.2f}" for label in device_dfs)
    lines.append(f"{band.split(' (')[0]}: {parts}")

ax.text(0.015, 0.03, "\n".join(lines), transform=ax.transAxes, fontsize=9,
        verticalalignment="bottom", horizontalalignment="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="gray"))

ax.set_xlim(20, 20000)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Amplitude (dB)")
ax.set_title("Harman vs. Diffuse-Field (\"Studio Flat\") Targets")
ax.grid(True, which="both", linestyle="--", alpha=0.4)
ax.legend()
ax.text(0.99, 0.99,
        "Diffuse-field target shown is a single general curve\n"
        "(not split by over-ear/in-ear rig like the Harman targets).",
        transform=ax.transAxes, fontsize=7.5, style="italic", color="gray",
        verticalalignment="top", horizontalalignment="right")

fig.tight_layout()
fig.savefig("fr_comparison_targets.png", dpi=150)
