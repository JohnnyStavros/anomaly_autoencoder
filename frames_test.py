import pandas as pd
import matplotlib.pyplot as plt

master_url_root = "https://raw.githubusercontent.com/numenta/NAB/master/data/"

normal_url = master_url_root + "artificialNoAnomaly/art_daily_small_noise.csv"
anomaly_url = master_url_root + "artificialWithAnomaly/art_daily_jumpsup.csv"

normal_df = pd.read_csv(normal_url, parse_dates=True, index_col="timestamp")
anomaly_df = pd.read_csv(anomaly_url, parse_dates=True, index_col="timestamp")

# Use the normal signal's statistics for both, matching the model's
# training-time normalization.
normal_signal = normal_df.iloc[:, 0].astype(float)
anomaly_signal = anomaly_df.iloc[:, 0].astype(float)

training_mean = normal_signal.mean()
training_std = normal_signal.std()

if training_std == 0:
    raise ValueError("Normal signal has zero standard deviation")

normal_scaled = (normal_signal - training_mean) / training_std
anomaly_scaled = (anomaly_signal - training_mean) / training_std

fig, axes = plt.subplots(2, 1, figsize=(14, 8))

axes[0].plot(normal_scaled.index, normal_scaled.values, color="steelblue")
axes[0].set_title("NAB normal signal — normalized")
axes[0].set_ylabel("Normalized value")
axes[0].grid(True, alpha=0.3)

axes[1].plot(anomaly_scaled.index[2801:3095], anomaly_scaled.values[2801:3095], color="tomato")
axes[1].set_title("NAB anomaly-containing signal — normalized")
axes[1].set_xlabel("Timestamp")
axes[1].set_ylabel("Normalized value")
axes[1].grid(True, alpha=0.3)

fig.tight_layout()
plt.show()