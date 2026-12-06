import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from myhdl import Signal, ResetSignal, intbv, delay, always, instance, Simulation
from convert_streaming_ae import streaming_autoencoder, read_and_check_export


# NAB dataset
master_url_root = "https://raw.githubusercontent.com/numenta/NAB/master/data/"

df_small_noise_url = (
    master_url_root + "artificialNoAnomaly/art_daily_small_noise.csv"
)
df_daily_jumpsup_url = (
    master_url_root + "artificialWithAnomaly/art_daily_jumpsup.csv"
)

df_small_noise = pd.read_csv(
    df_small_noise_url, parse_dates=True, index_col="timestamp"
)
df_daily_jumpsup = pd.read_csv(
    df_daily_jumpsup_url, parse_dates=True, index_col="timestamp"
)

model = read_and_check_export("autoencoder_export.json")

WINDOW_LEN = 288
TIME_STEPS = WINDOW_LEN
MAX_WAIT_CYCLES = 50_000


def create_sequences(values, time_steps=TIME_STEPS):
    values = np.asarray(values, dtype=np.float64)

    if len(values) < time_steps:
        raise ValueError(
            f"Need at least {time_steps} samples; got {len(values)}"
        )

    return np.stack([
        values[i : i + time_steps]
        for i in range(len(values) - time_steps + 1)
    ])


# Match the training normalization: use the small-noise series' mean and std.
training_series = df_small_noise.iloc[:, 0].astype(np.float64)
training_mean = float(training_series.mean())
training_std = float(training_series.std())

if training_std == 0:
    raise ValueError("Training-series standard deviation is zero")

normal_values = (
    (training_series - training_mean) / training_std
).to_numpy()

anomaly_series = df_daily_jumpsup.iloc[:, 0].astype(np.float64)
anomaly_values = (
    (anomaly_series - training_mean) / training_std
).to_numpy()

normal_windows = create_sequences(normal_values)
anomaly_windows = create_sequences(anomaly_values)

# Manually choose the start indices for the windows to test.
# Lists and ranges both work, for example: range(100, 106).
NORMAL_WINDOW_INDICES = [69]
ANOMALY_WINDOW_INDICES = [2800, 2900, 3000, 3400]


selected_frames = []

def add_selected_frames(kind, windows, dataframe, indices):
    for index in indices:
        if index < 0 or index >= len(windows):
            raise IndexError(
                f"{kind} window index {index} is invalid; "
                f"valid indices are 0 through {len(windows) - 1}"
            )

        selected_frames.append({
            "kind": kind,
            "index": index,
            "window": windows[index],
            "timestamps": dataframe.index[index : index + WINDOW_LEN],
        })


add_selected_frames(
    "normal",
    normal_windows,
    df_small_noise,
    NORMAL_WINDOW_INDICES,
)
add_selected_frames(
    "anomaly-series",
    anomaly_windows,
    df_daily_jumpsup,
    ANOMALY_WINDOW_INDICES,
)

if not selected_frames:
    raise ValueError("Select at least one window to test")

# print("Selected windows:")
# for frame in selected_frames:
#     timestamps = frame["timestamps"]
#     print(
#         f"{frame['kind']} window {frame['index']}: "
#         f"{timestamps[0]} to {timestamps[-1]}"
#     )



def testbench():
    clk = Signal(bool(0))
    reset = ResetSignal(1, active=0, isasync=False)
    sample_valid = Signal(bool(0))
    sample_q12 = Signal(intbv(0, min=-(1 << 31), max=(1 << 31)))

    busy = Signal(bool(0))
    overrun = Signal(bool(0))
    result_valid = Signal(bool(0))
    anomaly = Signal(bool(0))
    mae_q12 = Signal(intbv(0)[32:])

    dut = streaming_autoencoder(
        clk,
        reset,
        sample_valid,
        sample_q12,
        busy,
        overrun,
        result_valid,
        anomaly,
        mae_q12,
        model,
    )

    @always(delay(5))
    def clockgen():
        clk.next = not clk

    @instance
    def stimulus():
        results = []

        for frame in selected_frames:
            values = frame["window"]

            # The dataset values are normalized floats. Convert to Q12.
            q12_samples = [
                int(round(float(value) * 4096.0))
                for value in values
            ]

            if any(
                value < -(1 << 31) or value >= (1 << 31)
                for value in q12_samples
            ):
                raise ValueError(
                    f"{frame['kind']} frame {frame['index']} "
                    "is outside the signed 32-bit Q12 range"
                )

            # Reset between frames so each selected frame is scored as an
            # independent 288-sample window.
            sample_valid.next = 0
            reset.next = 0
            for _ in range(3):
                yield clk.posedge

            yield clk.negedge
            reset.next = 1

            # Present one sample per clock cycle.
            for value in q12_samples:
                yield clk.negedge
                sample_q12.next = value
                sample_valid.next = 1

                yield clk.posedge
                sample_valid.next = 0

            # Wait for the result for this frame.
            for cycle in range(MAX_WAIT_CYCLES):
                yield clk.posedge
                yield delay(1)

                if result_valid:
                    result = {
                        "kind": frame["kind"],
                        "index": frame["index"],
                        "window": frame["window"],
                        "timestamps": frame["timestamps"],
                        "anomaly": int(anomaly),
                        "mae_q12": int(mae_q12),
                        "mae_normalized": int(mae_q12) / 4096.0,
                        "cycles_waited": cycle + 1,
                    }
                    results.append(result)

                    print(
                        f"{result['kind']} frame {result['index']}: "
                        f"anomaly={result['anomaly']}, "
                        f"MAE Q12={result['mae_q12']}, "
                        f"MAE normalized="
                        f"{result['mae_normalized']:.6f}, "
                        f"cycles waited={result['cycles_waited']}"
                    )

                    assert not overrun, (
                        f"Unexpected overrun on {frame['kind']} "
                        f"frame {frame['index']}"
                    )
                    break
            else:
                raise AssertionError(
                    f"Timed out on {frame['kind']} frame {frame['index']}: "
                    f"no result_valid within {MAX_WAIT_CYCLES} cycles"
                )

        # Plot the input windows and annotate the hardware's results.
        fig, axes = plt.subplots(
            len(results),
            1,
            figsize=(12, max(3, 2.8 * len(results))),
            squeeze=False,
        )

        for row, result in enumerate(results):
            ax = axes[row, 0]
            ax.plot(np.arange(WINDOW_LEN), result["window"])
            ax.set_title(
                f"{result['kind']} frame {result['index']} — "
                f"anomaly={result['anomaly']}, "
                f"MAE={result['mae_normalized']:.6f}"
            )
            ax.set_xlabel("Sample within window")
            ax.set_ylabel("Normalized value")
            ax.grid(True, alpha=0.3)

            timestamps = result["timestamps"]
            if len(timestamps) > 0:
                ax.text(
                    0.99,
                    0.95,
                    f"{timestamps[0]} to {timestamps[-1]}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=8,
                )

        fig.tight_layout()
        plt.show()

    return dut, clockgen, stimulus


if __name__ == "__main__":
    Simulation(testbench()).run()
