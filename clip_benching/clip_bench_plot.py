import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import itertools

# shows the energy for all degradation for a specific model
# hypothesis: smoother functions (less local optima) would indicate a better gradient 
# and inductive prior for visual shifts
def show_gradients():
    # Load CSV
    df = pd.read_csv("/home/petter/Documents/phd/dinodingen/clip_diff/clip_benching/results.csv")

    # Filter loss type
    df = df[df["loss_type"] == "energy"]

    # Create model identifier
    df["model_id"] = df["model"] + "-" + df["pre_trained"]

    # Filter for your target model
    target_model = "ViT-H-14-dfn5b"

    df = df[df["model_id"] == target_model]

    # Style definitions
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    linestyles = ["-", "--", "-.", ":"]
    style_cycle = list(itertools.product(markers, linestyles))

    # Plot
    plt.figure(figsize=(9, 6))

    transformations = sorted(df["transformation"].unique())

    for i, transformation in enumerate(transformations):
        group = df[df["transformation"] == transformation]
        group = group.sort_values("intensity")

        marker, linestyle = style_cycle[i % len(style_cycle)]

        plt.plot(
            group["intensity"],
            group["loss"],
            marker=marker,
            linestyle=linestyle,
            linewidth=2,
            markersize=6,
            label=transformation,
        )

    plt.title(f"Loss vs Intensity ({target_model})")
    plt.xlabel("Intensity")
    plt.ylabel("Loss")

    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# print the amount of local optima per model 
# also shows the amount without jpeg as jpeg in itself is not a smooth degradation
def print_ranking():
    # Load data
    df = pd.read_csv("/home/petter/Documents/phd/dinodingen/clip_diff/clip_benching/results.csv")

    # Filter if needed
    df = df[df["loss_type"] == "energy"]

    # Create model_id
    df["model_id"] = df["model"] + "-" + df["pre_trained"]
    def count_local_optima(x, y):
        order = np.argsort(x)
        y = np.array(y)[order]

        dy = np.diff(y)
        sign = np.sign(dy)
        sign_changes = np.diff(sign)

        return np.sum(sign_changes != 0)


    # =========================
    # Count per model
    # =========================
    results = []

    for model_id, model_df in df.groupby("model_id"):
        total_optima_all = 0
        total_optima_no_jpeg = 0

        for transformation, group in model_df.groupby("transformation"):
            optima = count_local_optima(group["intensity"], group["loss"])
            total_optima_all += optima
            if transformation != "jpeg":
                total_optima_no_jpeg += optima

        results.append((model_id, total_optima_all, total_optima_no_jpeg))

    results.sort(key=lambda x: x[2])  # sort by total_optima_all

    for model_id, all_optima, no_jpeg in results:
        print(f"{model_id}: {all_optima} (all) | {no_jpeg} (excluding jpeg)")

print_ranking()
# show_gradients()