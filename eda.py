"""Exploratory data analysis: prints a summary and saves charts."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from heart import CHOICES, FIGURES, LABELS, load_data

COLORS = {0: "#2a78d6", 1: "#d1495b"}
NAMES = {0: "No disease", 1: "Heart disease"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=130)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_data()
    missing = df.isna().sum()
    print(f"Rows: {len(df)}   Duplicates: {df.duplicated().sum()}")
    print("Missing values:", missing[missing > 0].to_dict())
    print("Classes:", df["target"].value_counts().to_dict())
    print(df.describe().T[["mean", "std", "min", "max"]].round(2))

    numeric = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, col in zip(axes.flat, numeric):
        for t in (0, 1):
            ax.hist(df.loc[df["target"] == t, col], bins=18, alpha=.6,
                    color=COLORS[t], label=NAMES[t])
        ax.set(xlabel=LABELS[col], ylabel="Patients")
    axes.flat[0].legend()
    axes.flat[-1].axis("off")
    save(fig, "distributions.png")

    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharey=True)
    for ax, (col, names) in zip(axes.flat, CHOICES.items()):
        rate = df.groupby(col)["target"].mean() * 100
        ax.bar([names[int(i)].replace(" ", "\n") for i in rate.index],
               rate.values, color=COLORS[1])
        ax.set_title(LABELS[col], fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("% with heart disease")
    save(fig, "disease_rate_by_category.png")

    corr = df.corr()
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > .6 else "black")
    fig.colorbar(im, shrink=.8, label="Correlation")
    save(fig, "correlation.png")
    print(f"Charts saved in {FIGURES}")


if __name__ == "__main__":
    main()
