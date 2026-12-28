"""Vẽ biểu đồ khám phá dữ liệu, chỉ dùng tập train."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import REPORTS, load


def main():
    train = load("train")
    figures = REPORTS / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    # Mất cân bằng nhãn
    counts = train["target"].map({0: "<=50K", 1: ">50K"}).value_counts()
    counts.plot.bar(ax=axes[0, 0], rot=0, title="Số người theo thu nhập")

    # Phân bố tuổi và giờ làm theo nhãn
    for ax, column in zip([axes[0, 1], axes[0, 2]], ["age", "hours_per_week"]):
        for label, name in [(0, "<=50K"), (1, ">50K")]:
            ax.hist(train.loc[train["target"] == label, column], bins=30, alpha=0.6, label=name)
        ax.set_title(column)
        ax.legend()

    # Tỷ lệ >50K theo nhóm
    for ax, column in zip(axes[1], ["sex", "education_num", "marital_status"]):
        train.groupby(column)["target"].mean().plot.barh(ax=ax, title=f"Tỷ lệ >50K theo {column}")
        ax.set_ylabel("")

    fig.tight_layout()
    fig.savefig(figures / "eda.png", dpi=110)
    print("Đã lưu", figures / "eda.png")
    correlation(train, figures)


def correlation(train, figures):
    """Ma trận tương quan Pearson giữa các biến số và nhãn."""
    cols = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week", "target"]
    corr = train[cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(image)
    ax.set_title("Ma trận tương quan (tập train)")
    fig.tight_layout()
    fig.savefig(figures / "correlation.png", dpi=120)
    print("Đã lưu", figures / "correlation.png")


if __name__ == "__main__":
    main()