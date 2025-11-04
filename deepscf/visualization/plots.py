from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def plot_distance_comparison(ax :Axes,target, pred, name, row_idx, col_idx, num_rows, num_cols):

    ax.plot(list(range(1,len(target)+1)), target, 'g--', alpha=0.6, label="Target")
    ax.plot(list(range(1,len(pred)+1)), pred, 'r-', alpha=0.6, label="Predicted")
    # plt.plot([1,len(target)+1], [target_np.min(), target_np.max()], 'r--', label="Perfect Fit")
    # Only add y-axis label on leftmost column
    if col_idx == 0:
        ax.set_ylabel("SCF Values")
    else:
        ax.set_yticklabels([])

    # Only add x-axis label on bottom row
    if row_idx == num_rows - 1:
        ax.set_xlabel("Amino Acid Number")
    else:
        ax.set_xticklabels([])

    # Add name as title or label
    ax.set_title(name[:name.find("OS")], fontsize=6)
    # ax.set_title("Predicted vs. True SCF")


def loss_plot(history,save_loc):
    plt.figure(figsize=(6,4))
    plt.plot(history["train_loss"], label="Train Loss", lw=2)
    plt.plot(history["val_loss"], label="Validation Loss", lw=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_loc)
    plt.close()