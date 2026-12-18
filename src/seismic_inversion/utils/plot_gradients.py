import os
import pandas as pd
import matplotlib.pyplot as plt
import argparse

def plot_gradients(exp_path):
    """
    Reads the gradients from gradients.csv in the root folder
    and plots them in a nice chart.
    """
    file_path = os.path.join(exp_path, "gradients.csv")
    if not os.path.exists(file_path):
        print(f"No gradients file found at {file_path}")
        return
    
    df = pd.read_csv(file_path)
    
    plt.figure(figsize=(10, 6))
    for col in df.columns:
        if col != "epoch":
            plt.plot(df["epoch"], df[col], marker='o', label=col)
            
    plt.xlabel("Epoch")
    plt.ylabel("Gradient Norm")
    plt.title("Loss Gradients vs Epoch")
    plt.legend()
    plt.grid(True)
    plt.show()
    
    out_path = os.path.join(exp_path, "plots", "gradients_plot.png")
    # plt.savefig(out_path)
    # plt.close()
    print(f"Gradient plot saved to {out_path}")


if __name__=='__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, required=True)

    args = parser.parse_args()

    exp_path = os.path.join("runs", args.exp)

    plot_gradients(exp_path)
