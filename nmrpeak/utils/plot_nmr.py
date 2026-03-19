import numpy as np
import matplotlib.pyplot as plt

def plot_HNMR(H_values,
              sol_values=None,
              sigma_main=0.01, sigma_sol=0.003,
              save_path=None):

    def singlepeak(x, H):
        return np.exp(-(x - H) ** 2 / (2 * sigma_main ** 2))

    def solpeak(x, sol):
        return 0.5 * np.exp(-(x - sol) ** 2 / (2 * sigma_sol ** 2))

    # 自动设定 X 轴范围
    maxppm = int(max(
        max(H_values) if H_values else 0,
        *(sol_values if sol_values else [0])
    )) + 2
    maxppm = max(maxppm, 12)

    x = np.linspace(-2, maxppm, 50000)

    y = np.zeros_like(x)

    for H in H_values:
        y += singlepeak(x, H)

    if sol_values:
        for sol in sol_values:
            y += solpeak(x, sol)

    y /= np.max(y)

    fig, ax = plt.subplots(figsize=(5, 3))

    ax.plot(x, y, color='#3d84a8')

    ax.axhline(0, color='black')

    ax.set_xlabel('ppm')

    ax.set_xlim(maxppm, -2)
    ax.set_xticks(np.arange(-2, maxppm+2, 2))

    ax.xaxis.set_minor_locator(plt.MultipleLocator(0.5))
    ax.tick_params(axis='x', which='minor')
    ax.tick_params(axis='x', which='major')

    ax.set_yticks([])

    for side in ['top', 'right', 'left']:
        ax.spines[side].set_visible(False)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')


def plot_CNMR(C_values,
              sol_values=None,
              sigma=0.03,
              save_path=None):

    def singlepeak(x, C):
        return np.exp(-(x - C) ** 2 / (2 * sigma ** 2))

    def solpeak(x, sol):
        return 1.5 * np.exp(-(x - sol) ** 2 / (2 * sigma ** 2))

    maxppm = (int(max(
        max(C_values) if C_values else 0,
        *(sol_values if sol_values else [0])
    )/10)+1)*10 + 10
    maxppm = max(maxppm, 220)

    x = np.linspace(-20, maxppm, 50000)

    y = np.zeros_like(x)

    for C in C_values:
        y += singlepeak(x, C)

    if sol_values:
        for sol in sol_values:
            y += solpeak(x, sol)

    y /= np.max(y)

    fig, ax = plt.subplots(figsize=(5, 3))

    ax.plot(x, y, color="#e84545")

    ax.axhline(0, color='black')

    ax.set_xlabel("ppm")

    ax.set_xlim(maxppm, -20)
    ax.set_xticks(np.arange(-20, maxppm+20, 40))

    ax.xaxis.set_minor_locator(plt.MultipleLocator(10))
    ax.tick_params(axis='x', which='minor')
    ax.tick_params(axis='x', which='major')

    ax.set_yticks([])

    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')