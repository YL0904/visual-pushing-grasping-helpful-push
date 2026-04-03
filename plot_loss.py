#!/usr/bin/env python

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt


def moving_average(values, window):
    if window <= 1:
        return values
    window = int(window)
    window = max(window, 1)
    kernel = np.ones(window, dtype=np.float64) / float(window)
    # Pad so output length matches input length (simple edge handling)
    padded = np.pad(values, (window - 1, 0), mode='edge')
    return np.convolve(padded, kernel, mode='valid')


def main():
    parser = argparse.ArgumentParser(description='Plot training loss over time for a VPG session.')
    parser.add_argument('session_directory', type=str, help='path to session directory (e.g., logs/2026-04-01.16:28:19)')
    parser.add_argument('--window', type=int, default=50, help='moving average window size (default: 50)')
    parser.add_argument('--max_iter', type=int, default=-1, help='max iterations to plot (default: all)')
    args = parser.parse_args()

    transitions_directory = os.path.join(args.session_directory, 'transitions')
    loss_path = os.path.join(transitions_directory, 'training-loss.log.txt')
    if not os.path.exists(loss_path):
        raise SystemExit('Error: cannot find training loss log at: %s' % loss_path)

    loss = np.loadtxt(loss_path, delimiter=' ')
    loss = np.atleast_1d(loss).astype(np.float64)
    if loss.ndim > 1:
        loss = loss.reshape(-1)

    if args.max_iter is not None and args.max_iter > 0:
        loss = loss[:args.max_iter]

    smoothed = moving_average(loss, args.window)

    plt.figure()
    plt.plot(loss, color=[0.6, 0.6, 0.6], linewidth=1, label='loss')
    if args.window > 1:
        plt.plot(smoothed, color=[0.1, 0.3, 0.8], linewidth=2, label='loss (MA window=%d)' % args.window)
    plt.xlabel('Training iteration')
    plt.ylabel('Training loss')
    plt.grid(True, linestyle='-', color=[0.85, 0.85, 0.85])
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()

