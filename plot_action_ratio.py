#!/usr/bin/env python

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt


def compute_ratios(action_ids, window_size):
    num_steps = action_ids.shape[0]
    push_ratio = np.zeros(num_steps, dtype=np.float64)
    grasp_ratio = np.zeros(num_steps, dtype=np.float64)

    for step_idx in range(num_steps):
        start_idx = max(0, step_idx - window_size + 1)
        window_actions = action_ids[start_idx:step_idx + 1]
        window_len = max(window_actions.shape[0], 1)
        push_ratio[step_idx] = np.sum(window_actions == 0) / float(window_len)
        grasp_ratio[step_idx] = np.sum(window_actions == 1) / float(window_len)

    return push_ratio, grasp_ratio


def main():
    parser = argparse.ArgumentParser(description='Plot push/grasp action ratios over training.')
    parser.add_argument('session_directory', type=str, help='path to session directory (for example logs/2026-04-01.16:28:19)')
    parser.add_argument('--window', type=int, default=200, help='rolling window size in steps (default: 200)')
    parser.add_argument('--max_iter', type=int, default=-1, help='maximum iteration to plot (default: all)')
    parser.add_argument('--save', type=str, default='', help='optional output image path; if empty, show interactive window')
    args = parser.parse_args()

    transitions_dir = os.path.join(args.session_directory, 'transitions')
    actions_path = os.path.join(transitions_dir, 'executed-action.log.txt')
    if not os.path.exists(actions_path):
        raise SystemExit('Error: cannot find actions log at: %s' % actions_path)

    executed_actions = np.loadtxt(actions_path, delimiter=' ')
    executed_actions = np.atleast_2d(executed_actions)
    action_ids = executed_actions[:, 0].astype(np.int64)

    if args.max_iter > 0:
        action_ids = action_ids[:args.max_iter]

    if action_ids.shape[0] == 0:
        raise SystemExit('Error: executed-action log is empty after filtering.')

    window_size = max(int(args.window), 1)
    push_ratio, grasp_ratio = compute_ratios(action_ids, window_size)
    iterations = np.arange(action_ids.shape[0])

    plt.figure(figsize=(10, 4.5))
    plt.plot(iterations, push_ratio, color='#d55e00', linewidth=2.0, label='push ratio')
    plt.plot(iterations, grasp_ratio, color='#0072b2', linewidth=2.0, label='grasp ratio')
    plt.ylim((0.0, 1.0))
    plt.xlabel('Training iteration')
    plt.ylabel('Action ratio')
    plt.title('Push/Grasp Ratio (rolling window=%d)' % window_size)
    plt.grid(True, linestyle='-', color=[0.85, 0.85, 0.85])
    plt.legend()
    plt.tight_layout()

    if args.save:
        plt.savefig(args.save, dpi=160)
        print('Saved figure to: %s' % args.save)
    else:
        plt.show()


if __name__ == '__main__':
    main()

