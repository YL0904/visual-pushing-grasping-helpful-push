#!/usr/bin/env python

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description='Plot push-then-grasp success rate over training time.')
    parser.add_argument('session_directory', type=str, help='path to session directory (for example logs/2026-04-01.16:28:19)')
    parser.add_argument('--window', type=int, default=200, help='rolling window size in steps (default: 200)')
    parser.add_argument('--method', type=str, default='reinforcement', help='set to reactive or reinforcement (default: reinforcement)')
    parser.add_argument('--max_iter', type=int, default=-1, help='maximum iteration to plot (default: all)')
    parser.add_argument('--save', type=str, default='', help='optional output image path; if empty, show interactive window')
    args = parser.parse_args()

    transitions_dir = os.path.join(args.session_directory, 'transitions')
    actions_path = os.path.join(transitions_dir, 'executed-action.log.txt')
    rewards_path = os.path.join(transitions_dir, 'reward-value.log.txt')
    if not os.path.exists(actions_path):
        raise SystemExit('Error: cannot find actions log at: %s' % actions_path)
    if not os.path.exists(rewards_path):
        raise SystemExit('Error: cannot find reward log at: %s' % rewards_path)

    executed_action_log = np.loadtxt(actions_path, delimiter=' ')
    executed_action_log = np.atleast_2d(executed_action_log)
    reward_value_log = np.loadtxt(rewards_path, delimiter=' ')
    reward_value_log = np.atleast_1d(reward_value_log).reshape(-1)

    max_iteration = min(executed_action_log.shape[0], reward_value_log.shape[0])
    if args.max_iter > 0:
        max_iteration = min(max_iteration, args.max_iter)
    executed_action_log = executed_action_log[:max_iteration, :]
    reward_value_log = reward_value_log[:max_iteration]

    interval_size = max(int(args.window), 1)
    push_then_grasp_success = np.zeros(max_iteration, dtype=np.float64)

    for step in range(max_iteration):
        push_attempt_ind = np.argwhere(executed_action_log[0:(max_iteration - 1), 0] == 0)
        grasp_after_push_attempt_ind = push_attempt_ind[np.argwhere(executed_action_log[push_attempt_ind[:, 0] + 1, 0] == 1), :] + 1
        grasp_after_push_attempt_ind_before_step = grasp_after_push_attempt_ind[np.argwhere(grasp_after_push_attempt_ind[:, 0] < step)]
        grasp_after_push_attempt_ind_over_interval = grasp_after_push_attempt_ind_before_step[
            max(0, len(grasp_after_push_attempt_ind_before_step) - interval_size):len(grasp_after_push_attempt_ind_before_step), 0
        ]

        if args.method == 'reactive':
            success_count = np.sum(reward_value_log[grasp_after_push_attempt_ind_over_interval] == 0)
        else:
            success_count = np.sum(reward_value_log[grasp_after_push_attempt_ind_over_interval] >= 0.5)

        denom = float(min(interval_size, max(step, 1)))
        push_then_grasp_success[step] = float(success_count) / denom
        if step < interval_size:
            push_then_grasp_success[step] *= float(step) / float(interval_size)

    steps = np.arange(max_iteration)
    plt.figure(figsize=(10, 4.5))
    plt.plot(steps, push_then_grasp_success, color='#0072b2', linewidth=2.5)
    plt.ylim((0.0, 1.0))
    plt.xlabel('Training iteration')
    plt.ylabel('Push-then-grasp success rate')
    plt.title('Push-then-Grasp Success Rate (rolling window=%d)' % interval_size)
    plt.grid(True, linestyle='-', color=[0.85, 0.85, 0.85])
    plt.tight_layout()

    if args.save:
        plt.savefig(args.save, dpi=160)
        print('Saved figure to: %s' % args.save)
    else:
        plt.show()


if __name__ == '__main__':
    main()

