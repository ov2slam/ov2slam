#!/usr/bin/env python3
"""ATE RMSE of OV2SLAM trajectories against EuRoC ground truth.

Usage: eval_ate.py <gt data.csv> <run dir> <param yaml> <seq name> [mode]

OV2SLAM writes left-camera poses T_w_c0 (world = first camera frame):
  ov2slam_traj.txt              "t x y z qx qy qz qw" per frame (online estimate)
  ov2slam_kfs_traj.txt          same, keyframes only (after local BA / loop closing)
  ov2slam_full_traj_wlc_opt.txt "index x y z qx qy qz qw" per frame after the final pose graph
                                with loop closures (the file used by benchmark_scripts/euroc_bench.sh)
Poses are moved to the body (IMU) frame of the ground truth with body_T_cam0 from the parameter
file, associated to the nearest GT stamp (< 10 ms) and aligned with a rigid SE3 transform
(Horn/Umeyama, no scale; Sim3 for mono), as in evo_ape --align / TUM evaluate_ate.py.
"""
import os
import sys

import cv2
import numpy as np


def quat_to_rot(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def align(A, B, scale):
    """Least-squares (s, R, t) with B ~ s R A + t; returns RMSE, scale, max error."""
    ma, mb = A.mean(0), B.mean(0)
    Ac, Bc = A - ma, B - mb
    U, D, Vt = np.linalg.svd(Bc.T.dot(Ac) / len(A))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U.dot(S).dot(Vt)
    s = np.trace(np.diag(D).dot(S)) / (Ac ** 2).sum(1).mean() if scale else 1.0
    t = mb - s * R.dot(ma)
    E = B - (s * R.dot(A.T).T + t)
    err = np.sqrt((E ** 2).sum(1))
    return np.sqrt((err ** 2).mean()), s, err.max()


def main():
    gt_path, run_dir, param_path, name = sys.argv[1:5]
    mode = sys.argv[5] if len(sys.argv) > 5 else 'stereo'

    fs = cv2.FileStorage(param_path, cv2.FILE_STORAGE_READ)
    T_bc = fs.getNode('body_T_cam0').mat()
    fs.release()
    T_cb = np.linalg.inv(T_bc)

    gt = np.loadtxt(gt_path, delimiter=',', comments='#')
    gt_t, gt_p = gt[:, 0] * 1e-9, gt[:, 1:4]
    gt_len = np.linalg.norm(np.diff(gt_p, axis=0), axis=1).sum()

    frames = np.atleast_2d(np.loadtxt(os.path.join(run_dir, 'ov2slam_traj.txt')))
    stamps = frames[:, 0]
    trajs = [('online', frames)]
    kfs = os.path.join(run_dir, 'ov2slam_kfs_traj.txt')
    if os.path.exists(kfs) and os.path.getsize(kfs) > 0:
        trajs.append(('keyframes', np.atleast_2d(np.loadtxt(kfs))))
    lc = os.path.join(run_dir, 'ov2slam_full_traj_wlc_opt.txt')
    if os.path.exists(lc) and os.path.getsize(lc) > 0:
        d = np.atleast_2d(np.loadtxt(lc))
        if len(d) == len(stamps):
            d[:, 0] = stamps
            trajs.append(('full_lc_opt', d))
        else:
            print('[eval] %s: %s has %d rows, %d frames: skipped' % (name, os.path.basename(lc), len(d), len(stamps)))

    print('[eval] %s: GT %.1f s, path %.2f m; %d frames processed (%.1f s)' % (
        name, gt_t[-1] - gt_t[0], gt_len, len(stamps), stamps[-1] - stamps[0]))
    res = {}
    for label, d in trajs:
        est_t = d[:, 0]
        # body position: p_wb = t_wc + R_wc * t_cb
        p = np.array([r[1:4] + quat_to_rot(r[4:8]).dot(T_cb[:3, 3]) for r in d])
        idx = np.clip(np.searchsorted(gt_t, est_t), 1, len(gt_t) - 1)
        idx = np.where(np.abs(gt_t[idx - 1] - est_t) < np.abs(gt_t[idx] - est_t), idx - 1, idx)
        ok = np.abs(gt_t[idx] - est_t) < 0.01
        A, B = p[ok], gt_p[idx[ok]]
        rmse, _, emax = align(A, B, False)
        rmse_s, s, _ = align(A, B, True)
        cov = (est_t[ok][-1] - est_t[ok][0]) / (gt_t[-1] - gt_t[0])
        print('[eval] %s %-12s: %5d poses, %5d matched (%.0f%% of GT time): ATE RMSE SE3 %.3f m (max %.3f), Sim3 %.3f m (scale %.3f)' % (
            name, label, len(d), ok.sum(), 100 * cov, rmse, emax, rmse_s, s))
        res[label] = (rmse_s if mode == 'mono' else rmse, cov)
    best = res.get('full_lc_opt', res['online'])
    print('SUMMARY|%s|%d|%.2f|%.3f|%.3f|%.0f' % (name, len(stamps), gt_len, res['online'][0], best[0], 100 * res['online'][1]))


if __name__ == '__main__':
    main()
