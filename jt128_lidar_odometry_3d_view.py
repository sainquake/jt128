#!/usr/bin/env python3
import argparse
import math
import socket
import time
from collections import deque

import matplotlib.pyplot as plt
import numpy as np

from jt128_live_viewer import FrameAssembler, decode_jt128_packet


def set_axes_equal_3d(ax, center: np.ndarray, radius: float):
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    if points.shape[0] == 0 or voxel <= 0.0:
        return points
    idx = np.floor(points / voxel).astype(np.int32)
    _, keep = np.unique(idx, axis=0, return_index=True)
    keep.sort()
    return points[keep]


def random_sample(points: np.ndarray, max_points: int) -> np.ndarray:
    if points.shape[0] <= max_points:
        return points
    idx = np.random.choice(points.shape[0], max_points, replace=False)
    return points[idx]


def nearest_neighbor_bruteforce(src: np.ndarray, dst: np.ndarray):
    # src: N x 3, dst: M x 3
    d = src[:, None, :] - dst[None, :, :]
    d2 = np.sum(d * d, axis=2)
    nn_idx = np.argmin(d2, axis=1)
    nn_dist = np.sqrt(d2[np.arange(src.shape[0]), nn_idx])
    return nn_idx, nn_dist


def rigid_transform_3d(src: np.ndarray, dst: np.ndarray):
    # Find R,t with dst ~= src @ R.T + t
    c_src = np.mean(src, axis=0)
    c_dst = np.mean(dst, axis=0)
    src_c = src - c_src
    dst_c = dst - c_dst
    h = src_c.T @ dst_c
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = c_dst - c_src @ r.T
    return r, t


def rotation_angle_deg(r: np.ndarray) -> float:
    tr = float(np.trace(r))
    c = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.degrees(math.acos(c))


def icp_point_to_point(
    src_points: np.ndarray,
    dst_points: np.ndarray,
    iters: int,
    corr_dist: float,
    min_pairs: int,
):
    # Estimate transform from src(current) -> dst(previous): p_dst ~= p_src @ R.T + t
    if src_points.shape[0] < min_pairs or dst_points.shape[0] < min_pairs:
        return None

    r = np.eye(3, dtype=np.float64)
    t = np.zeros(3, dtype=np.float64)
    rmse = None
    pairs = 0
    for _ in range(max(iters, 1)):
        src_tf = src_points @ r.T + t
        nn_idx, nn_dist = nearest_neighbor_bruteforce(src_tf, dst_points)
        mask = nn_dist < corr_dist
        pairs = int(np.count_nonzero(mask))
        if pairs < min_pairs:
            break

        a = src_tf[mask]
        b = dst_points[nn_idx[mask]]
        ri, ti = rigid_transform_3d(a, b)

        r = ri @ r
        t = ri @ t + ti

        err = b - (a @ ri.T + ti)
        rmse = float(np.sqrt(np.mean(np.sum(err * err, axis=1))))

        if rmse < 1e-4:
            break

    if pairs < min_pairs or rmse is None:
        return None
    return r, t, rmse, pairs


def main():
    parser = argparse.ArgumentParser(
        description="JT128 lidar odometry 3D viewer (frame-to-frame ICP)."
    )
    parser.add_argument("--ip", default="192.168.1.201", help="JT128 source IP")
    parser.add_argument("--port", type=int, default=2368, help="JT128 UDP data port")
    parser.add_argument(
        "--profile",
        choices=["normal", "light", "ultra"],
        default="normal",
        help="Predefined performance profile",
    )
    parser.add_argument("--min-dist", type=float, default=0.6, help="Minimum point distance (m)")
    parser.add_argument("--max-dist", type=float, default=35.0, help="Maximum point distance (m)")
    parser.add_argument("--voxel", type=float, default=0.25, help="Voxel size for downsampling (m)")
    parser.add_argument("--max-frame-points", type=int, default=2500, help="Max points kept per frame")
    parser.add_argument("--icp-points", type=int, default=900, help="Max points used by ICP per frame")
    parser.add_argument("--icp-iters", type=int, default=8, help="ICP iterations per frame")
    parser.add_argument("--corr-dist", type=float, default=0.8, help="Max correspondence distance (m)")
    parser.add_argument("--min-pairs", type=int, default=120, help="Min correspondence count for valid ICP")
    parser.add_argument("--max-step-trans", type=float, default=1.0, help="Max translation per frame (m)")
    parser.add_argument("--max-step-rot", type=float, default=25.0, help="Max rotation per frame (deg)")
    parser.add_argument("--axis-len", type=float, default=0.5, help="Pose triad axis length in meters")
    parser.add_argument("--trail", type=int, default=2000, help="Trajectory length in points")
    parser.add_argument("--plot-rate", type=float, default=12.0, help="Plot updates per second")
    parser.add_argument("--render-every", type=int, default=2, help="Render every N odom updates")
    parser.add_argument("--trail-draw-step", type=int, default=3, help="Draw every Nth trajectory point")
    parser.add_argument("--icp-every", type=int, default=1, help="Run ICP every N lidar frames")
    parser.add_argument("--nn-dst-points", type=int, default=0, help="Limit destination cloud points for NN (0=off)")
    parser.add_argument("--view-radius", type=float, default=12.0, help="3D view half-size around pose (m)")
    parser.add_argument("--fixed-view", action="store_true", help="Keep static axes limits")
    parser.add_argument("--max-drain", type=int, default=3000, help="Max UDP packets to drain per loop")
    parser.add_argument("--no-gui", action="store_true", help="Disable 3D rendering and print odometry to console")
    parser.add_argument("--console-rate", type=float, default=10.0, help="Console output rate in no-gui mode (lines/sec)")
    args = parser.parse_args()

    if args.profile == "light":
        args.voxel = 0.35
        args.max_frame_points = 1200
        args.icp_points = 450
        args.icp_iters = 4
        args.corr_dist = 1.0
        args.min_pairs = 60
        args.plot_rate = 8.0
        args.render_every = 2
        args.trail_draw_step = 5
        args.icp_every = 2
        args.nn_dst_points = 600
    elif args.profile == "ultra":
        args.voxel = 0.45
        args.max_frame_points = 700
        args.icp_points = 220
        args.icp_iters = 3
        args.corr_dist = 1.2
        args.min_pairs = 35
        args.plot_rate = 5.0
        args.render_every = 3
        args.trail_draw_step = 8
        args.icp_every = 3
        args.nn_dst_points = 300

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", args.port))
    sock.setblocking(False)

    assembler = FrameAssembler()

    # World-from-current pose for row-vector convention:
    # p_w = p_c @ R_w_c.T + t_w_c
    r_w_c = np.eye(3, dtype=np.float64)
    t_w_c = np.zeros(3, dtype=np.float64)
    prev_frame = None
    traj = deque(maxlen=max(args.trail, 10))
    traj.append(t_w_c.copy())

    if not args.no_gui:
        fig = plt.figure("JT128 Lidar Odometry 3D")
        ax = fig.add_subplot(111, projection="3d")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.set_title("Waiting for lidar frames...")

        # world axes at origin
        ax.plot([0, 1], [0, 0], [0, 0], color="k", linewidth=1)
        ax.plot([0, 0], [0, 1], [0, 0], color="k", linewidth=1)
        ax.plot([0, 0], [0, 0], [0, 1], color="k", linewidth=1)

        x_axis_line, = ax.plot([], [], [], color="r", linewidth=3, label="Odom X")
        y_axis_line, = ax.plot([], [], [], color="g", linewidth=3, label="Odom Y")
        z_axis_line, = ax.plot([], [], [], color="b", linewidth=3, label="Odom Z")
        traj_line, = ax.plot([], [], [], color="tab:orange", linewidth=1.5, alpha=0.9, label="Trajectory")
        pos_dot, = ax.plot([], [], [], marker="o", color="black", markersize=6)
        ax.legend(loc="upper left")
        set_axes_equal_3d(ax, np.zeros(3), args.view_radius)

    odom_idx = 0
    frame_idx = 0
    last_plot_t = 0.0
    min_plot_period = 1.0 / max(args.plot_rate, 1.0)
    last_console_t = 0.0
    min_console_period = 1.0 / max(args.console_rate, 0.1)
    last_status = "init"
    last_rmse = float("nan")
    last_pairs = 0

    print(f"Listening lidar from {args.ip}:{args.port}")
    if args.no_gui:
        print("Console mode (no GUI). Press Ctrl+C to stop.")
    else:
        print("Close the plot window to stop.")

    try:
        while args.no_gui or plt.fignum_exists(fig.number):
            got_any = False
            drained = 0
            while drained < args.max_drain:
                try:
                    payload, (src_ip, _src_port) = sock.recvfrom(65535)
                except BlockingIOError:
                    break
                drained += 1
                if src_ip != args.ip:
                    continue
                got_any = True
                blocks = decode_jt128_packet(payload, args.min_dist, args.max_dist)
                frame = assembler.push_blocks(blocks)
                if frame is None:
                    continue

                frame_xyz = frame[0]
                if frame_xyz.shape[0] < args.min_pairs:
                    continue
                frame_idx += 1

                cur = voxel_downsample(frame_xyz, args.voxel)
                cur = random_sample(cur, args.max_frame_points).astype(np.float64, copy=False)
                if cur.shape[0] < args.min_pairs:
                    continue

                if prev_frame is None:
                    prev_frame = cur
                    last_status = "init"
                    continue

                if frame_idx % max(args.icp_every, 1) != 0:
                    prev_frame = cur
                    last_status = "skip"
                    continue

                src = random_sample(cur, args.icp_points)
                dst = random_sample(prev_frame, args.icp_points)
                if args.nn_dst_points and dst.shape[0] > args.nn_dst_points:
                    dst = random_sample(dst, args.nn_dst_points)
                res = icp_point_to_point(
                    src_points=src,
                    dst_points=dst,
                    iters=args.icp_iters,
                    corr_dist=args.corr_dist,
                    min_pairs=args.min_pairs,
                )

                if res is None:
                    last_status = "icp_fail"
                    prev_frame = cur
                    continue

                r_p_c, t_p_c, rmse, pairs = res
                step_t = float(np.linalg.norm(t_p_c))
                step_r = rotation_angle_deg(r_p_c)
                last_rmse = rmse
                last_pairs = pairs

                if step_t > args.max_step_trans or step_r > args.max_step_rot:
                    last_status = "gated"
                    prev_frame = cur
                    continue

                # Compose pose:
                # R_w_c = R_w_p @ R_p_c
                # t_w_c = t_p_c @ R_w_p.T + t_w_p
                t_w_c = t_p_c @ r_w_c.T + t_w_c
                r_w_c = r_w_c @ r_p_c
                prev_frame = cur
                traj.append(t_w_c.copy())
                odom_idx += 1
                last_status = "ok"

            now = time.time()
            yaw = math.degrees(math.atan2(r_w_c[1, 0], r_w_c[0, 0]))
            if args.no_gui:
                if now - last_console_t >= min_console_period:
                    p = t_w_c
                    print(
                        f"odom={odom_idx:6d} status={last_status:8s} pairs={last_pairs:4d} "
                        f"rmse={last_rmse:6.3f}m xyz=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}) "
                        f"yaw={yaw:+6.2f}deg"
                    )
                    last_console_t = now
                time.sleep(0.001)
                continue

            if not got_any:
                plt.pause(0.001)
                continue
            if now - last_plot_t < min_plot_period:
                plt.pause(0.001)
                continue
            if odom_idx % max(args.render_every, 1) != 0:
                plt.pause(0.001)
                continue
            last_plot_t = now

            p = t_w_c
            a_len = args.axis_len
            ex = p + r_w_c[:, 0] * a_len
            ey = p + r_w_c[:, 1] * a_len
            ez = p + r_w_c[:, 2] * a_len
            x_axis_line.set_data_3d([p[0], ex[0]], [p[1], ex[1]], [p[2], ex[2]])
            y_axis_line.set_data_3d([p[0], ey[0]], [p[1], ey[1]], [p[2], ey[2]])
            z_axis_line.set_data_3d([p[0], ez[0]], [p[1], ez[1]], [p[2], ez[2]])
            pos_dot.set_data_3d([p[0]], [p[1]], [p[2]])

            if len(traj) > 1:
                arr = np.vstack(traj)
                step = max(args.trail_draw_step, 1)
                if step > 1:
                    arr = arr[::step]
                traj_line.set_data_3d(arr[:, 0], arr[:, 1], arr[:, 2])

            if not args.fixed_view:
                set_axes_equal_3d(ax, p, args.view_radius)

            ax.set_title(
                f"Odom #{odom_idx} | status={last_status} | pairs={last_pairs} | "
                f"rmse={last_rmse:.3f} m | xyz=({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f}) | yaw={yaw:+.1f} deg"
            )
            plt.pause(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()


if __name__ == "__main__":
    main()
