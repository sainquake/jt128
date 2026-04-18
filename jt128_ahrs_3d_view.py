#!/usr/bin/env python3
import argparse
import socket
import time
from collections import deque
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from jt128_imu_live import parse_imu_from_payload
from jt128_ahrs_live import (
    MahonyAHRS,
    NavState,
    SensorClock,
    corrected_imu,
    default_calibration,
    load_calibration,
    quat_to_euler_deg,
    quat_to_rotmat,
    update_navigation,
)


def set_axes_equal_3d(ax, center: np.ndarray, radius: float):
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def main():
    parser = argparse.ArgumentParser(
        description="JT128 AHRS 3D viewer: orientation triad + displacement trajectory."
    )
    parser.add_argument("--ip", default="192.168.1.201", help="JT128 source IP")
    parser.add_argument("--port", type=int, default=2368, help="JT128 point-cloud UDP port")
    parser.add_argument("--dt-source", choices=["sensor", "host"], default="sensor")
    parser.add_argument("--kp", type=float, default=1.2, help="Mahony AHRS proportional gain")
    parser.add_argument("--ki", type=float, default=0.05, help="Mahony AHRS integral gain")
    parser.add_argument("--gyro-x-bias", type=float, default=0.0, help="Extra gyro X bias (dps)")
    parser.add_argument("--gyro-y-bias", type=float, default=0.0, help="Extra gyro Y bias (dps)")
    parser.add_argument("--gyro-z-bias", type=float, default=0.0, help="Extra gyro Z bias (dps)")
    parser.add_argument("--acc-x-bias", type=float, default=0.0, help="Extra accel X bias (g)")
    parser.add_argument("--acc-y-bias", type=float, default=0.0, help="Extra accel Y bias (g)")
    parser.add_argument("--acc-z-bias", type=float, default=0.0, help="Extra accel Z bias (g)")
    parser.add_argument(
        "--calib-source",
        choices=["none", "file"],
        default="file",
        help="Use no calibration or load calibration from file",
    )
    parser.add_argument("--calib-file", default="jt128_imu_calib.json", help="Calibration JSON path")
    parser.add_argument("--zupt-mode", choices=["normal", "hard"], default="hard")
    parser.add_argument("--zupt-acc-thresh", type=float, default=0.25, help="ZUPT accel threshold (m/s^2)")
    parser.add_argument("--zupt-gyro-thresh", type=float, default=0.8, help="ZUPT gyro threshold (dps)")
    parser.add_argument("--axis-len", type=float, default=0.4, help="Length of rendered body axes, meters")
    parser.add_argument("--trail", type=int, default=3000, help="Max trajectory points in plot")
    parser.add_argument("--plot-rate", type=float, default=25.0, help="Max plot updates per second")
    parser.add_argument("--view-radius", type=float, default=2.0, help="Half-size of 3D window around current pose")
    parser.add_argument(
        "--max-drain",
        type=int,
        default=2000,
        help="Max UDP packets to drain per loop to keep only latest sample",
    )
    parser.add_argument(
        "--render-every",
        type=int,
        default=3,
        help="Render every N processed samples (higher = lower CPU/GPU load)",
    )
    parser.add_argument(
        "--trail-draw-step",
        type=int,
        default=4,
        help="Draw every Nth trajectory point in plot",
    )
    parser.add_argument(
        "--fixed-view",
        action="store_true",
        help="Keep static 3D view limits (reduces render overhead)",
    )
    args = parser.parse_args()

    calib = default_calibration()
    if args.calib_source == "file":
        try:
            calib_path = Path(args.calib_file)
            calib = load_calibration(calib_path)
            print(f"Loaded calibration from {calib_path.resolve()}")
        except FileNotFoundError:
            print(f"Calibration file not found: {args.calib_file}. Falling back to no calibration.")

    ahrs = MahonyAHRS(kp=args.kp, ki=args.ki)
    nav = NavState(
        pos_m=np.zeros(3, dtype=np.float64),
        vel_mps=np.zeros(3, dtype=np.float64),
        lin_acc_world_mps2=np.zeros(3, dtype=np.float64),
    )
    sensor_clock = SensorClock()

    user_gyro_bias = np.array([args.gyro_x_bias, args.gyro_y_bias, args.gyro_z_bias], dtype=np.float64)
    user_acc_bias = np.array([args.acc_x_bias, args.acc_y_bias, args.acc_z_bias], dtype=np.float64)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", args.port))
    sock.setblocking(False)

    fig = plt.figure("JT128 AHRS 3D")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("Waiting for IMU packets...")

    # World frame anchor at origin.
    ax.plot([0, 0.5], [0, 0], [0, 0], color="k", linewidth=1)
    ax.plot([0, 0], [0, 0.5], [0, 0], color="k", linewidth=1)
    ax.plot([0, 0], [0, 0], [0, 0.5], color="k", linewidth=1)

    x_axis_line, = ax.plot([], [], [], color="r", linewidth=3, label="Body X")
    y_axis_line, = ax.plot([], [], [], color="g", linewidth=3, label="Body Y")
    z_axis_line, = ax.plot([], [], [], color="b", linewidth=3, label="Body Z")
    traj_line, = ax.plot([], [], [], color="tab:orange", linewidth=1.5, alpha=0.9, label="Trajectory")
    pos_dot, = ax.plot([], [], [], marker="o", color="black", markersize=6)
    ax.legend(loc="upper left")
    set_axes_equal_3d(ax, np.zeros(3), args.view_radius)

    traj = deque(maxlen=max(args.trail, 10))

    last_t = None
    last_host_t = None
    last_plot_t = 0.0
    min_plot_period = 1.0 / max(args.plot_rate, 1.0)
    sample_idx = 0

    print(f"Listening IMU from {args.ip}:{args.port}")
    print(f"Calibration source: {args.calib_source}, dt source: {args.dt_source}")
    print("Close the plot window to stop.")

    try:
        while plt.fignum_exists(fig.number):
            imu = None
            drained = 0
            # Drain socket buffer and keep only the freshest IMU sample.
            while drained < args.max_drain:
                try:
                    payload, (src_ip, _src_port) = sock.recvfrom(65535)
                except BlockingIOError:
                    break
                if src_ip != args.ip:
                    drained += 1
                    continue
                parsed = parse_imu_from_payload(payload)
                if parsed is not None:
                    imu = parsed
                drained += 1

            if imu is None:
                plt.pause(0.001)
                continue

            now = time.time()

            gyro_corr, accel_corr = corrected_imu(imu, calib, user_gyro_bias, user_acc_bias)
            if args.dt_source == "sensor":
                t_cur = sensor_clock.update(imu.get("sensor_time_sod"))
                if t_cur is None:
                    t_cur = now
            else:
                t_cur = now

            if last_t is not None:
                dt = t_cur - last_t
                if dt <= 0.0 or dt > 0.5:
                    dt = (now - last_host_t) if last_host_t is not None else 0.0
                ahrs.update(gyro_corr, accel_corr, dt)
                update_navigation(
                    nav,
                    ahrs.q,
                    accel_corr,
                    gyro_corr,
                    dt,
                    args.zupt_mode,
                    args.zupt_acc_thresh,
                    args.zupt_gyro_thresh,
                )
            last_t = t_cur
            last_host_t = now

            traj.append(nav.pos_m.copy())
            sample_idx += 1

            if now - last_plot_t < min_plot_period:
                plt.pause(0.001)
                continue
            if sample_idx % max(args.render_every, 1) != 0:
                plt.pause(0.001)
                continue
            last_plot_t = now

            rot = quat_to_rotmat(ahrs.q)
            p = nav.pos_m
            a_len = args.axis_len
            ex = p + rot @ np.array([a_len, 0.0, 0.0], dtype=np.float64)
            ey = p + rot @ np.array([0.0, a_len, 0.0], dtype=np.float64)
            ez = p + rot @ np.array([0.0, 0.0, a_len], dtype=np.float64)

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
            roll, pitch, yaw = quat_to_euler_deg(ahrs.q)
            ax.set_title(
                f"RPY=({roll:+.1f}, {pitch:+.1f}, {yaw:+.1f}) deg | "
                f"XYZ=({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}) m"
            )
            plt.pause(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()


if __name__ == "__main__":
    main()
