#!/usr/bin/env python3
import argparse
import math
import socket
import time
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np

from jt128_imu_live import parse_imu_from_payload
from jt128_live_viewer import FrameAssembler, decode_jt128_packet


def quat_multiply(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    w0, x0, y0, z0 = q
    w1, x1, y1, z1 = r
    return np.array(
        [
            w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
            w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
            w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
            w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
        ],
        dtype=np.float64,
    )


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotate_points_by_quat(xyz: np.ndarray, q_world_from_body: np.ndarray) -> np.ndarray:
    rot = quat_to_rotmat(q_world_from_body)
    return (xyz @ rot.T).astype(np.float32, copy=False)


def quat_to_yaw_deg(q: np.ndarray) -> float:
    w, x, y, z = q
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.degrees(math.atan2(siny_cosp, cosy_cosp))


class MahonyAHRS:
    def __init__(self, kp: float = 1.2, ki: float = 0.05):
        self.kp = kp
        self.ki = ki
        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)  # world <- body
        self.integral = np.zeros(3, dtype=np.float64)

    def update(self, gyro_dps: Tuple[float, float, float], accel_g: Tuple[float, float, float], dt: float):
        if dt <= 0.0 or dt > 0.5:
            return

        gx, gy, gz = [math.radians(v) for v in gyro_dps]
        ax, ay, az = accel_g
        a = np.array([ax, ay, az], dtype=np.float64)
        a_norm = float(np.linalg.norm(a))
        if a_norm < 1e-9:
            return
        a /= a_norm

        q0, q1, q2, q3 = self.q
        # Estimated gravity direction in body frame from quaternion.
        vx = 2.0 * (q1 * q3 - q0 * q2)
        vy = 2.0 * (q0 * q1 + q2 * q3)
        vz = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3

        # Error between measured and estimated gravity.
        ex = (a[1] * vz - a[2] * vy)
        ey = (a[2] * vx - a[0] * vz)
        ez = (a[0] * vy - a[1] * vx)
        err = np.array([ex, ey, ez], dtype=np.float64)

        self.integral += err * (self.ki * dt)
        gyro_corr = np.array([gx, gy, gz], dtype=np.float64) + self.kp * err + self.integral

        q_dot = 0.5 * quat_multiply(self.q, np.array([0.0, *gyro_corr], dtype=np.float64))
        self.q = quat_normalize(self.q + q_dot * dt)


class VoxelMap:
    def __init__(self, voxel_m: float):
        self.voxel_m = voxel_m
        self.cells: Dict[Tuple[int, int, int], Tuple[float, float, float, float]] = {}

    def add(self, xyz: np.ndarray, intensity: np.ndarray):
        if xyz.size == 0:
            return
        idx = np.floor(xyz / self.voxel_m).astype(np.int32)
        for i in range(xyz.shape[0]):
            key = (int(idx[i, 0]), int(idx[i, 1]), int(idx[i, 2]))
            self.cells[key] = (
                float(xyz[i, 0]),
                float(xyz[i, 1]),
                float(xyz[i, 2]),
                float(intensity[i]),
            )

    def as_arrays(self):
        if not self.cells:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        vals = np.array(list(self.cells.values()), dtype=np.float32)
        return vals[:, :3], vals[:, 3]


def sample_points(xyz: np.ndarray, intensity: np.ndarray, max_points: int):
    if xyz.shape[0] <= max_points:
        return xyz, intensity
    idx = np.random.choice(xyz.shape[0], max_points, replace=False)
    return xyz[idx], intensity[idx]


def main():
    parser = argparse.ArgumentParser(
        description="JT128 live mapper: accumulate point clouds with IMU AHRS orientation compensation."
    )
    parser.add_argument("--ip", default="192.168.1.201", help="JT128 source IP")
    parser.add_argument("--port", type=int, default=2368, help="JT128 UDP data port")
    parser.add_argument("--min-dist", type=float, default=0.5, help="Minimum distance in meters")
    parser.add_argument("--max-dist", type=float, default=80.0, help="Maximum distance in meters")
    parser.add_argument("--voxel", type=float, default=0.08, help="Map voxel size in meters")
    parser.add_argument(
        "--max-frame-points",
        type=int,
        default=50000,
        help="Maximum points from one frame used for map update",
    )
    parser.add_argument(
        "--max-plot-points",
        type=int,
        default=120000,
        help="Maximum accumulated points rendered in plot",
    )
    parser.add_argument(
        "--gyro-z-bias",
        type=float,
        default=0.0,
        help="Bias to subtract from IMU Z gyro in deg/s",
    )
    parser.add_argument("--gyro-x-bias", type=float, default=0.0, help="Bias to subtract from IMU X gyro in deg/s")
    parser.add_argument("--gyro-y-bias", type=float, default=0.0, help="Bias to subtract from IMU Y gyro in deg/s")
    parser.add_argument("--ahrs-kp", type=float, default=1.2, help="Mahony proportional gain")
    parser.add_argument("--ahrs-ki", type=float, default=0.05, help="Mahony integral gain")
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", args.port))
    sock.settimeout(0.2)

    frame_assembler = FrameAssembler()
    voxel_map = VoxelMap(voxel_m=args.voxel)
    ahrs = MahonyAHRS(kp=args.ahrs_kp, ki=args.ahrs_ki)

    last_imu_t = None
    last_gyro_dps = np.zeros(3, dtype=np.float64)

    fig, ax = plt.subplots(num="JT128 Live Mapper (Top View)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Waiting for JT128 packets...")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)

    map_scatter = ax.scatter([], [], s=0.8, c=[], cmap="turbo", vmin=0, vmax=255, alpha=0.85)
    frame_scatter = ax.scatter([], [], s=1.2, c="red", alpha=0.5)
    heading_line, = ax.plot([], [], "k-", linewidth=2)

    print("Listening for JT128 packets. Close the plot window to stop.")

    frame_count = 0
    while plt.fignum_exists(fig.number):
        try:
            payload, (src_ip, _src_port) = sock.recvfrom(65535)
        except socket.timeout:
            plt.pause(0.001)
            continue

        if src_ip != args.ip:
            plt.pause(0.001)
            continue

        now = time.time()
        imu = parse_imu_from_payload(payload)
        if imu is not None:
            gyro = np.array(imu["gyro_dps"], dtype=np.float64)
            gyro -= np.array([args.gyro_x_bias, args.gyro_y_bias, args.gyro_z_bias], dtype=np.float64)
            accel = np.array(imu["accel_g"], dtype=np.float64)
            if last_imu_t is not None:
                dt = now - last_imu_t
                ahrs.update((gyro[0], gyro[1], gyro[2]), (accel[0], accel[1], accel[2]), dt)
            last_imu_t = now
            last_gyro_dps = gyro

        blocks = decode_jt128_packet(payload, args.min_dist, args.max_dist)
        frame = frame_assembler.push_blocks(blocks)
        if frame is None:
            plt.pause(0.001)
            continue

        frame_xyz, frame_i = frame
        if frame_xyz.size == 0:
            plt.pause(0.001)
            continue

        frame_xyz, frame_i = sample_points(frame_xyz, frame_i, args.max_frame_points)
        frame_global = rotate_points_by_quat(frame_xyz, ahrs.q)
        voxel_map.add(frame_global, frame_i)
        map_xyz, map_i = voxel_map.as_arrays()

        if map_xyz.shape[0] > args.max_plot_points:
            idx = np.random.choice(map_xyz.shape[0], args.max_plot_points, replace=False)
            draw_map_xyz = map_xyz[idx]
            draw_map_i = map_i[idx]
        else:
            draw_map_xyz = map_xyz
            draw_map_i = map_i

        map_scatter.set_offsets(draw_map_xyz[:, :2] if draw_map_xyz.size else np.zeros((0, 2)))
        map_scatter.set_array(draw_map_i if draw_map_i.size else np.zeros((0,), dtype=np.float32))
        frame_scatter.set_offsets(frame_global[:, :2] if frame_global.size else np.zeros((0, 2)))

        # Heading arrow: body +Y axis projected to map plane.
        heading = quat_to_rotmat(ahrs.q) @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
        heading_xy = heading[:2]
        n_xy = np.linalg.norm(heading_xy)
        if n_xy > 1e-9:
            heading_xy = heading_xy / n_xy
        hx = float(heading_xy[0] * 2.0)
        hy = float(heading_xy[1] * 2.0)
        heading_line.set_data([0.0, hx], [0.0, hy])

        frame_count += 1
        yaw_deg = quat_to_yaw_deg(ahrs.q)
        ax.set_title(
            f"JT128 map | frame={frame_count} | map_pts={map_xyz.shape[0]} | "
            f"yaw={yaw_deg:.1f} deg | gyro[dps]=({last_gyro_dps[0]:+.3f},"
            f"{last_gyro_dps[1]:+.3f},{last_gyro_dps[2]:+.3f})"
        )

        # Keep axes centered around origin with dynamic range.
        if map_xyz.shape[0] > 0:
            max_r = max(10.0, float(np.max(np.linalg.norm(map_xyz[:, :2], axis=1))) + 2.0)
        else:
            max_r = 10.0
        ax.set_xlim(-max_r, max_r)
        ax.set_ylim(-max_r, max_r)

        plt.pause(0.001)

    sock.close()


if __name__ == "__main__":
    main()
