#!/usr/bin/env python3
import argparse
import socket
import struct
import time
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np


# JT128 Appendix A channel design offsets (degrees), channel index 1..128.
JT128_CHANNEL_OFFSETS_DEG = np.array(
    [
        (-1.08, -4.43),  # ch1
        (-9.71, -3.50),  # ch2
        (-1.09, -2.55),  # ch3
        (-9.71, -1.65),  # ch4
        (-1.10, -0.75),  # ch5
        (-9.72, 0.13),  # ch6
        (-1.12, 0.99),  # ch7
        (-9.73, 1.85),  # ch8
        (2.69, 2.64),  # ch9
        (11.33, 3.46),  # ch10
        (2.68, 4.29),  # ch11
        (11.34, 5.09),  # ch12
        (2.68, 5.91),  # ch13
        (11.36, 6.69),  # ch14
        (2.68, 7.49),  # ch15
        (11.39, 8.25),  # ch16
        (-1.19, 9.08),  # ch17
        (-9.92, 9.84),  # ch18
        (-1.21, 10.59),  # ch19
        (-9.98, 11.34),  # ch20
        (-1.22, 12.08),  # ch21
        (-10.04, 12.81),  # ch22
        (-1.24, 13.54),  # ch23
        (-10.11, 14.26),  # ch24
        (2.50, 15.11),  # ch25
        (11.47, 15.83),  # ch26
        (2.51, 16.53),  # ch27
        (11.56, 17.23),  # ch28
        (2.52, 17.93),  # ch29
        (11.65, 18.62),  # ch30
        (2.54, 19.31),  # ch31
        (11.75, 19.99),  # ch32
        (-1.33, 20.71),  # ch33
        (-10.60, 21.38),  # ch34
        (-1.35, 22.07),  # ch35
        (-10.71, 22.73),  # ch36
        (-1.37, 23.42),  # ch37
        (-10.84, 24.07),  # ch38
        (-1.39, 24.76),  # ch39
        (-10.97, 25.40),  # ch40
        (2.64, 26.06),  # ch41
        (12.39, 26.73),  # ch42
        (2.67, 27.39),  # ch43
        (12.55, 28.05),  # ch44
        (2.70, 28.71),  # ch45
        (12.71, 29.35),  # ch46
        (2.73, 30.02),  # ch47
        (12.89, 30.66),  # ch48
        (-1.51, 31.37),  # ch49
        (-11.77, 32.05),  # ch50
        (-1.54, 32.68),  # ch51
        (-11.96, 33.34),  # ch52
        (-1.57, 33.99),  # ch53
        (-12.15, 34.63),  # ch54
        (-1.60, 35.29),  # ch55
        (-12.36, 35.92),  # ch56
        (2.94, 36.56),  # ch57
        (13.96, 37.23),  # ch58
        (2.98, 37.86),  # ch59
        (14.21, 38.51),  # ch60
        (3.04, 39.15),  # ch61
        (14.48, 39.79),  # ch62
        (3.09, 40.45),  # ch63
        (14.76, 41.07),  # ch64
        (-1.77, 41.78),  # ch65
        (-13.62, 42.47),  # ch66
        (-1.80, 43.08),  # ch67
        (-13.91, 43.75),  # ch68
        (-1.85, 44.37),  # ch69
        (-14.22, 45.02),  # ch70
        (-1.89, 45.67),  # ch71
        (-14.55, 46.29),  # ch72
        (3.44, 46.93),  # ch73
        (16.55, 47.65),  # ch74
        (3.53, 48.23),  # ch75
        (16.98, 48.91),  # ch76
        (3.62, 49.53),  # ch77
        (17.43, 50.18),  # ch78
        (3.72, 50.82),  # ch79
        (17.92, 51.44),  # ch80
        (-2.14, 52.17),  # ch81
        (-16.65, 52.84),  # ch82
        (-2.20, 53.47),  # ch83
        (-17.16, 54.11),  # ch84
        (-2.26, 54.78),  # ch85
        (-17.70, 55.38),  # ch86
        (-2.33, 56.09),  # ch87
        (-18.30, 56.66),  # ch88
        (4.37, 57.36),  # ch89
        (21.24, 58.11),  # ch90
        (4.54, 58.68),  # ch91
        (22.06, 59.37),  # ch92
        (4.73, 60.00),  # ch93
        (22.96, 60.64),  # ch94
        (4.93, 61.33),  # ch95
        (23.96, 61.90),  # ch96
        (-2.77, 62.71),  # ch97
        (-22.52, 63.44),  # ch98
        (-2.88, 64.06),  # ch99
        (-23.61, 64.72),  # ch100
        (-3.01, 65.41),  # ch101
        (-24.83, 66.00),  # ch102
        (-3.15, 66.78),  # ch103
        (-26.20, 67.29),  # ch104
        (6.43, 68.10),  # ch105
        (32.52, 69.12),  # ch106
        (6.87, 69.49),  # ch107
        (34.78, 70.36),  # ch108
        (7.39, 70.89),  # ch109
        (37.40, 71.58),  # ch110
        (8.01, 72.32),  # ch111
        (40.46, 72.77),  # ch112
        (-4.25, 73.88),  # ch113
        (-41.40, 75.22),  # ch114
        (-4.60, 75.36),  # ch115
        (-45.72, 76.40),  # ch116
        (-5.04, 76.87),  # ch117
        (-50.95, 77.51),  # ch118
        (-5.61, 78.41),  # ch119
        (-57.28, 78.51),  # ch120
        (26.63, 79.62),  # ch121
        (31.42, 81.04),  # ch122
        (38.15, 82.40),  # ch123
        (47.90, 83.64),  # ch124
        (-6.32, 85.36),  # ch125
        (-0.86, 87.02),  # ch126
        (18.19, 88.64),  # ch127
        (117.30, 88.99),  # ch128
    ],
    dtype=np.float32,
)


@dataclass
class ParsedBlock:
    azimuth_deg: float
    xyz: np.ndarray
    intensity: np.ndarray


def decode_jt128_packet(payload: bytes, min_dist_m: float, max_dist_m: float):
    # Expected point-cloud UDP payload length for JT128 is 1100 bytes.
    if len(payload) < 70:
        return []
    if payload[0] != 0xEE or payload[1] != 0xFF:
        return []

    channel_num = payload[6]
    block_num = payload[7]
    if channel_num <= 0 or block_num <= 0:
        return []

    dis_unit_mm = payload[9]  # Usually 4 (mm)
    flags = payload[11]
    bytes_per_channel = 4 if (flags & 0x20) else 3
    distance_scale_m = dis_unit_mm / 1000.0

    offset = 12
    blocks = []
    h_off = JT128_CHANNEL_OFFSETS_DEG[:, 0]
    v_off = JT128_CHANNEL_OFFSETS_DEG[:, 1]

    for _ in range(block_num):
        needed = 2 + channel_num * bytes_per_channel
        if offset + needed > len(payload):
            break

        az_raw = struct.unpack_from("<H", payload, offset)[0]
        offset += 2
        azimuth_deg = az_raw * 0.01

        block_xyz = []
        block_i = []
        for ch in range(min(channel_num, 128)):
            dist_raw = struct.unpack_from("<H", payload, offset)[0]
            refl = payload[offset + 2]
            offset += bytes_per_channel

            if dist_raw == 0:
                continue

            dist_m = dist_raw * distance_scale_m
            if dist_m < min_dist_m or dist_m > max_dist_m:
                continue

            az_deg = azimuth_deg + h_off[ch]
            el_deg = v_off[ch]
            az = np.deg2rad(az_deg)
            el = np.deg2rad(el_deg)

            # Y axis is 0 deg in JT128 docs; clockwise azimuth is positive.
            x = dist_m * np.sin(az) * np.cos(el)
            y = dist_m * np.cos(az) * np.cos(el)
            z = dist_m * np.sin(el)
            block_xyz.append((x, y, z))
            block_i.append(refl)

        if block_xyz:
            blocks.append(
                ParsedBlock(
                    azimuth_deg=azimuth_deg,
                    xyz=np.asarray(block_xyz, dtype=np.float32),
                    intensity=np.asarray(block_i, dtype=np.float32),
                )
            )

    return blocks


class FrameAssembler:
    def __init__(self):
        self.prev_az = None
        self.xyz = []
        self.intensity = []

    def push_blocks(self, blocks):
        finished = None
        for block in blocks:
            # Frame boundary: azimuth wrapped around 360 -> 0.
            if self.prev_az is not None and self.prev_az > 300.0 and block.azimuth_deg < 60.0:
                if self.xyz:
                    finished = (
                        np.vstack(self.xyz),
                        np.concatenate(self.intensity),
                    )
                self.xyz = []
                self.intensity = []

            self.xyz.append(block.xyz)
            self.intensity.append(block.intensity)
            self.prev_az = block.azimuth_deg

        return finished


def main():
    parser = argparse.ArgumentParser(description="Live JT128 point cloud viewer (UDP -> 3D scatter).")
    parser.add_argument("--ip", default="192.168.1.201", help="JT128 source IP")
    parser.add_argument("--port", type=int, default=2368, help="UDP data port")
    parser.add_argument("--min-dist", type=float, default=0.5, help="Minimum distance in meters")
    parser.add_argument("--max-dist", type=float, default=80.0, help="Maximum distance in meters")
    parser.add_argument("--max-points", type=int, default=50000, help="Max points drawn per frame")
    parser.add_argument("--point-size", type=float, default=1.0, help="Scatter point size")
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", args.port))
    sock.settimeout(0.2)

    fig = plt.figure("JT128 Live Viewer")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("Waiting for JT128 packets...")

    r = args.max_dist
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    ax.set_zlim(-5, r)
    ax.set_box_aspect((1, 1, 0.8))
    scatter = ax.scatter([], [], [], s=args.point_size, c=[], cmap="turbo", vmin=0, vmax=255)
    colorbar = fig.colorbar(scatter, ax=ax, pad=0.1)
    colorbar.set_label("Reflectivity")

    assembler = FrameAssembler()
    last_frame_t = time.time()
    frame_idx = 0

    print(f"Listening {args.ip}:{args.port} ... close the plot window to stop.")

    while plt.fignum_exists(fig.number):
        try:
            payload, (src_ip, _src_port) = sock.recvfrom(65535)
        except socket.timeout:
            plt.pause(0.001)
            continue

        if src_ip != args.ip:
            plt.pause(0.001)
            continue

        blocks = decode_jt128_packet(payload, args.min_dist, args.max_dist)
        frame = assembler.push_blocks(blocks)

        if frame is not None:
            xyz, intensity = frame
            if xyz.shape[0] == 0:
                plt.pause(0.001)
                continue

            if xyz.shape[0] > args.max_points:
                idx = np.random.choice(xyz.shape[0], args.max_points, replace=False)
                xyz = xyz[idx]
                intensity = intensity[idx]

            scatter._offsets3d = (xyz[:, 0], xyz[:, 1], xyz[:, 2])
            scatter.set_array(intensity)

            now = time.time()
            fps = 1.0 / max(now - last_frame_t, 1e-6)
            last_frame_t = now
            frame_idx += 1
            ax.set_title(f"JT128 live cloud | frame {frame_idx} | {xyz.shape[0]} pts | {fps:.1f} FPS")

        plt.pause(0.001)

    sock.close()


if __name__ == "__main__":
    main()
