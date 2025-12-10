#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
trim_rosbag_tail.py

功能：根据时间裁剪 rosbag，删除最后 N 秒内的所有消息。
依赖：rosbag（ROS 1），需要在已 source 对应 ROS 环境后运行。

用法示例：
    python trim_rosbag_tail.py \
        --input /media/yy/YY2号/MRdatasets/datasets/zonghe_2024-12-25-16-50-07.bag \
        --output zonghe_2024-12-25-16-50-07_trimmed.bag \
        --cut-seconds 2.0
"""

from __future__ import print_function
import argparse
import os

import rosbag
import rospy


def main():
    parser = argparse.ArgumentParser(
        description="删除 rosbag 最后 N 秒数据（按时间裁剪）。"
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="输入 bag 文件路径"
    )
    parser.add_argument(
        "--output", "-o", required=True,
        help="输出 bag 文件路径（不会覆盖原始 bag，建议使用新文件名）"
    )
    parser.add_argument(
        "--cut-seconds", "-c", type=float, required=True,
        help="要从结尾删除的时间长度（秒），例如 1.0 表示删除最后 1 秒"
    )
    args = parser.parse_args()

    in_path = args.input
    out_path = args.output
    cut_seconds = args.cut_seconds

    if not os.path.isfile(in_path):
        print("输入 bag 文件不存在：{}".format(in_path))
        return

    if cut_seconds <= 0.0:
        print("cut-seconds 必须为正数。当前={}".format(cut_seconds))
        return

    print("输入 bag: {}".format(in_path))
    print("输出 bag: {}".format(out_path))
    print("从结尾裁剪: {} 秒".format(cut_seconds))

    # 打开输入 bag，先获取起止时间
    with rosbag.Bag(in_path, "r") as in_bag:
        start_time = in_bag.get_start_time()
        end_time = in_bag.get_end_time()

        duration = end_time - start_time
        print("原始 bag 起始时间: {:.6f}".format(start_time))
        print("原始 bag 结束时间: {:.6f}".format(end_time))
        print("原始时长: {:.3f} 秒".format(duration))

        if cut_seconds >= duration:
            print("警告：要裁剪的时长 >= bag 总时长，结果将为空 bag，操作已取消。")
            return

        # 计算保留的最大时间戳（小于该时间戳的消息会被保留）
        keep_until = end_time - cut_seconds
        print("保留区间: [{:.6f}, {:.6f})".format(start_time, keep_until))

        # 写新 bag
        # 注意：如果 output 与 input 相同会有风险，强制要求不相同
        if os.path.abspath(in_path) == os.path.abspath(out_path):
            print("输出路径不能与输入路径相同，请指定新的 bag 文件名。")
            return

        # 如果输出文件已存在，给个提示（避免无意覆盖）
        if os.path.exists(out_path):
            print("警告：输出文件已存在，将被覆盖：{}".format(out_path))
            os.remove(out_path)

        with rosbag.Bag(out_path, "w") as out_bag:
            count_in = 0
            count_keep = 0
            for topic, msg, t in in_bag.read_messages():
                count_in += 1
                # t 为 rospy.Time
                if t.to_sec() < keep_until:
                    out_bag.write(topic, msg, t)
                    count_keep += 1

            print("总消息数: {}".format(count_in))
            print("保留消息: {}".format(count_keep))
            print("删除消息: {}".format(count_in - count_keep))

    print("完成裁剪，新 bag 已生成：{}".format(out_path))


if __name__ == "__main__":
    main()