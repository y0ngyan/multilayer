#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import argparse
import cv2
import rosbag
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
from tqdm import tqdm # 用于显示美观的进度条
import numpy as np

def extract_images(bag_file, output_dir, image_topic, encoding='mono8'):
    """
    直接从rosbag文件中提取指定话题的图像并保存。

    :param bag_file: rosbag文件的路径。
    :param output_dir: 保存图像的目录。
    :param image_topic: 图像话题的名称。
    :param encoding: 目标图像编码 ('mono8', 'bgr8', etc.)
    """
    print("正在处理rosbag文件: {}".format(bag_file))
    print("图像话题: {}".format(image_topic))
    print("输出目录: {}".format(output_dir))

    # 检查输出目录是否存在，如果不存在则创建
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print("已创建目录: {}".format(output_dir))

    # 初始化CvBridge
    bridge = CvBridge()
    count = 0

    # 使用 with 语句打开rosbag文件，确保最后能正确关闭
    with rosbag.Bag(bag_file, 'r') as bag:
        # 获取指定话题的消息总数以用于进度条
        total_messages = bag.get_message_count(topic_filters=[image_topic])
        if total_messages == 0:
            print("错误: 在rosbag中未找到话题 '{}'".format(image_topic))
            return
        
        print("发现 {} 帧图像，开始提取...".format(total_messages))

        # 使用tqdm创建进度条
        pbar = tqdm(total=total_messages, unit='images')
        
        # 遍历bag文件中指定话题的消息
        # read_messages会返回一个生成器(topic, msg, t)
        for topic, msg, t in bag.read_messages(topics=[image_topic]):
            try:
                # 获取图像的原始编码格式
                original_encoding = msg.encoding
                
                # 根据图像类型选择合适的处理方式
                if '32FC1' in original_encoding:
                    # 对于深度图像，使用passthrough保留原始数据
                    cv_image = bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
                    
                    # 归一化深度图像以便可视化和保存
                    # 找出最小和最大深度值（忽略无效值）
                    depth_array = cv_image.copy()
                    mask = np.isfinite(depth_array)
                    if mask.any():
                        min_val = np.min(depth_array[mask])
                        max_val = np.max(depth_array[mask])
                        
                        # 归一化到0-255范围
                        if max_val > min_val:
                            cv_image = 255 * (depth_array - min_val) / (max_val - min_val)
                            
                        # 替换无效值为0
                        cv_image[~mask] = 0
                        
                        # 转换为8位格式以便保存
                        cv_image = cv_image.astype(np.uint8)
                    else:
                        # 如果全是无效值，创建全黑图像
                        cv_image = np.zeros(cv_image.shape, dtype=np.uint8)
                else:
                    # 对于其他类型图像，使用指定的编码方式
                    cv_image = bridge.imgmsg_to_cv2(msg, desired_encoding=encoding)
            except CvBridgeError as e:
                print("CvBridge Error: {}".format(e))
                continue

            # 构建文件名，例如：frame_00000.png
            image_filename = os.path.join(output_dir, "frame_{:05d}.png".format(count))
            
            # 保存图像
            cv2.imwrite(image_filename, cv_image)
            count += 1
            pbar.update(1) # 更新进度条

    pbar.close()
    print("\n提取完成！总共保存了 {} 张图片到 '{}' 目录。".format(count, output_dir))


if __name__ == '__main__':
    # 使用argparse来处理命令行参数，使脚本更灵活
    parser = argparse.ArgumentParser(description='从rosbag文件中直接提取图像序列。')
    parser.add_argument('--bagfile','-b', required=True, help='输入的rosbag文件路径。')
    parser.add_argument('--topic','-t', default='/tesse/left_cam/rgb/image_raw', help='要提取的图像话题名称。')
    parser.add_argument('--output-dir','-o', default='extracted_images', help='保存图像的输出目录名称。')
    parser.add_argument('--encoding','-e', default='rgb8', help='图像编码格式 (例如: "mono8", "bgr8", "rgb8")。')

    args = parser.parse_args()
    
    # 根据话题名称中的 'mono' 或 'rgb'/'color' 自动判断编码
    # 这是一个小优化，如果用户不指定编码，我们会尝试猜测
    if 'mono' in args.topic and args.encoding == 'mono8':
        print("检测到话题名中含有'mono'，将使用'mono8'编码。")
        chosen_encoding = 'mono8'
    elif ('rgb' in args.topic or 'color' in args.topic) and args.encoding == 'mono8':
        print("警告: 话题名中可能包含颜色信息，但默认编码是'mono8'。您可能需要使用'--encoding bgr8'。")
        chosen_encoding = 'mono8' # 仍然遵循默认或用户指定
    else:
        chosen_encoding = args.encoding

    # 调用主函数
    extract_images(args.bagfile, args.output_dir, args.topic, chosen_encoding)