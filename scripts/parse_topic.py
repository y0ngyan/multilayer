#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rosbag
import sys
import argparse

def filter_rosbag_file(input_path, output_path, topics_to_keep):
    """
    从输入的rosbag文件中读取消息，如果消息的话题在指定列表中，
    就将其写入到输出的rosbag文件中。
    """
    
    # 为了更高效地查询，将列表转换为集合（set）
    topics_set = set(topics_to_keep)
    
    total_messages = 0
    written_messages = 0

    print("正在打开输入文件: {}".format(input_path))
    print("将要创建输出文件: {}".format(output_path))
    print("只保留以下话题:")
    for topic in topics_to_keep:
        print("  - {}".format(topic))
    print("\n处理中...")

    try:
        # 使用'with'语句可以确保文件在使用后被正确关闭
        with rosbag.Bag(input_path, 'r') as input_bag:
            # 优化1: 只读取指定话题的消息，而不是所有消息
            total_messages = sum(input_bag.get_message_count(topic) for topic in topics_to_keep if topic in input_bag.get_type_and_topic_info()[1])
            
            with rosbag.Bag(output_path, 'w') as output_bag:
                # 优化2: 直接读取指定话题，避免遍历所有消息
                for i, (topic, msg, t) in enumerate(input_bag.read_messages(topics=topics_to_keep)):
                    # 直接写入，无需再次检查话题
                    output_bag.write(topic, msg, t)
                    written_messages += 1
                    
                    # 优化3: 减少进度更新频率
                    if i % 100 == 0 or i == total_messages - 1:
                        progress = (i + 1) / float(total_messages) * 100 if total_messages > 0 else 100
                        sys.stdout.write("\r  进度: {:.2f}% (已处理 {} / {} 条消息)".format(progress, i + 1, total_messages))
                        sys.stdout.flush()

    except Exception as e:
        print("\n发生错误: {}".format(e))
        return

    print("\n\n处理完成！")
    print("=" * 30)
    print("总共处理了 {} 条消息。".format(total_messages))
    print("写入了 {} 条消息到新的bag文件 '{}'。".format(written_messages, output_path))


if __name__ == '__main__':
    # --- 定义需要保留的话题 ---
    TOPICS_TO_KEEP = [
        '/tesse/depth_cam/mono/image_raw',
        '/tesse/odom',
        '/tf',
        '/tf_static'
    ]

    # --- 设置命令行参数解析 ---
    parser = argparse.ArgumentParser(description="使用Python脚本过滤rosbag文件，只保留指定的话题。")
    parser.add_argument('input_bag', help='需要被过滤的输入rosbag文件路径。')
    parser.add_argument('output_bag', help='过滤后生成的新rosbag文件路径。')
    
    args = parser.parse_args()

    # --- 调用主函数 ---
    filter_rosbag_file(args.input_bag, args.output_bag, TOPICS_TO_KEEP)