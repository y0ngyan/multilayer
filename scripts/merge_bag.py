import rosbag
import sys
import os
import heapq

def merge_bags_streaming(output_bag_path, input_bag_paths):
    """
    使用流式合并，避免将所有消息加载到内存中
    """
    print(f"合并输入 bag 文件到: {output_bag_path}")
    
    # 打开所有输入bag文件的迭代器
    bag_iterators = []
    
    for bag_path in input_bag_paths:
        if not os.path.exists(bag_path):
            print(f"警告：找不到文件 {bag_path}，已跳过。")
            continue
            
        print(f"正在打开: {bag_path}")
        try:
            bag = rosbag.Bag(bag_path, 'r')
            iterator = bag.read_messages()
            try:
                first_msg = next(iterator)
                # (timestamp, topic, msg, t, bag_object, iterator)
                bag_iterators.append((first_msg[2], first_msg[0], first_msg[1], first_msg[2], bag, iterator))
            except StopIteration:
                bag.close()
        except rosbag.ROSBagException as e:
            print(f"错误：无法读取 bag 文件 {bag_path}: {e}")
    
    # 使用堆排序进行流式合并
    heapq.heapify(bag_iterators)
    
    message_count = 0
    with rosbag.Bag(output_bag_path, 'w') as outbag:
        while bag_iterators:
            # 取出时间戳最小的消息
            timestamp, topic, msg, t, bag_obj, iterator = heapq.heappop(bag_iterators)
            
            # 写入消息
            outbag.write(topic, msg, t)
            message_count += 1
            
            # 显示进度
            if message_count % 1000 == 0:
                print(f"\r  已处理: {message_count} 条消息", end='')
                sys.stdout.flush()
            
            # 尝试从同一个bag获取下一条消息
            try:
                next_msg = next(iterator)
                heapq.heappush(bag_iterators, (next_msg[2], next_msg[0], next_msg[1], next_msg[2], bag_obj, iterator))
            except StopIteration:
                # 这个bag已经读完，关闭它
                bag_obj.close()
    
    print(f"\n合并完成！总共处理了 {message_count} 条消息。")

def merge_bags(output_bag_path, input_bag_paths):
    """
    原有的内存合并方式，添加内存检查
    """
    print(f"合并输入 bag 文件到: {output_bag_path}")
    
    # 收集所有消息并按时间戳排序
    all_messages = []
    total_size = 0
    
    for bag_path in input_bag_paths:
        if not os.path.exists(bag_path):
            print(f"警告：找不到文件 {bag_path}，已跳过。")
            continue
            
        # 检查文件大小
        file_size = os.path.getsize(bag_path)
        total_size += file_size
        print(f"正在读取: {bag_path} (大小: {file_size / (1024*1024):.1f} MB)")
        
        # 如果总大小超过1GB，建议使用流式合并
        if total_size > 1024 * 1024 * 1024:  # 1GB
            print("警告：文件总大小较大，建议使用流式合并以避免内存不足")
            return merge_bags_streaming(output_bag_path, input_bag_paths)
        
        try:
            with rosbag.Bag(bag_path, 'r') as inbag:
                for topic, msg, t in inbag.read_messages():
                    all_messages.append((topic, msg, t))
        except rosbag.ROSBagException as e:
            print(f"错误：无法读取 bag 文件 {bag_path}: {e}")
            return
    
    # 按时间戳排序
    print("正在按时间戳排序...")
    all_messages.sort(key=lambda x: x[2])
    
    # 写入合并后的bag
    print("正在写入合并后的bag文件...")
    with rosbag.Bag(output_bag_path, 'w') as outbag:
        for i, (topic, msg, t) in enumerate(all_messages):
            outbag.write(topic, msg, t)
            
            # 显示进度
            if i % 1000 == 0 or i == len(all_messages) - 1:
                progress = (i + 1) / len(all_messages) * 100
                print(f"\r  进度: {progress:.1f}% ({i + 1}/{len(all_messages)})", end='')
                sys.stdout.flush()
    
    print(f"\n合并完成！总共处理了 {len(all_messages)} 条消息。")

if __name__ == '__main__':
    if len(sys.argv) < 4:
        print("用法: python merge_bag.py <输出bag文件名> <输入bag1> <输入bag2> ...")
        print("示例: python merge_bag.py merged.bag part1.bag part2.bag")
        sys.exit(1)

    output_bag = sys.argv[1]
    input_bags = sys.argv[2:]

    merge_bags(output_bag, input_bags)