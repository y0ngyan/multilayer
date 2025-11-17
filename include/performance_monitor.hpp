/**
 * @file performance_monitor.hpp
 * @brief 性能监控工具 - 用于测量前后端处理时间，判断是否需要双线程
 * @author AI Assistant
 * @date 2025-10-12
 * 
 * 使用方法：
 * 1. 在 pointcloud_multilayer_node.cpp 中 #include "performance_monitor.hpp"
 * 2. 创建全局实例：PerformanceMonitor g_perf_monitor;
 * 3. 在回调函数中调用 recordFrame()
 */

#pragma once

#include <ros/ros.h>
#include <vector>
#include <numeric>
#include <algorithm>

class PerformanceMonitor {
public:
    PerformanceMonitor(double sensor_freq_hz = 10.0) 
        : sensor_interval_ms_(1000.0 / sensor_freq_hz) {
        reset();
    }
    
    /**
     * @brief 记录一帧的处理时间
     * @param t_frontend_ms 前端处理时间（毫秒）
     * @param t_backend_ms 后端处理时间（毫秒）
     */
    void recordFrame(double t_frontend_ms, double t_backend_ms) {
        frontend_times_.push_back(t_frontend_ms);
        backend_times_.push_back(t_backend_ms);
        total_times_.push_back(t_frontend_ms + t_backend_ms);
        frame_count_++;
        
        // 每100帧输出一次统计信息
        if (frame_count_ % 100 == 0) {
            printStats();
        }
    }
    
    /**
     * @brief 打印详细的性能统计
     */
    void printStats() {
        if (frontend_times_.empty()) {
            ROS_WARN("No performance data collected yet!");
            return;
        }
        
        // 计算统计量
        Stats front_stats = calculateStats(frontend_times_);
        Stats back_stats = calculateStats(backend_times_);
        Stats total_stats = calculateStats(total_times_);
        
        // 打印分隔线
        ROS_INFO("╔════════════════════════════════════════════════════════════════╗");
        ROS_INFO("║          Performance Analysis Report (Last %4d frames)         ║", 
                 (int)frontend_times_.size());
        ROS_INFO("╠════════════════════════════════════════════════════════════════╣");
        
        // 前端统计
        ROS_INFO("║ Frontend Processing:                                           ║");
        ROS_INFO("║   Average:  %6.2f ms  |  Min: %6.2f ms  |  Max: %6.2f ms     ║", 
                 front_stats.avg, front_stats.min, front_stats.max);
        ROS_INFO("║   StdDev:   %6.2f ms  |  Median: %6.2f ms                    ║", 
                 front_stats.std_dev, front_stats.median);
        
        ROS_INFO("╟────────────────────────────────────────────────────────────────╢");
        
        // 后端统计
        ROS_INFO("║ Backend Processing (Map Update):                               ║");
        ROS_INFO("║   Average:  %6.2f ms  |  Min: %6.2f ms  |  Max: %6.2f ms     ║", 
                 back_stats.avg, back_stats.min, back_stats.max);
        ROS_INFO("║   StdDev:   %6.2f ms  |  Median: %6.2f ms                    ║", 
                 back_stats.std_dev, back_stats.median);
        
        ROS_INFO("╟────────────────────────────────────────────────────────────────╢");
        
        // 总时间统计
        ROS_INFO("║ Total Processing Time:                                         ║");
        ROS_INFO("║   Average:  %6.2f ms  |  Min: %6.2f ms  |  Max: %6.2f ms     ║", 
                 total_stats.avg, total_stats.min, total_stats.max);
        ROS_INFO("║   StdDev:   %6.2f ms  |  Median: %6.2f ms                    ║", 
                 total_stats.std_dev, total_stats.median);
        
        ROS_INFO("╟────────────────────────────────────────────────────────────────╢");
        
        // 系统性能分析
        double max_fps = 1000.0 / total_stats.avg;
        double ratio = total_stats.avg / sensor_interval_ms_;
        
        ROS_INFO("║ System Performance:                                            ║");
        ROS_INFO("║   Max achievable frame rate:  %5.1f Hz                          ║", max_fps);
        ROS_INFO("║   Sensor frame rate:           %5.1f Hz (%5.1f ms interval)      ║", 
                 1000.0/sensor_interval_ms_, sensor_interval_ms_);
        ROS_INFO("║   Processing / Interval ratio: %5.2f                           ║", ratio);
        
        ROS_INFO("╟────────────────────────────────────────────────────────────────╢");
        
        // 决策建议
        ROS_INFO("║ Decision Recommendation:                                       ║");
        
        if (total_stats.avg < sensor_interval_ms_ * 0.7) {
            // 处理速度很快
            ROS_INFO("║   ✓ SINGLE-THREAD SUFFICIENT                                   ║");
            ROS_INFO("║   → Current processing is fast enough (%.0f%% of sensor rate)   ║", 
                     ratio * 100);
            ROS_INFO("║   → Focus on LATENCY OPTIMIZATION if needed                   ║");
            ROS_INFO("║   → Dual-threading NOT necessary                              ║");
        } else if (total_stats.avg < sensor_interval_ms_ * 0.95) {
            // 处理速度接近极限
            ROS_INFO("║   ⚡ BORDERLINE CASE                                           ║");
            ROS_INFO("║   → Processing close to sensor rate (%.0f%%)                   ║", 
                     ratio * 100);
            ROS_INFO("║   → System may drop frames under peak load                    ║");
            ROS_INFO("║   → Consider DUAL-THREADING for robustness                    ║");
            ROS_INFO("║   → Or OPTIMIZE ALGORITHM to reduce processing time           ║");
        } else {
            // 处理速度慢于传感器
            ROS_INFO("║   ⚠️  PROCESSING SLOWER THAN SENSOR RATE                       ║");
            ROS_INFO("║   → Average processing: %.1f ms > Sensor interval: %.1f ms    ║", 
                     total_stats.avg, sensor_interval_ms_);
            ROS_INFO("║   → Expected frame drop rate: ~%.0f%%                          ║", 
                     (1.0 - sensor_interval_ms_/total_stats.avg) * 100);
            ROS_INFO("║   → STRONGLY RECOMMEND:                                        ║");
            ROS_INFO("║       1. DUAL-THREADING (improves throughput)                 ║");
            ROS_INFO("║       2. ALGORITHM OPTIMIZATION (reduces latency)             ║");
        }
        
        ROS_INFO("╚════════════════════════════════════════════════════════════════╝");
        
        // 重置缓冲区（保留最近100帧的滑动窗口）
        if (frontend_times_.size() > 100) {
            frontend_times_.erase(frontend_times_.begin(), frontend_times_.end() - 100);
            backend_times_.erase(backend_times_.begin(), backend_times_.end() - 100);
            total_times_.erase(total_times_.begin(), total_times_.end() - 100);
        }
    }
    
    /**
     * @brief 重置所有统计数据
     */
    void reset() {
        frontend_times_.clear();
        backend_times_.clear();
        total_times_.clear();
        frame_count_ = 0;
    }
    
    /**
     * @brief 获取当前帧数
     */
    int getFrameCount() const { return frame_count_; }
    
private:
    struct Stats {
        double avg = 0;
        double median = 0;
        double min = 0;
        double max = 0;
        double std_dev = 0;
    };
    
    Stats calculateStats(const std::vector<double>& data) {
        Stats stats;
        
        if (data.empty()) return stats;
        
        // 平均值
        stats.avg = std::accumulate(data.begin(), data.end(), 0.0) / data.size();
        
        // 最小值和最大值
        stats.min = *std::min_element(data.begin(), data.end());
        stats.max = *std::max_element(data.begin(), data.end());
        
        // 中位数
        std::vector<double> sorted_data = data;
        std::sort(sorted_data.begin(), sorted_data.end());
        size_t mid = sorted_data.size() / 2;
        if (sorted_data.size() % 2 == 0) {
            stats.median = (sorted_data[mid-1] + sorted_data[mid]) / 2.0;
        } else {
            stats.median = sorted_data[mid];
        }
        
        // 标准差
        double variance = 0;
        for (double val : data) {
            variance += (val - stats.avg) * (val - stats.avg);
        }
        stats.std_dev = std::sqrt(variance / data.size());
        
        return stats;
    }
    
    std::vector<double> frontend_times_;
    std::vector<double> backend_times_;
    std::vector<double> total_times_;
    int frame_count_;
    double sensor_interval_ms_; // 传感器数据间隔（毫秒）
};
