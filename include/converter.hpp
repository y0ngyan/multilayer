#pragma once

#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/Image.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <Eigen/Eigen>
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

// 极坐标结构体
struct PolarPoint {
    int theta_idx;
    int phi_idx;
    float r;
    float theta_rad;
    float phi_rad;
};

class PointCloudToDepthMap {
public:
    PointCloudToDepthMap();
    ~PointCloudToDepthMap();

    void init(const std::vector<double>& fov_theta_range_deg,
         const std::vector<double>& fov_phi_range_deg,
         const std::vector<double>& sensor_res_hor_deg,
         const std::vector<double>& sensor_res_vert_deg,
         double fov_depth);
        
    cv::Mat update(const pcl::PointCloud<pcl::PointXYZ>& cloud);

    int getDepthMapWidth() const { return polar_width_; }
    int getDepthMapHeight() const { return polar_height_; }

private:
    void loadParams(const std::vector<double>& fov_theta_range_deg,
                    const std::vector<double>& fov_phi_range_deg,
                    const std::vector<double>& sensor_res_hor_deg,
                    const std::vector<double>& sensor_res_vert_deg,
                    const double fov_depth);
    
    void euc2polar(const Eigen::Vector3f& euc_pt, PolarPoint& polar_pt) const;
    int rad2idx(float rad, bool is_horizontal) const;
    void setupDepthMap();

    // 传感器参数
    std::vector<double> fov_theta_range_deg_;
    std::vector<double> fov_phi_range_deg_;
    std::vector<double> sensor_res_hor_deg_;
    std::vector<double> sensor_res_vert_deg_;
    double fov_depth_;

    // 弧度制的参数
    std::vector<float> fov_theta_range_rad_;
    std::vector<float> fov_phi_range_rad_;
    std::vector<float> sensor_res_hor_rad_;
    std::vector<float> sensor_res_vert_rad_;
    
    float fov_theta_min_rad_, fov_theta_max_rad_;
    float fov_phi_min_rad_, fov_phi_max_rad_;

    // 深度图尺寸
    int polar_width_;
    int polar_height_;
    std::vector<int> polar_M_; // 水平分段像素数
    std::vector<int> polar_N_; // 垂直分段像素数
};