#pragma once

#include "converter.hpp" // 引入您提供的转换器核心逻辑
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/Image.h>
#include <cv_bridge/cv_bridge.h>
#include <pcl_conversions/pcl_conversions.h>

class PointCloudToDepthMapROS {
public:
    PointCloudToDepthMapROS(ros::NodeHandle& nh);
    ~PointCloudToDepthMapROS();

private:
    void pointCloudCallback(const sensor_msgs::PointCloud2ConstPtr& msg);
    void loadROSParams();

    ros::NodeHandle nh_;
    ros::Subscriber pointcloud_sub_;
    ros::Publisher depth_map_pub_;

    PointCloudToDepthMap converter_; // 核心转换器类的实例

    std::string pointcloud_topic_in_;
    std::string depth_map_topic_out_;
};