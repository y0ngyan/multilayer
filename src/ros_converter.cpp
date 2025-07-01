#include "ros_converter.hpp"
#include <opencv2/opencv.hpp>

PointCloudToDepthMapROS::PointCloudToDepthMapROS(ros::NodeHandle& nh) : nh_(nh) {
    loadROSParams();

    // 初始化核心转换器
    std::vector<double> fov_theta_range_deg, fov_phi_range_deg, sensor_res_hor_deg, sensor_res_vert_deg;
    double fov_depth;
    
    // 从参数服务器加载传感器配置
    nh_.getParam("sensor_config/fov_theta_range_deg", fov_theta_range_deg);
    nh_.getParam("sensor_config/fov_phi_range_deg", fov_phi_range_deg);
    nh_.getParam("sensor_config/sensor_res_hor_deg", sensor_res_hor_deg);
    nh_.getParam("sensor_config/sensor_res_vert_deg", sensor_res_vert_deg);
    nh_.getParam("sensor_config/fov_depth", fov_depth);

    converter_.init(fov_theta_range_deg, fov_phi_range_deg, sensor_res_hor_deg, sensor_res_vert_deg, fov_depth);
    
    // 初始化订阅者和发布者
    pointcloud_sub_ = nh_.subscribe(pointcloud_topic_in_, 1, &PointCloudToDepthMapROS::pointCloudCallback, this);
    depth_map_pub_ = nh_.advertise<sensor_msgs::Image>(depth_map_topic_out_, 1);

    ROS_INFO("PointCloud to DepthMap converter node initialized.");
    ROS_INFO("Subscribing to: %s", pointcloud_topic_in_.c_str());
    ROS_INFO("Publishing to: %s", depth_map_topic_out_.c_str());
}

PointCloudToDepthMapROS::~PointCloudToDepthMapROS() {}

void PointCloudToDepthMapROS::loadROSParams() {
    nh_.param<std::string>("topics/pointcloud_in", pointcloud_topic_in_, "/velodyne_points");
    nh_.param<std::string>("topics/depth_map_out", depth_map_topic_out_, "/depth_map");
}

void PointCloudToDepthMapROS::pointCloudCallback(const sensor_msgs::PointCloud2ConstPtr& msg) {
    // 将 ROS 消息转换为 PCL 点云
    pcl::PointCloud<pcl::PointXYZ> cloud;
    pcl::fromROSMsg(*msg, cloud);

    // 调用核心逻辑生成深度图
    ros::Time start_time = ros::Time::now();
    cv::Mat depth_map = converter_.update(cloud);
    ros::Duration duration = ros::Time::now() - start_time;
    ROS_INFO("Depth map generated in %.2f ms", duration.toSec() * 1000.0);

    // 将 cv::Mat 转换为 ROS Image 消息并发布
    if (!depth_map.empty()) {
        std_msgs::Header header;
        header.stamp = msg->header.stamp;
        header.frame_id = msg->header.frame_id;
        
        // 使用cv_bridge进行转换
        cv_bridge::CvImage cv_image(header, sensor_msgs::image_encodings::TYPE_32FC1, depth_map);
        sensor_msgs::ImagePtr image_msg = cv_image.toImageMsg();
        
        depth_map_pub_.publish(image_msg);
    }
}