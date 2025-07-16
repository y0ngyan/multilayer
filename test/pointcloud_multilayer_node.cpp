#include <iostream>
#include <memory>
#include <cmath>
#include <Eigen/Eigen>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <opencv2/core/core.hpp>
#include <opencv2/core/eigen.hpp>
#include <ros/ros.h>
#include <cv_bridge/cv_bridge.h>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/sync_policies/exact_time.h>
#include <message_filters/time_synchronizer.h>
#include <tf/transform_broadcaster.h>
#include <nav_msgs/Odometry.h>
#include <sensor_msgs/Image.h>
#include <visualization_msgs/Marker.h>
#include <sensor_msgs/PointCloud2.h>
#include "PointcloudMultiLayerSOGMMap.hpp"
#include "converter.hpp" // <<-- 1. 引入球面投影转换器

#include <multilayer/VoxelGridMsg.h>
#include <multilayer/VoxelGridMsgArray.h>

// 相机的内参、位姿信息、深度图像和点云数据
struct cameraData
{
    /* * 注意: 随着投影模型切换为球面投影，原有的针孔相机参数(cx, cy, fx, fy, width, height)
     * 已被弃用。它们在此处保留是为了避免对系统其他部分产生编译错误，但它们不再被计算或用于此节点的投影。
     */
    double cx, cy, fx, fy;
    int depth_width, depth_heigth;

    double depth_maxdist, depth_mindist;
    int depth_filter_margin;
    double k_depth_scaling_factor;
    int skip_pixel;

    Eigen::Vector3d camera_pos;
    Eigen::Quaterniond camera_q;

    // 从相机坐标系到机体坐标系的变换
    Eigen::Matrix3d R_C_2_B;
    Eigen::Vector3d T_C_2_B;

    // 相机坐标系在世界坐标系下的位姿
    Eigen::Matrix3d R_C_2_W;
    Eigen::Vector3d T_C_2_W;

    // 点云坐标系在世界坐标系下的位姿 (通常与机体坐标系相同)
    Eigen::Matrix3d R_PC_2_W;
    Eigen::Vector3d T_PC_2_W;
    Eigen::Quaterniond pointcloud_q;

    cv::Mat depth_image; // <<-- 现在是球面投影深度图
    pcl::PointCloud<pcl::PointXYZ> ptws_hit, ptws_miss;
};

cameraData camData_;

PCSOGMMap map_;
PointCloudToDepthMap g_pointcloud_converter; // <<-- 2. 创建转换器的全局实例

std::string frame_id_;
std::string child_frame_id_;

ros::Timer map_update_timer_;
ros::Timer map_vis_timer_;
std::mutex map_mutex_;

typedef message_filters::sync_policies::ApproximateTime<sensor_msgs::PointCloud2, nav_msgs::Odometry> SyncPolicyPointCloudOdom;
typedef std::shared_ptr<message_filters::Synchronizer<SyncPolicyPointCloudOdom>> SynchronizerPointCloudOdom;
SynchronizerPointCloudOdom sync_pointcloud_odom_;
std::shared_ptr<message_filters::Subscriber<sensor_msgs::PointCloud2>> pointcloud_sub_;
std::shared_ptr<message_filters::Subscriber<nav_msgs::Odometry>> odom_sub_;

ros::Publisher slide_global_map_range_pub_, local_update_range_pub_;
ros::Publisher local_map_state_pub_;
ros::Publisher generated_depth_pub_;

bool depth_need_update_;
Eigen::Vector3d local_map_boundary_min_, local_map_boundary_max_;

// visualization
void publishLocalUpdateRange()
{
    Eigen::Vector3d map_min_pos, map_max_pos, cube_pos, cube_scale;
    visualization_msgs::Marker mk;
    map_min_pos = local_map_boundary_min_;
    map_max_pos = local_map_boundary_max_;
    cube_pos = 0.5 * (map_min_pos + map_max_pos);
    cube_scale = map_max_pos - map_min_pos;
    mk.header.frame_id = frame_id_;
    mk.header.stamp = ros::Time::now();
    mk.type = visualization_msgs::Marker::CUBE;
    mk.action = visualization_msgs::Marker::ADD;
    mk.id = 0;
    mk.pose.position.x = cube_pos(0);
    mk.pose.position.y = cube_pos(1);
    mk.pose.position.z = cube_pos(2);
    mk.scale.x = cube_scale(0);
    mk.scale.y = cube_scale(1);
    mk.scale.z = cube_scale(2);
    mk.color.a = 0.2;
    mk.color.r = 1.0;
    mk.color.g = 1.0;
    mk.color.b = 0.0;
    mk.pose.orientation.w = 1.0;
    mk.pose.orientation.x = 0.0;
    mk.pose.orientation.y = 0.0;
    mk.pose.orientation.z = 0.0;
    local_update_range_pub_.publish(mk);
}

void publishSlideGlobalGridMapRange()
{
    Eigen::Vector3d map_min_pos, map_max_pos, cube_pos, cube_scale;
    visualization_msgs::Marker mk;
    map_.blockIdxToWorld(map_.getOrigin(), map_min_pos);
    map_.blockIdxToWorld(map_.getOrigin() + map_.getNum3dim(), map_max_pos);
    cube_pos = 0.5 * (map_min_pos + map_max_pos);
    cube_scale = map_max_pos - map_min_pos;
    mk.header.frame_id = frame_id_;
    mk.header.stamp = ros::Time::now();
    mk.type = visualization_msgs::Marker::CUBE;
    mk.action = visualization_msgs::Marker::ADD;
    mk.id = 0;
    mk.pose.position.x = cube_pos(0);
    mk.pose.position.y = cube_pos(1);
    mk.pose.position.z = cube_pos(2);
    mk.scale.x = cube_scale(0);
    mk.scale.y = cube_scale(1);
    mk.scale.z = cube_scale(2);
    mk.color.a = 0.2;
    mk.color.r = 1.0;
    mk.color.g = 0.0;
    mk.color.b = 0.0;
    mk.pose.orientation.w = 1.0;
    mk.pose.orientation.x = 0.0;
    mk.pose.orientation.y = 0.0;
    mk.pose.orientation.z = 0.0;
    slide_global_map_range_pub_.publish(mk);
}

void publishSlideGlobalOccMap()
{
    pcl::PointXYZ pt;
    pcl::PointCloud<pcl::PointXYZ> cloud;
    Eigen::Vector3d pos;
    int index;
    Eigen::Vector3i min_cut, max_cut;
    min_cut = map_.getOrigin();
    max_cut = map_.getOrigin() + map_.getNum3dim();
    for (int x = min_cut(0); x <= max_cut(0); ++x)
        for (int y = min_cut(1); y <= max_cut(1); ++y)
            for (int z = min_cut(2); z <= max_cut(2); ++z)
            {
                map_.blockIdxToLocalLinear(Eigen::Vector3i(x, y, z), index);
                if (!map_.isOccupied(index))
                    continue;
                Eigen::Vector3i blockIdx = map_.linearToBlockIdx(index);
                map_.blockIdxToWorld(blockIdx, pos);
                pt.x = pos(0);
                pt.y = pos(1);
                pt.z = pos(2);
                cloud.points.push_back(pt);
            }
    cloud.width = cloud.points.size();
    cloud.height = 1;
    cloud.is_dense = true;
    cloud.header.frame_id = frame_id_;
    sensor_msgs::PointCloud2 cloud_msg;
    pcl::toROSMsg(cloud, cloud_msg);
}

// <<-- 3. 移除旧的 `convertPointCloudToDepthImage` 函数

/**
 * @brief 点云和里程计数据的回调函数 (已更新)
 * @param cloud_msg 点云数据
 * @param odom 里程计数据
 */
void pointCloudOdomCallback(const sensor_msgs::PointCloud2ConstPtr &cloud_msg, 
                           const nav_msgs::OdometryConstPtr &odom)
{
    // 从里程计数据中提取相机的位置和姿态
    camData_.camera_pos(0) = odom->pose.pose.position.x;
    camData_.camera_pos(1) = odom->pose.pose.position.y;
    camData_.camera_pos(2) = odom->pose.pose.position.z;

    // 计算相机/传感器在世界坐标系下的位姿
    camData_.camera_q = Eigen::Quaterniond(odom->pose.pose.orientation.w, odom->pose.pose.orientation.x,
                                           odom->pose.pose.orientation.y, odom->pose.pose.orientation.z);
    camData_.R_C_2_W = camData_.camera_q.toRotationMatrix() * camData_.R_C_2_B;
    camData_.T_C_2_W = camData_.camera_pos + camData_.camera_q.toRotationMatrix() * camData_.T_C_2_B;

    // 计算点云在世界坐标系下的位姿变换
    camData_.pointcloud_q = Eigen::Quaterniond(odom->pose.pose.orientation.w, odom->pose.pose.orientation.x,
                                              odom->pose.pose.orientation.y, odom->pose.pose.orientation.z);
    camData_.R_PC_2_W = camData_.pointcloud_q.toRotationMatrix();
    camData_.T_PC_2_W = camData_.camera_pos;

    // 发布TF
    static tf::TransformBroadcaster br;
    Eigen::Quaterniond eq(camData_.R_C_2_W);
    br.sendTransform(tf::StampedTransform(tf::Transform(
                                              tf::Quaternion(eq.w(), eq.x(), eq.y(), eq.z()),
                                              tf::Vector3(camData_.T_C_2_W(0), camData_.T_C_2_W(1), camData_.T_C_2_W(2))),
                                          odom->header.stamp, frame_id_, child_frame_id_));

    // 清空历史数据
    camData_.ptws_hit.clear();
    camData_.ptws_miss.clear();

    // 将ROS消息转换为PCL点云
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_pcl(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::fromROSMsg(*cloud_msg, *cloud_pcl);

    static int frame_count = 0;
    static double total_time = 0.0;
    frame_count++;
    ros::Time t1, t2;
    t1 = ros::Time::now();

    // --- 核心逻辑替换: 使用球面投影生成深度图 ---
    // 调用转换器，输入传感器坐标系下的点云，输出球面投影深度图 (CV_32FC1)
    cv::Mat depth_map_32f = g_pointcloud_converter.update(*cloud_pcl);

    // 为了兼容地图更新模块，将深度图转换为16位格式
    // depth_map_32f.convertTo(camData_.depth_image, CV_16UC1, camData_.k_depth_scaling_factor);
    depth_map_32f.copyTo(camData_.depth_image);
    // --- 核心逻辑替换结束 ---

    // 发布生成的深度图用于调试
    if (generated_depth_pub_.getNumSubscribers() > 0)
    {
        sensor_msgs::Image::Ptr depth_msg = cv_bridge::CvImage(
            cloud_msg->header, sensor_msgs::image_encodings::TYPE_32FC1, depth_map_32f
        ).toImageMsg();
        generated_depth_pub_.publish(depth_msg);
    }

    // 初始化局部地图边界
    local_map_boundary_max_ = camData_.camera_pos;
    local_map_boundary_min_ = camData_.camera_pos;

    // 处理点云数据，生成世界坐标系下的击中点
    for (const auto& point : cloud_pcl->points)
    {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
            continue;

        Eigen::Vector3d pt_c(point.x, point.y, point.z);
        double distance = pt_c.norm();

        if (distance >= camData_.depth_mindist && distance <= camData_.depth_maxdist)
        {
            Eigen::Vector3d pt_w = camData_.R_PC_2_W * pt_c + camData_.T_PC_2_W;
            camData_.ptws_hit.points.emplace_back(pt_w(0), pt_w(1), pt_w(2));

            // 更新局部地图边界
            local_map_boundary_max_(0) = std::max(local_map_boundary_max_(0), pt_w(0));
            local_map_boundary_max_(1) = std::max(local_map_boundary_max_(1), pt_w(1));
            local_map_boundary_max_(2) = std::max(local_map_boundary_max_(2), pt_w(2));
            local_map_boundary_min_(0) = std::min(local_map_boundary_min_(0), pt_w(0));
            local_map_boundary_min_(1) = std::min(local_map_boundary_min_(1), pt_w(1));
            local_map_boundary_min_(2) = std::min(local_map_boundary_min_(2), pt_w(2));
        }
        else
        {
            // 如果点不在有效范围内，则将其添加到未击中点云中
            Eigen::Vector3d pt_w = camData_.R_PC_2_W * pt_c + camData_.T_PC_2_W;
            camData_.ptws_miss.points.emplace_back(pt_w(0), pt_w(1), pt_w(2));
        }
    }

    // {
    //     std::lock_guard<std::mutex> lock(map_mutex_);
    //     map_.processDepthImageOnce(camData_.depth_image);
    // }

    t2 = ros::Time::now();
    double current_time_ms = (t2 - t1).toSec() * 1000.0;
    total_time += current_time_ms;
    if (frame_count % 10 == 0)
    {
        std::cout << "[Occupancy] "
                  << "current time: " << current_time_ms << "ms, average time: " << total_time / frame_count << "ms" << std::endl;
    }

    depth_need_update_ = true;
}

void updateMapCallback(const ros::TimerEvent &)
{
    static int update_num = 0;
    static double occ_all_t = 0;
    static double occ_max_t = 0;

    if (depth_need_update_ != true)
        return;

    ros::Time t1 = ros::Time::now();
    {
        std::lock_guard<std::mutex> lock(map_mutex_);
        // 注意：map_.update 接收的是新的球面深度图
        map_.update(&camData_.ptws_hit, &camData_.ptws_miss, camData_.depth_image, camData_.R_C_2_W, camData_.T_C_2_W, camData_.camera_pos);
    }
    ros::Time t2 = ros::Time::now();
    
    local_map_boundary_min_ = camData_.camera_pos;
    local_map_boundary_max_ = camData_.camera_pos;

    publishLocalUpdateRange();
    publishSlideGlobalGridMapRange();

    depth_need_update_ = false;

    update_num++;
    occ_all_t += (t2 - t1).toSec() * 1000.0; // 转换为毫秒
    if ((t2 - t1).toSec() > occ_max_t)
        occ_max_t = (t2 - t1).toSec() * 1000.0; // 转换为毫秒

    if (update_num % 10 == 0)
    {
        std::cout << "[Occupancy] "
                  << "max time: " << occ_max_t << ", average time: " << occ_all_t / update_num << ", time: " << (t2 - t1).toSec() * 1000.0 << std::endl;
    }
}

void visualizeMapCallback(const ros::TimerEvent &)
{
    if (local_map_state_pub_.getNumSubscribers() == 0)
        return;
    multilayer::VoxelGridMsgArray state_msg;
    ros::Time t1 = ros::Time::now();
    {
        std::lock_guard<std::mutex> lock(map_mutex_);
        map_.getLocalMapState(state_msg.voxels);
    }
    ros::Time t2 = ros::Time::now();
    if (state_msg.voxels.empty())
        return;
    state_msg.header.frame_id = frame_id_;
    state_msg.header.stamp = ros::Time::now();
    local_map_state_pub_.publish(state_msg);
}

/**
 * @brief 从 YAML 文件加载参数以初始化球面投影转换器 (已重构)
 * @param filename 包含激光雷达参数的 YAML 文件路径
 */
void setLidarConverterParams(const std::string& filename)
{
    cv::FileStorage fs(filename, cv::FileStorage::READ);
    if (!fs.isOpened())
    {
        std::cerr << "**ERROR CAN NOT OPEN YAML FILE: " << filename << " **" << std::endl;
        ros::shutdown();
        return;
    }

    // 获取 LiDAR 节点
    cv::FileNode lidar_node = fs["LiDAR"];
    if (lidar_node.empty()) {
        std::cerr << "**ERROR: LiDAR section not found in " << filename << " **" << std::endl;
        ros::shutdown();
        return;
    }

    // --- 读取参数以配置球面转换器 ---
    std::vector<double> fov_theta_range_deg, fov_phi_range_deg, sensor_res_hor_deg, sensor_res_vert_deg;
    double fov_depth;

    // 使用 FileNode 读取参数
    cv::FileNode fov_theta_node = lidar_node["fov_theta_range"];
    cv::FileNode fov_phi_node = lidar_node["fov_phi_range"];
    cv::FileNode sensor_res_hor_node = lidar_node["sensor_res_hor"];
    cv::FileNode sensor_res_vert_node = lidar_node["sensor_res_vert"];
    cv::FileNode fov_depth_node = lidar_node["fov_depth"];

    // 读取 fov_theta_range
    if (fov_theta_node.isSeq()) {
        for (cv::FileNodeIterator it = fov_theta_node.begin(); it != fov_theta_node.end(); ++it) {
            fov_theta_range_deg.push_back((double)*it);
        }
    } else {
        std::cerr << "**ERROR: fov_theta_range should be a sequence**" << std::endl;
        ros::shutdown();
        return;
    }

    // 读取 fov_phi_range
    if (fov_phi_node.isSeq()) {
        for (cv::FileNodeIterator it = fov_phi_node.begin(); it != fov_phi_node.end(); ++it) {
            fov_phi_range_deg.push_back((double)*it);
        }
    } else {
        std::cerr << "**ERROR: fov_phi_range should be a sequence**" << std::endl;
        ros::shutdown();
        return;
    }

    // 读取 sensor_res_hor
    if (sensor_res_hor_node.isSeq()) {
        for (cv::FileNodeIterator it = sensor_res_hor_node.begin(); it != sensor_res_hor_node.end(); ++it) {
            sensor_res_hor_deg.push_back((double)*it);
        }
    } else {
        std::cerr << "**ERROR: sensor_res_hor should be a sequence**" << std::endl;
        ros::shutdown();
        return;
    }

    // 读取 sensor_res_vert
    if (sensor_res_vert_node.isSeq()) {
        for (cv::FileNodeIterator it = sensor_res_vert_node.begin(); it != sensor_res_vert_node.end(); ++it) {
            sensor_res_vert_deg.push_back((double)*it);
        }
    } else {
        std::cerr << "**ERROR: sensor_res_vert should be a sequence**" << std::endl;
        ros::shutdown();
        return;
    }

    // 读取 fov_depth (可能是数组，取第一个值)
    if (fov_depth_node.isSeq()) {
        fov_depth = (double)fov_depth_node[0];
    } else if (fov_depth_node.isReal()) {
        fov_depth = (double)fov_depth_node;
    } else {
        std::cerr << "**ERROR: fov_depth not found or invalid format**" << std::endl;
        ros::shutdown();
        return;
    }

    if (fov_theta_range_deg.empty() || fov_phi_range_deg.empty() || 
        sensor_res_hor_deg.empty() || sensor_res_vert_deg.empty())
    {
        std::cerr << "**ERROR: LiDAR geometric parameters not found in " << filename << " **" << std::endl;
        ros::shutdown();
        return;
    }
    
    // 初始化球面投影转换器
    g_pointcloud_converter.init(fov_theta_range_deg, fov_phi_range_deg, 
                               sensor_res_hor_deg, sensor_res_vert_deg, fov_depth);
    std::cout << "[Converter INIT] Spherical projection converter initialized." << std::endl;

    // --- 读取系统其余部分所需的参数 ---
    camData_.depth_maxdist = fov_depth;
    
    // 读取其他参数
    cv::FileNode depth_mindist_node = lidar_node["depth_mindist"];
    cv::FileNode k_depth_scaling_node = lidar_node["k_depth_scaling_factor"];
    
    if (!depth_mindist_node.empty()) {
        camData_.depth_mindist = (double)depth_mindist_node;
    } else {
        camData_.depth_mindist = 0.5;  // 默认值
    }
    
    if (!k_depth_scaling_node.empty()) {
        camData_.k_depth_scaling_factor = (double)k_depth_scaling_node;
    } else {
        camData_.k_depth_scaling_factor = 1000.0;  // 默认值
    }

    // 提供默认值以防配置文件中缺失
    if (camData_.depth_mindist <= 0) camData_.depth_mindist = 0.5;
    if (camData_.k_depth_scaling_factor <= 0) camData_.k_depth_scaling_factor = 1000.0;

    // 读取传感器到机体的变换矩阵
    cv::FileNode R_C_2_B_node = lidar_node["R_C_2_B"];
    cv::FileNode T_C_2_B_node = lidar_node["T_C_2_B"];

    if (!R_C_2_B_node.empty() && !T_C_2_B_node.empty()) {
        cv::Mat rc2b, tc2b;
        R_C_2_B_node >> rc2b;
        T_C_2_B_node >> tc2b;
        
        cv::cv2eigen(rc2b, camData_.R_C_2_B);
        cv::cv2eigen(tc2b, camData_.T_C_2_B);
    } else {
        // 如果YAML中未提供，则假定传感器坐标系与机体坐标系重合
        camData_.R_C_2_B.setIdentity();
        camData_.T_C_2_B.setZero();
        std::cout << "[WARN] R_C_2_B or T_C_2_B not found in YAML. Assuming identity transform." << std::endl;
    }

    // 调用更新后的setCameraParameters函数
    // map_.setCameraParameters(
    //     fov_theta_range_deg,      // 水平FOV范围
    //     fov_phi_range_deg,        // 垂直FOV范围
    //     g_pointcloud_converter.getDepthMapWidth(),   // 深度图宽度
    //     g_pointcloud_converter.getDepthMapHeight(),  // 深度图高度
    //     camData_.k_depth_scaling_factor,  // 深度缩放因子
    //     camData_.depth_maxdist,   // 最大深度距离
    //     camData_.depth_mindist,   // 最小深度距离
    //     1,                        // 像素跳跃步长
    //     camData_.R_C_2_B,        // 传感器到机体的旋转矩阵
    //     camData_.T_C_2_B         // 传感器到机体的平移向量
    // );
    map_.setCameraParameters(
        fov_theta_range_deg,      // 水平FOV范围
        fov_phi_range_deg,        // 垂直FOV范围
        sensor_res_hor_deg,       // 水平分辨率
        sensor_res_vert_deg,      // 垂直分辨率
        camData_.k_depth_scaling_factor,  // 深度缩放因子
        camData_.depth_maxdist,   // 最大深度距离
        camData_.depth_mindist   // 最小深度距离
    );

    std::cout << "[Param INIT] FOV theta: [" << fov_theta_range_deg[0] << ", " << fov_theta_range_deg[1] << "] deg" << std::endl;
    std::cout << "[Param INIT] FOV phi: [" << fov_phi_range_deg[0] << ", " << fov_phi_range_deg[1] << "] deg" << std::endl;
    std::cout << "[Param INIT] Resolution hor: " << sensor_res_hor_deg[0] << " deg, vert: " << sensor_res_vert_deg[0] << " deg" << std::endl;
    std::cout << "[Param INIT] depth_mindist: " << camData_.depth_mindist << ", depth_maxdist: " << camData_.depth_maxdist << std::endl;

    fs.release();
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "sogm_map");
    ros::NodeHandle node("~");

    node.param<std::string>("frame_id", frame_id_, "map");
    node.param<std::string>("child_frame_id", child_frame_id_, "base_link");

    std::string filename;
    node.param<std::string>("paramfile/path", filename, "config.yaml");
    std::cout << "parameter file: " << filename << std::endl;
    
    map_.init(filename);
    
    // --- 参数初始化逻辑更新 ---
    setLidarConverterParams(filename);

    map_update_timer_ = node.createTimer(ros::Duration(0.05), updateMapCallback);
    map_vis_timer_ = node.createTimer(ros::Duration(1.0), visualizeMapCallback);
    
    pointcloud_sub_.reset(new message_filters::Subscriber<sensor_msgs::PointCloud2>(node, "/pointcloud", 1));
    odom_sub_.reset(new message_filters::Subscriber<nav_msgs::Odometry>(node, "/odom", 1));
    sync_pointcloud_odom_.reset(new message_filters::Synchronizer<SyncPolicyPointCloudOdom>(
        SyncPolicyPointCloudOdom(200), *pointcloud_sub_, *odom_sub_));
    sync_pointcloud_odom_->registerCallback(boost::bind(pointCloudOdomCallback, _1, _2));
    
    local_update_range_pub_ = node.advertise<visualization_msgs::Marker>("/map/range/local", 10);
    slide_global_map_range_pub_ = node.advertise<visualization_msgs::Marker>("/map/range/slide", 10);
    local_map_state_pub_ = node.advertise<multilayer::VoxelGridMsgArray>("/map/local_state", 10);
    generated_depth_pub_ = node.advertise<sensor_msgs::Image>("/generated_depth", 10);

    depth_need_update_ = false;

    ros::spin();

    return 0;
}