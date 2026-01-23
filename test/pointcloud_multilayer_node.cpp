#include "PointcloudMultiLayerSOGMMap.hpp"
#include "converter.hpp" // <<-- 1. 引入球面投影转换器
#include <Eigen/Eigen>
#include <cmath>
#include <cv_bridge/cv_bridge.h>
#include <iostream>
#include <memory>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/sync_policies/exact_time.h>
#include <message_filters/time_synchronizer.h>
#include <mutex>
#include <nav_msgs/Odometry.h>
#include <opencv2/core/core.hpp>
#include <opencv2/core/eigen.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf/transform_broadcaster.h>
#include <thread>
#include <visualization_msgs/Marker.h>

#include <multilayer/VoxelGridMsg.h>
#include <multilayer/VoxelGridMsgArray.h>

// 调试宏定义，使用 PCSOGMMap 的调试系统

// 相机的内参、位姿信息、深度图像和点云数据
struct cameraData {
  /* * 注意: 随着投影模型切换为球面投影，原有的针孔相机参数(cx, cy, fx, fy,
   * width, height)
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

typedef message_filters::sync_policies::ApproximateTime<
    sensor_msgs::PointCloud2, nav_msgs::Odometry>
    SyncPolicyPointCloudOdom;
typedef std::shared_ptr<message_filters::Synchronizer<SyncPolicyPointCloudOdom>>
    SynchronizerPointCloudOdom;
SynchronizerPointCloudOdom sync_pointcloud_odom_;
std::shared_ptr<message_filters::Subscriber<sensor_msgs::PointCloud2>>
    pointcloud_sub_;
std::shared_ptr<message_filters::Subscriber<nav_msgs::Odometry>> odom_sub_;

ros::Publisher slide_global_map_range_pub_, local_update_range_pub_;
ros::Publisher local_map_state_pub_;
ros::Publisher generated_depth_pub_;

bool depth_need_update_;
Eigen::Vector3d local_map_boundary_min_, local_map_boundary_max_;

// visualization
void publishLocalUpdateRange() {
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

void publishSlideGlobalGridMapRange() {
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

void publishSlideGlobalOccMap() {
  pcl::PointXYZ pt;
  pcl::PointCloud<pcl::PointXYZ> cloud;
  Eigen::Vector3d pos;
  int index;
  Eigen::Vector3i min_cut, max_cut;
  min_cut = map_.getOrigin();
  max_cut = map_.getOrigin() + map_.getNum3dim();
  for (int x = min_cut(0); x <= max_cut(0); ++x)
    for (int y = min_cut(1); y <= max_cut(1); ++y)
      for (int z = min_cut(2); z <= max_cut(2); ++z) {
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
                            const nav_msgs::OdometryConstPtr &odom) {
  static ros::Time last_cloud_time;
  static int gap_frame_count = 0;
  static double total_time_gap = 0.0;
  static uint32_t expected_seq = 0;
  static int total_lost_frames = 0;

  ROS_DEBUG_STREAM("========== pointCloudOdomCallback START ==========");
  ROS_DEBUG_STREAM("Cloud message - frame_id: "
                     << cloud_msg->header.frame_id
                     << ", seq: " << cloud_msg->header.seq
                     << ", width: " << cloud_msg->width
                     << ", height: " << cloud_msg->height << ", is_dense: "
                     << (cloud_msg->is_dense ? "true" : "false"));

  // if (expected_seq > 0) {
  //   if (cloud_msg->header.seq != expected_seq) {
  //     int lost_frames = cloud_msg->header.seq - expected_seq;
  //     total_lost_frames += lost_frames;
  //     ROS_WARN_STREAM("Lost " << lost_frames << " frames (seq: "
  //                           << expected_seq << " -> " << cloud_msg->header.seq << "), total lost: "
  //                           << total_lost_frames);
  //   }
  // }
  // expected_seq = cloud_msg->header.seq + 1;

  // if (last_cloud_time.isValid()) {
  //   double time_gap = (cloud_msg->header.stamp - last_cloud_time).toSec();
  //   total_time_gap += time_gap;
  //   gap_frame_count++;

  //   if (time_gap > 0.15) {
  //     ROS_WARN_STREAM("Frame gap detected: " << time_gap << "s (expected ~0.1s) - potential frame loss!");
  //   }

  //   if (gap_frame_count % 50 == 0) {
  //     ROS_INFO_STREAM("Frame statistics: " << gap_frame_count << " frames, avg gap: "
  //                                           << total_time_gap / gap_frame_count << "s, total lost: "
  //                                           << total_lost_frames);
  //   }
  // }
  // last_cloud_time = cloud_msg->header.stamp;

  // 从里程计数据中提取相机的位置和姿态
  camData_.camera_pos(0) = odom->pose.pose.position.x;
  camData_.camera_pos(1) = odom->pose.pose.position.y;
  camData_.camera_pos(2) = odom->pose.pose.position.z;

  ROS_DEBUG_STREAM("Camera position: (" << camData_.camera_pos(0) << ", "
                                          << camData_.camera_pos(1) << ", "
                                          << camData_.camera_pos(2) << ")");

  // 计算相机/传感器在世界坐标系下的位姿
  camData_.camera_q = Eigen::Quaterniond(
      odom->pose.pose.orientation.w, odom->pose.pose.orientation.x,
      odom->pose.pose.orientation.y, odom->pose.pose.orientation.z);
  camData_.R_C_2_W = camData_.camera_q.toRotationMatrix() * camData_.R_C_2_B;
  camData_.T_C_2_W = camData_.camera_pos +
                     camData_.camera_q.toRotationMatrix() * camData_.T_C_2_B;

  // 计算点云在世界坐标系下的位姿变换
  camData_.pointcloud_q = Eigen::Quaterniond(
      odom->pose.pose.orientation.w, odom->pose.pose.orientation.x,
      odom->pose.pose.orientation.y, odom->pose.pose.orientation.z);
  camData_.R_PC_2_W = camData_.pointcloud_q.toRotationMatrix();
  camData_.T_PC_2_W = camData_.camera_pos;

  // 发布TF
  static tf::TransformBroadcaster br;
  Eigen::Quaterniond eq(camData_.R_C_2_W);
  br.sendTransform(tf::StampedTransform(
      tf::Transform(tf::Quaternion(eq.w(), eq.x(), eq.y(), eq.z()),
                    tf::Vector3(camData_.T_C_2_W(0), camData_.T_C_2_W(1),
                                camData_.T_C_2_W(2))),
      odom->header.stamp, frame_id_, child_frame_id_));

  // 清空历史数据
  camData_.ptws_hit.clear();
  camData_.ptws_miss.clear();

  // 将ROS消息转换为PCL点云
  pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_pcl(
      new pcl::PointCloud<pcl::PointXYZ>);
  // pcl::fromROSMsg(*cloud_msg, *cloud_pcl);
  if (cloud_msg->width == 0 || cloud_msg->height == 0 ||
      cloud_msg->data.empty()) {
    ROS_WARN_STREAM("Received empty point cloud message, skipping...");
    ROS_DEBUG_STREAM(
        "========== pointCloudOdomCallback ABORTED (empty cloud) ==========");
    return;
  }

  ROS_DEBUG_STREAM("Converting ROS msg to PCL - data size: "
                     << cloud_msg->data.size() << " bytes");

  try {
    pcl::fromROSMsg(*cloud_msg, *cloud_pcl);

    if (cloud_pcl->points.empty()) {
      ROS_WARN_STREAM(
          "PCL conversion resulted in empty point cloud, skipping...");
      ROS_DEBUG_STREAM(
          "========== pointCloudOdomCallback ABORTED (empty PCL) ==========");
      return;
    }
  } catch (const std::exception &e) {
    ROS_ERROR_STREAM("Exception during PCL conversion: " << e.what());
    ROS_DEBUG_STREAM(
        "========== pointCloudOdomCallback FAILED (PCL conversion) ==========");
    return;
  }

  ROS_DEBUG_STREAM("PCL cloud size: " << cloud_pcl->points.size()
                                        << " points");

  // 检查前几个点的有效性
  int valid_points = 0;
  int invalid_points = 0;
  for (size_t i = 0; i < std::min((size_t)10, cloud_pcl->points.size()); ++i) {
    const auto &point = cloud_pcl->points[i];
    if (std::isfinite(point.x) && std::isfinite(point.y) &&
        std::isfinite(point.z)) {
      valid_points++;
      if (i < 3) {
        ROS_DEBUG_STREAM("Point " << i << ": (" << point.x << ", " << point.y
                                << ", " << point.z << ")");
      }
    } else {
      invalid_points++;
    }
  }
  ROS_DEBUG_STREAM("First 10 points: " << valid_points << " valid, "
                                         << invalid_points << " invalid");

  static int frame_count = 0;
  static double total_time = 0.0;
  frame_count++;
  ros::Time t1, t2;
  t1 = ros::Time::now();

  // --- 核心逻辑替换: 使用球面投影生成深度图 ---
  // 调用转换器，输入传感器坐标系下的点云，输出球面投影深度图 (CV_32FC1)
  ROS_DEBUG_STREAM("Starting spherical projection conversion...");

  cv::Mat depth_map_32f; // 将变量声明移到try块外
  try {
    depth_map_32f = g_pointcloud_converter.update(*cloud_pcl);
    ROS_DEBUG_STREAM("Depth map generated successfully - size: "
                       << depth_map_32f.rows << "x" << depth_map_32f.cols
                       << ", type: " << depth_map_32f.type());

    // 检查深度图的基本统计信息
    double min_val, max_val;
    cv::minMaxLoc(depth_map_32f, &min_val, &max_val);
    ROS_DEBUG_STREAM("Depth range: [" << min_val << ", " << max_val << "]");

    // 为了兼容地图更新模块，将深度图转换为16位格式
    // depth_map_32f.convertTo(camData_.depth_image, CV_16UC1,
    // camData_.k_depth_scaling_factor);
    depth_map_32f.copyTo(camData_.depth_image);

  } catch (const std::exception &e) {
    ROS_ERROR_STREAM("Exception during spherical projection: " << e.what());
    ROS_DEBUG_STREAM("========== pointCloudOdomCallback FAILED ==========");
    return;
  } catch (...) {
    ROS_ERROR_STREAM("Unknown exception during spherical projection!");
    ROS_DEBUG_STREAM("========== pointCloudOdomCallback FAILED ==========");
    return;
  }
  // --- 核心逻辑替换结束 ---

  // 发布生成的深度图用于调试
  if (generated_depth_pub_.getNumSubscribers() > 0) {
    sensor_msgs::Image::Ptr depth_msg =
        cv_bridge::CvImage(cloud_msg->header,
                           sensor_msgs::image_encodings::TYPE_32FC1,
                           depth_map_32f)
            .toImageMsg();
    generated_depth_pub_.publish(depth_msg);
  }

  // 初始化局部地图边界
  local_map_boundary_max_ = camData_.camera_pos;
  local_map_boundary_min_ = camData_.camera_pos;

  // 处理点云数据，生成世界坐标系下的击中点
  ROS_DEBUG_STREAM("Processing point cloud for hit/miss points...");

  int hit_points = 0;
  int miss_points = 0;
  // 移除重复的invalid_points声明，使用之前的

  for (const auto &point : cloud_pcl->points) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
        !std::isfinite(point.z)) {
      invalid_points++;
      continue;
    }

    Eigen::Vector3d pt_c(point.x, point.y, point.z);
    double distance = pt_c.norm();

    if (distance >= camData_.depth_mindist &&
        distance <= camData_.depth_maxdist) {
      Eigen::Vector3d pt_w = camData_.R_PC_2_W * pt_c + camData_.T_PC_2_W;
      camData_.ptws_hit.points.emplace_back(pt_w(0), pt_w(1), pt_w(2));
      hit_points++;

      // 更新局部地图边界
      local_map_boundary_max_(0) =
          std::max(local_map_boundary_max_(0), pt_w(0));
      local_map_boundary_max_(1) =
          std::max(local_map_boundary_max_(1), pt_w(1));
      local_map_boundary_max_(2) =
          std::max(local_map_boundary_max_(2), pt_w(2));
      local_map_boundary_min_(0) =
          std::min(local_map_boundary_min_(0), pt_w(0));
      local_map_boundary_min_(1) =
          std::min(local_map_boundary_min_(1), pt_w(1));
      local_map_boundary_min_(2) =
          std::min(local_map_boundary_min_(2), pt_w(2));
    } else {
      // 如果点不在有效范围内，则将其添加到未击中点云中
      Eigen::Vector3d pt_w = camData_.R_PC_2_W * pt_c + camData_.T_PC_2_W;
      camData_.ptws_miss.points.emplace_back(pt_w(0), pt_w(1), pt_w(2));
      miss_points++;
    }
  }

  ROS_DEBUG_STREAM("Point processing results: "
                     << hit_points << " hit, " << miss_points << " miss, "
                     << invalid_points << " invalid");

  {
    ROS_DEBUG_STREAM("Processing depth image with map...");
    std::lock_guard<std::mutex> lock(map_mutex_);
    try {
      map_.processDepthImageOnce(camData_.depth_image);
      ROS_DEBUG_STREAM("Map processDepthImageOnce completed successfully");
    } catch (const std::exception &e) {
      ROS_ERROR_STREAM("Exception in processDepthImageOnce: " << e.what());
      ROS_DEBUG_STREAM("========== pointCloudOdomCallback FAILED ==========");
      return;
    } catch (...) {
      ROS_ERROR_STREAM("Unknown exception in processDepthImageOnce!");
      ROS_DEBUG_STREAM("========== pointCloudOdomCallback FAILED ==========");
      return;
    }
  }

  t2 = ros::Time::now();
  double current_time_ms = (t2 - t1).toSec() * 1000.0;
  total_time += current_time_ms;
  if (frame_count % 10 == 0) {
    ROS_INFO_STREAM("current time: " << current_time_ms << "ms, average time: "
                                     << total_time / frame_count << "ms");
  }

  depth_need_update_ = true;
  ROS_DEBUG_STREAM("========== pointCloudOdomCallback END ==========");
}

void updateMapCallback(const ros::TimerEvent &) {
  static int update_num = 0;
  static double occ_all_t = 0;
  static double occ_max_t = 0;

  ROS_DEBUG_STREAM("========== updateMapCallback START ==========");
  ROS_DEBUG_STREAM("Thread ID: " << std::this_thread::get_id());

  if (depth_need_update_ != true) {
    ROS_DEBUG_STREAM("No depth update needed, returning");
    return;
  }

  ROS_DEBUG_STREAM("Starting map update process...");
  ROS_DEBUG_STREAM("Hit points: " << camData_.ptws_hit.points.size()
                                    << ", Miss points: "
                                    << camData_.ptws_miss.points.size());
  ROS_DEBUG_STREAM("Depth image size: " << camData_.depth_image.rows << "x"
                                          << camData_.depth_image.cols
                                          << ", type: "
                                          << camData_.depth_image.type());

  ros::Time t1 = ros::Time::now();
  {
    ROS_DEBUG_STREAM("Acquiring map mutex lock...");
    std::lock_guard<std::mutex> lock(map_mutex_);
    ROS_DEBUG_STREAM("Map mutex acquired, calling map_.update()...");

    try {
      // 注意：map_.update 接收的是新的球面深度图
      map_.update(&camData_.ptws_hit, &camData_.ptws_miss, camData_.depth_image,
                  camData_.R_C_2_W, camData_.T_C_2_W, camData_.camera_pos);
      ROS_DEBUG_STREAM("map_.update() completed successfully");
    } catch (const std::exception &e) {
      ROS_ERROR_STREAM("Exception in map_.update(): " << e.what());
      return;
    } catch (...) {
      ROS_ERROR_STREAM("Unknown exception in map_.update()!");
      return;
    }
    ROS_DEBUG_STREAM("Map mutex will be released...");
  }
  ROS_DEBUG_STREAM("Map mutex released");
  ros::Time t2 = ros::Time::now();

  local_map_boundary_min_ = camData_.camera_pos;
  local_map_boundary_max_ = camData_.camera_pos;

  ROS_DEBUG_STREAM("Publishing visualization markers...");
  publishLocalUpdateRange();
  publishSlideGlobalGridMapRange();

  depth_need_update_ = false;

  update_num++;
  occ_all_t += (t2 - t1).toSec() * 1000.0; // 转换为毫秒
  if ((t2 - t1).toSec() > occ_max_t)
    occ_max_t = (t2 - t1).toSec() * 1000.0; // 转换为毫秒

  if (update_num % 10 == 0) {
    ROS_INFO_STREAM("max time: " << occ_max_t << "ms" << ", average time: "
                                 << occ_all_t / update_num << "ms" << ", time: "
                                 << (t2 - t1).toSec() * 1000.0 << "ms");
  }

  ROS_DEBUG_STREAM("Update " << update_num << " completed in "
                               << (t2 - t1).toSec() * 1000.0 << "ms");
  ROS_DEBUG_STREAM("========== updateMapCallback END ==========");
}

void visualizeMapCallback(const ros::TimerEvent &) {
  ROS_DEBUG_STREAM("========== visualizeMapCallback START ==========");
  ROS_DEBUG_STREAM("Thread ID: " << std::this_thread::get_id());

  if (local_map_state_pub_.getNumSubscribers() == 0) {
    ROS_DEBUG_STREAM("No subscribers, skipping visualization");
    return;
  }

  ROS_DEBUG_STREAM(local_map_state_pub_.getNumSubscribers()
                     << " subscribers found");
  multilayer::VoxelGridMsgArray state_msg;
  ros::Time t1 = ros::Time::now();
  {
    ROS_DEBUG_STREAM("Acquiring map mutex lock for visualization...");
    std::lock_guard<std::mutex> lock(map_mutex_);
    ROS_DEBUG_STREAM("Map mutex acquired, getting local map state...");
    try {
      map_.getLocalMapState(state_msg.voxels);
      ROS_DEBUG_STREAM("Got " << state_msg.voxels.size()
                                << " voxels from local map state");
    } catch (const std::exception &e) {
      ROS_ERROR_STREAM("Exception in getLocalMapState: " << e.what());
      return;
    } catch (...) {
      ROS_ERROR_STREAM("Unknown exception in getLocalMapState!");
      return;
    }
    ROS_DEBUG_STREAM("Map mutex will be released...");
  }
  ROS_DEBUG_STREAM("Map mutex released");
  ros::Time t2 = ros::Time::now();

  if (state_msg.voxels.empty()) {
    ROS_DEBUG_STREAM("No voxels to publish, returning");
    return;
  }

  state_msg.header.frame_id = frame_id_;
  state_msg.header.stamp = ros::Time::now();
  ROS_DEBUG_STREAM("Publishing " << state_msg.voxels.size() << " voxels");
  local_map_state_pub_.publish(state_msg);
  ROS_DEBUG_STREAM("Visualization completed in " << (t2 - t1).toSec() * 1000.0
                                                   << "ms");
  ROS_DEBUG_STREAM("========== visualizeMapCallback END ==========");
}

/**
 * @brief 从 YAML 文件加载参数以初始化球面投影转换器 (已重构)
 * @param filename 包含激光雷达参数的 YAML 文件路径
 */
void setLidarConverterParams(const std::string &filename) {
  ROS_DEBUG_STREAM("========== setLidarConverterParams START ==========");
  ROS_DEBUG_STREAM("Loading parameters from: " << filename);

  cv::FileStorage fs(filename, cv::FileStorage::READ);
  if (!fs.isOpened()) {
    ROS_ERROR_STREAM("**ERROR CAN NOT OPEN YAML FILE: " << filename << " **");
    ros::shutdown();
    return;
  }

  // 获取 LiDAR 节点
  cv::FileNode lidar_node = fs["LiDAR"];
  if (lidar_node.empty()) {
    ROS_ERROR_STREAM("**ERROR: LiDAR section not found in " << filename
                                                            << " **");
    ros::shutdown();
    return;
  }

  // --- 读取参数以配置球面转换器 ---
  std::vector<double> fov_theta_range_deg, fov_phi_range_deg,
      sensor_res_hor_deg, sensor_res_vert_deg;
  double fov_depth;

  // 使用 FileNode 读取参数
  cv::FileNode fov_theta_node = lidar_node["fov_theta_range"];
  cv::FileNode fov_phi_node = lidar_node["fov_phi_range"];
  cv::FileNode sensor_res_hor_node = lidar_node["sensor_res_hor"];
  cv::FileNode sensor_res_vert_node = lidar_node["sensor_res_vert"];
  cv::FileNode fov_depth_node = lidar_node["fov_depth"];

  // 读取 fov_theta_range
  if (fov_theta_node.isSeq()) {
    for (cv::FileNodeIterator it = fov_theta_node.begin();
         it != fov_theta_node.end(); ++it) {
      fov_theta_range_deg.push_back((double)*it);
    }
  } else {
    ROS_ERROR_STREAM("**ERROR: fov_theta_range should be a sequence**");
    ros::shutdown();
    return;
  }

  // 读取 fov_phi_range
  if (fov_phi_node.isSeq()) {
    for (cv::FileNodeIterator it = fov_phi_node.begin();
         it != fov_phi_node.end(); ++it) {
      fov_phi_range_deg.push_back((double)*it);
    }
  } else {
    ROS_ERROR_STREAM("**ERROR: fov_phi_range should be a sequence**");
    ros::shutdown();
    return;
  }

  // 读取 sensor_res_hor
  if (sensor_res_hor_node.isSeq()) {
    for (cv::FileNodeIterator it = sensor_res_hor_node.begin();
         it != sensor_res_hor_node.end(); ++it) {
      sensor_res_hor_deg.push_back((double)*it);
    }
  } else {
    ROS_ERROR_STREAM("**ERROR: sensor_res_hor should be a sequence**");
    ros::shutdown();
    return;
  }

  // 读取 sensor_res_vert
  if (sensor_res_vert_node.isSeq()) {
    for (cv::FileNodeIterator it = sensor_res_vert_node.begin();
         it != sensor_res_vert_node.end(); ++it) {
      sensor_res_vert_deg.push_back((double)*it);
    }
  } else {
    ROS_ERROR_STREAM("**ERROR: sensor_res_vert should be a sequence**");
    ros::shutdown();
    return;
  }

  // 读取 fov_depth (可能是数组，取第一个值)
  if (fov_depth_node.isSeq()) {
    fov_depth = (double)fov_depth_node[0];
  } else if (fov_depth_node.isReal()) {
    fov_depth = (double)fov_depth_node;
  } else {
    ROS_ERROR_STREAM("**ERROR: fov_depth not found or invalid format**");
    ros::shutdown();
    return;
  }

  if (fov_theta_range_deg.empty() || fov_phi_range_deg.empty() ||
      sensor_res_hor_deg.empty() || sensor_res_vert_deg.empty()) {
    ROS_ERROR_STREAM("**ERROR: LiDAR geometric parameters not found in "
                     << filename << " **");
    ros::shutdown();
    return;
  }

  // 初始化球面投影转换器
  ROS_INFO_STREAM("Initializing spherical converter with parameters:");
  ROS_INFO_STREAM("- fov_theta_range: [" << fov_theta_range_deg[0] << ", "
                                         << fov_theta_range_deg[1] << "]");
  ROS_INFO_STREAM("- fov_phi_range: [" << fov_phi_range_deg[0] << ", "
                                       << fov_phi_range_deg[1] << "]");
  ROS_INFO_STREAM("- sensor_res_hor: " << sensor_res_hor_deg[0]);
  ROS_INFO_STREAM("- sensor_res_vert: " << sensor_res_vert_deg[0]);
  ROS_INFO_STREAM("- fov_depth: " << fov_depth);

  try {
    g_pointcloud_converter.init(fov_theta_range_deg, fov_phi_range_deg,
                                sensor_res_hor_deg, sensor_res_vert_deg,
                                fov_depth);
    ROS_DEBUG_STREAM("[Converter INIT] Spherical projection converter "
                       "initialized successfully.");
  } catch (const std::exception &e) {
    ROS_ERROR_STREAM("Exception during converter initialization: " << e.what());
    ros::shutdown();
    return;
  } catch (...) {
    ROS_ERROR_STREAM("Unknown exception during converter initialization!");
    ros::shutdown();
    return;
  }

  // --- 读取系统其余部分所需的参数 ---
  camData_.depth_maxdist = fov_depth;

  // 读取其他参数
  cv::FileNode depth_mindist_node = lidar_node["depth_mindist"];
  cv::FileNode k_depth_scaling_node = lidar_node["k_depth_scaling_factor"];

  if (!depth_mindist_node.empty()) {
    camData_.depth_mindist = (double)depth_mindist_node;
  } else {
    camData_.depth_mindist = 0.5; // 默认值
  }

  if (!k_depth_scaling_node.empty()) {
    camData_.k_depth_scaling_factor = (double)k_depth_scaling_node;
  } else {
    camData_.k_depth_scaling_factor = 1000.0; // 默认值
  }

  // 提供默认值以防配置文件中缺失
  if (camData_.depth_mindist <= 0)
    camData_.depth_mindist = 0.5;
  if (camData_.k_depth_scaling_factor <= 0)
    camData_.k_depth_scaling_factor = 1000.0;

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
    ROS_WARN_STREAM(
        "R_C_2_B or T_C_2_B not found in YAML. Assuming identity transform.");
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
  map_.setCameraParameters(fov_theta_range_deg,             // 水平FOV范围
                           fov_phi_range_deg,               // 垂直FOV范围
                           sensor_res_hor_deg,              // 水平分辨率
                           sensor_res_vert_deg,             // 垂直分辨率
                           camData_.k_depth_scaling_factor, // 深度缩放因子
                           camData_.depth_maxdist,          // 最大深度距离
                           camData_.depth_mindist           // 最小深度距离
  );

  ROS_INFO_STREAM("FOV theta: [" << fov_theta_range_deg[0] << ", "
                                 << fov_theta_range_deg[1] << "] deg");
  ROS_INFO_STREAM("FOV phi: [" << fov_phi_range_deg[0] << ", "
                               << fov_phi_range_deg[1] << "] deg");
  ROS_INFO_STREAM("Resolution hor: " << sensor_res_hor_deg[0] << " deg, vert: "
                                     << sensor_res_vert_deg[0] << " deg");
  ROS_INFO_STREAM("depth_mindist: " << camData_.depth_mindist
                                    << ", depth_maxdist: "
                                    << camData_.depth_maxdist);
  ROS_DEBUG_STREAM("========== setLidarConverterParams END ==========");

  fs.release();
}

int main(int argc, char **argv) {
  ROS_DEBUG_STREAM("========== MAIN START ==========");

  ros::init(argc, argv, "sogm_map");
  ros::NodeHandle node("~");

  ROS_INFO_STREAM("ROS node initialized");

  node.param<std::string>("frame_id", frame_id_, "map");
  node.param<std::string>("child_frame_id", child_frame_id_, "base_link");

  std::string filename;
  node.param<std::string>("paramfile/path", filename, "config.yaml");
  std::cout << "parameter file: " << filename << std::endl;

  /*
  // 设置调试级别 - 可以通过参数控制
  std::string debug_level_str;
  node.param<std::string>("debug_level", debug_level_str, "none");

  PCSOGMMap::DebugLevel debug_level = PCSOGMMap::DEBUG_NONE;
  if (debug_level_str == "error") {
      debug_level = PCSOGMMap::DEBUG_ERROR;
  } else if (debug_level_str == "warning") {
      debug_level = PCSOGMMap::DEBUG_WARNING;
  } else if (debug_level_str == "info") {
      debug_level = PCSOGMMap::DEBUG_INFO;
  } else if (debug_level_str == "verbose") {
      debug_level = PCSOGMMap::DEBUG_VERBOSE;
  } else if (debug_level_str == "all") {
      debug_level = PCSOGMMap::DEBUG_ALL;
  }

  PCSOGMMap::setDebugLevel(debug_level);
  ROS_INFO_STREAM("Debug level set to: " << debug_level_str);
  */
  ROS_INFO_STREAM("Debug level usage deprecated, using ROS logging levels.");

  ROS_INFO_STREAM("Initializing map...");
  try {
    map_.init(filename);
    ROS_INFO_STREAM("Map initialized successfully");
  } catch (const std::exception &e) {
    ROS_ERROR_STREAM("Exception during map initialization: " << e.what());
    return -1;
  } catch (...) {
    ROS_ERROR_STREAM("Unknown exception during map initialization!");
    return -1;
  }

  // --- 参数初始化逻辑更新 ---
  ROS_INFO_STREAM("Setting LiDAR converter parameters...");
  setLidarConverterParams(filename);

  map_update_timer_ = node.createTimer(ros::Duration(0.05), updateMapCallback);
  map_vis_timer_ = node.createTimer(ros::Duration(1.0), visualizeMapCallback);

  ROS_INFO_STREAM("Creating subscribers and synchronizer...");
  pointcloud_sub_.reset(
      new message_filters::Subscriber<sensor_msgs::PointCloud2>(
          node, "/pointcloud", 1));
  odom_sub_.reset(
      new message_filters::Subscriber<nav_msgs::Odometry>(node, "/odom", 1));
  sync_pointcloud_odom_.reset(
      new message_filters::Synchronizer<SyncPolicyPointCloudOdom>(
          SyncPolicyPointCloudOdom(1), *pointcloud_sub_, *odom_sub_));
  sync_pointcloud_odom_->registerCallback(
      boost::bind(pointCloudOdomCallback, _1, _2));

  ROS_INFO_STREAM("Creating publishers...");
  local_update_range_pub_ =
      node.advertise<visualization_msgs::Marker>("/map/range/local", 10);
  slide_global_map_range_pub_ =
      node.advertise<visualization_msgs::Marker>("/map/range/slide", 10);
  local_map_state_pub_ =
      node.advertise<multilayer::VoxelGridMsgArray>("/map/local_state", 10);
  generated_depth_pub_ =
      node.advertise<sensor_msgs::Image>("/generated_depth", 10);

  depth_need_update_ = false;

  ROS_INFO_STREAM("Node setup complete, starting ROS spin...");
  ROS_INFO_STREAM("Waiting for point cloud and odometry messages...");

  ros::spin();

  ROS_DEBUG_STREAM("========== MAIN END ==========");
  return 0;
}