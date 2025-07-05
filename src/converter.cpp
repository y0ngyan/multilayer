#include "converter.hpp"
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>

// 角度转弧度
static inline double degToRad(double deg) {
    return deg * M_PI / 180.0;
}

PointCloudToDepthMap::PointCloudToDepthMap(){}

PointCloudToDepthMap::~PointCloudToDepthMap() {}

void PointCloudToDepthMap::init(const std::vector<double>& fov_theta_range_deg,
                    const std::vector<double>& fov_phi_range_deg,
                    const std::vector<double>& sensor_res_hor_deg,
                    const std::vector<double>& sensor_res_vert_deg,
                    double fov_depth) {
    loadParams(fov_theta_range_deg, fov_phi_range_deg, sensor_res_hor_deg, sensor_res_vert_deg, fov_depth);
    setupDepthMap();
}

void PointCloudToDepthMap::loadParams(const std::vector<double>& fov_theta_range_deg,
                    const std::vector<double>& fov_phi_range_deg,
                    const std::vector<double>& sensor_res_hor_deg,
                    const std::vector<double>& sensor_res_vert_deg,
                    const double fov_depth){
    fov_theta_range_deg_ = fov_theta_range_deg;
    fov_phi_range_deg_ = fov_phi_range_deg;
    sensor_res_hor_deg_ = sensor_res_hor_deg;
    sensor_res_vert_deg_ = sensor_res_vert_deg;
    fov_depth_ = fov_depth;

    // 转换为弧度
    for(double deg : fov_theta_range_deg_) fov_theta_range_rad_.push_back(degToRad(deg));
    for(double deg : fov_phi_range_deg_)   fov_phi_range_rad_.push_back(degToRad(deg));
    for(double deg : sensor_res_hor_deg_)  sensor_res_hor_rad_.push_back(degToRad(deg));
    for(double deg : sensor_res_vert_deg_) sensor_res_vert_rad_.push_back(degToRad(deg));

    fov_theta_min_rad_ = fov_theta_range_rad_.front();
    fov_theta_max_rad_ = fov_theta_range_rad_.back();
    fov_phi_min_rad_ = fov_phi_range_rad_.front();
    fov_phi_max_rad_ = fov_phi_range_rad_.back();
}

void PointCloudToDepthMap::setupDepthMap() {
    polar_width_ = 0;
    polar_height_ = 0;
    polar_M_.clear();
    polar_N_.clear();
    
    for (size_t i = 1; i < fov_theta_range_rad_.size(); i++) {
        int len = ceil((fov_theta_range_rad_[i] - fov_theta_range_rad_[i - 1]) / sensor_res_hor_rad_[i - 1]);
        polar_M_.push_back(len);
        polar_width_ += len;
    }
    for (size_t i = 1; i < fov_phi_range_rad_.size(); i++) {
        int len = ceil((fov_phi_range_rad_[i] - fov_phi_range_rad_[i - 1]) / sensor_res_vert_rad_[i - 1]);
        polar_N_.push_back(len);
        polar_height_ += len;
    }
    std::cout << "Depth map size calculated: " << polar_width_ << " (width) x " << polar_height_ << " (height)" << std::endl;
}


cv::Mat PointCloudToDepthMap::update(const pcl::PointCloud<pcl::PointXYZ> & cloud) {
    cv::Mat depth_map = cv::Mat::zeros(polar_height_, polar_width_, CV_32FC1);
    depth_map.setTo(-1.0f); // -1 表示无测量值

    for (const auto& point : cloud.points) {
        Eigen::Vector3f p(point.x, point.y, point.z);
        if (p.norm() > 0 && p.norm() < fov_depth_) {
            PolarPoint polar_p;
            euc2polar(p, polar_p);
            
            if (polar_p.theta_idx >= 0 && polar_p.theta_idx < polar_width_ &&
                polar_p.phi_idx >= 0 && polar_p.phi_idx < polar_height_) {
                
                float& current_depth = depth_map.at<float>(polar_p.phi_idx, polar_p.theta_idx);
                if (current_depth < 0 || polar_p.r < current_depth) {
                    current_depth = polar_p.r;
                }
            }
        }
    }

    return depth_map;
}

void PointCloudToDepthMap::euc2polar(const Eigen::Vector3f& euc_pt, PolarPoint& polar_pt) const {
    polar_pt.r = euc_pt.norm();
    polar_pt.theta_rad = atan2(euc_pt.y(), euc_pt.x());
    polar_pt.phi_rad = atan2(euc_pt.z(), euc_pt.head<2>().norm());

    if (polar_pt.theta_rad < fov_theta_min_rad_ || polar_pt.theta_rad > fov_theta_max_rad_ ||
        polar_pt.phi_rad < fov_phi_min_rad_ || polar_pt.phi_rad > fov_phi_max_rad_) {
        polar_pt.theta_idx = -1;
        polar_pt.phi_idx = -1;
    } else {
        polar_pt.theta_idx = rad2idx(polar_pt.theta_rad, true);
        polar_pt.phi_idx = rad2idx(polar_pt.phi_rad, false);
    }
}


int PointCloudToDepthMap::rad2idx(float rad, bool is_horizontal) const {
    int idx = 0;
    if (is_horizontal) {
        if (fabs(rad - fov_theta_max_rad_) < sensor_res_hor_rad_.back()) {
            return polar_width_ - 1;
        }
        for (size_t i = 1; i < fov_theta_range_rad_.size(); ++i) {
            if (rad > fov_theta_range_rad_[i]) {
                idx += polar_M_[i-1];
            } else {
                idx += floor((rad - fov_theta_range_rad_[i-1]) / sensor_res_hor_rad_[i-1]);
                return idx;
            }
        }
    } else {
        if (fabs(rad - fov_phi_max_rad_) < sensor_res_vert_rad_.back()) {
            return 0;
        }
        for (size_t i = 1; i < fov_phi_range_rad_.size(); ++i) {
            if (rad > fov_phi_range_rad_[i]) {
                idx += polar_N_[i-1];
            } else {
                idx += floor((rad - fov_phi_range_rad_[i-1]) / sensor_res_vert_rad_[i-1]);
                return polar_height_ - 1 - idx; // 翻转索引，深度图纵向索引从上到下为0~polar_height_-1
            }
        }
    }
    return idx;
}