#include "PointcloudMultiLayerSOGMMap.hpp"
#include <set>

// 调试级别静态变量初始化
PCSOGMMap::DebugLevel PCSOGMMap::debug_level_ = PCSOGMMap::DEBUG_NONE;

// 调试输出宏定义
#define DEBUG_PRINT(level, message) \
    do { \
        if (PCSOGMMap::getDebugLevel() >= level) { \
            debugPrint(level, message); \
        } \
    } while(0)

#define DEBUG_ERROR(message) DEBUG_PRINT(PCSOGMMap::DEBUG_ERROR, "[ERROR] " + std::string(message))
#define DEBUG_WARNING(message) DEBUG_PRINT(PCSOGMMap::DEBUG_WARNING, "[WARNING] " + std::string(message))
#define DEBUG_INFO(message) DEBUG_PRINT(PCSOGMMap::DEBUG_INFO, "[INFO] " + std::string(message))
#define DEBUG_VERBOSE(message) DEBUG_PRINT(PCSOGMMap::DEBUG_VERBOSE, "[VERBOSE] " + std::string(message))
#define DEBUG_ALL(message) DEBUG_PRINT(PCSOGMMap::DEBUG_ALL, "[DEBUG] " + std::string(message))

PCSOGMMap::PCSOGMMap()
{
}

PCSOGMMap::~PCSOGMMap()
{
    // 1. 清理所有块并归还到池中
    for (size_t i = 0; i < blocks_.size(); ++i) {
        if (blocks_[i] != nullptr) {
            // 先释放块内的所有体素
            blocks_[i]->free_all_voxels(*voxel_pool_);
            // 然后将块归还到池中
            block_pool_->release(blocks_[i]);
            blocks_[i] = nullptr;
        }
    }
    
    // 2. 清空容器
    blocks_.clear();
    active_block_indices_.clear();
    
    DEBUG_INFO("析构完成，所有资源已释放");
}

// 调试控制函数实现
void PCSOGMMap::setDebugLevel(DebugLevel level) {
    debug_level_ = level;
}

PCSOGMMap::DebugLevel PCSOGMMap::getDebugLevel() {
    return debug_level_;
}

void PCSOGMMap::enableDebug(bool enable) {
    debug_level_ = enable ? DEBUG_ALL : DEBUG_NONE;
}

void PCSOGMMap::disableDebug() {
    debug_level_ = DEBUG_NONE;
}

void PCSOGMMap::debugPrint(DebugLevel level, const std::string& message) const {
    if (debug_level_ >= level) {
        std::cout << message << std::endl;
    }
}

// 从yaml文件中读取地图参数
// 地图分辨率、地图尺寸，计算分辨率导数
// 计算地图体素数量
// 判断地图大小是否过大
// 初始化相机位置为原点
// 初始化光线投射计数器、占用值初始化为unknown
// 初始化命中和命中数计数器、命中计数器、遍历标志位（射线投影是否穿过栅格？？）、光线结束标志位
// 读取概率参数，命中概率、未命中概率、最小概率、最大概率、占用概率
// 计算概率值对数
void PCSOGMMap::init(std::string filename)
{
    cv::FileStorage fs(filename, cv::FileStorage::READ);
    if (!fs.isOpened())
    {
        DEBUG_ERROR("无法打开配置文件: " + filename);
        return;
    }

    // 读取地图基本参数
    cv::FileNode OccMap_node = fs["OccMap"];
    sub_voxel_res_ = (double)(OccMap_node["resolution"]);
    sub_voxel_res_inv_ = 1.0 / sub_voxel_res_;
    
    // 初始化多分辨率参数
    voxel_depth_ = (int)(OccMap_node["voxel_depth"]);
    block_depth_ = (int)(OccMap_node["block_depth"]);

    near_distance_threshold_ = (double)(OccMap_node["near_distance_threshold"]);
    far_distance_threshold_ = (double)(OccMap_node["far_distance_threshold"]);

    MIN_VALID_RATIO_SUB_ = (float)(OccMap_node["min_valid_ratio_sub"]);
    MIN_VALID_RATIO_VOXEL_ = (float)(OccMap_node["min_valid_ratio_voxel"]);
    MIN_VALID_RATIO_BLOCK_ = (float)(OccMap_node["min_valid_ratio_block"]);

    MIN_VALID_RATIO_RATIO_ = (double)(OccMap_node["min_valid_ratio_ratio"]);

    depth_threshold_subvoxel_ = (double)(OccMap_node["depth_threshold_subvoxel"]);
    depth_threshold_voxel_ = (double)(OccMap_node["depth_threshold_voxel"]);
    depth_threshold_block_ = (double)(OccMap_node["depth_threshold_block_"]);

    valid_ratio_base_ = (double)(OccMap_node["valid_ratio_base"]);
    valid_ratio_min_ = (double)(OccMap_node["valid_ratio_min"]);
    distance_decay_rate_ = (double)(OccMap_node["distance_decay_rate"]);
    consistency_factor_ = (double)(OccMap_node["consistency_factor"]);
    
    // 读取基于比例的性能优化参数
    occlusion_ratio_threshold_ = (double)(OccMap_node["occlusion_ratio_threshold"]);
    free_ratio_threshold_ = (double)(OccMap_node["free_ratio_threshold"]);

    min_sample_pixels_ = (int)(OccMap_node["min_sample_pixels"]);
    max_std_dev_ = (double)(OccMap_node["max_std_dev"]);
    
    // 读取金字塔阈值参数
    pyramid_area_threshold_[0] = (int)(OccMap_node["pyramid_area_threshold_level0"]);
    pyramid_area_threshold_[1] = (int)(OccMap_node["pyramid_area_threshold_level1"]);
    pyramid_area_threshold_[2] = (int)(OccMap_node["pyramid_area_threshold_level2"]);
    pyramid_area_threshold_[3] = (int)(OccMap_node["pyramid_area_threshold_level3"]);
    min_width_pixels_ = (int)(OccMap_node["min_width_pixels"]);  // 默认最小宽度像素数
    min_height_pixels_ = (int)(OccMap_node["min_height_pixels"]); // 默认最小高度像素数

    // 验证金字塔阈值参数的有效性
    for (int i = 0; i < 4; ++i) {
        if (pyramid_area_threshold_[i] <= 0) {
            DEBUG_WARNING("金字塔阈值 level " + std::to_string(i) + " 无效，使用默认值");
            // 使用默认值
            int default_thresholds[4] = {64, 256, 1024, 4096};
            pyramid_area_threshold_[i] = default_thresholds[i];
        }
    }
    
    // 确保阈值按递增顺序排列
    for (int i = 1; i < 4; ++i) {
        if (pyramid_area_threshold_[i] <= pyramid_area_threshold_[i-1]) {
            DEBUG_WARNING("金字塔阈值未按递增顺序排列，自动调整");
            pyramid_area_threshold_[i] = pyramid_area_threshold_[i-1] * 2;
        }
    }

    // 计算各级分辨率和单位数量
    subvoxel_num_in_voxel_ = (1 << voxel_depth_);  // 2^voxel_depth
    subvoxel_num_in_voxel_square_ = subvoxel_num_in_voxel_ * subvoxel_num_in_voxel_;
    total_subvoxel_in_voxel_ = subvoxel_num_in_voxel_ * subvoxel_num_in_voxel_ * subvoxel_num_in_voxel_;
    
    voxel_num_in_block_ = (1 << (block_depth_ - voxel_depth_));  // 2^(block_depth - voxel_depth)
    voxel_num_in_block_square_ = voxel_num_in_block_ * voxel_num_in_block_;
    total_voxel_in_block_ = voxel_num_in_block_ * voxel_num_in_block_ * voxel_num_in_block_;

    // 局部坐标变化
    voxel_to_block_depth_ = block_depth_ - voxel_depth_;
    local_subvoxel_mask_ = (1 << voxel_depth_) - 1;
    local_voxel_mask_ = (1 << voxel_to_block_depth_) - 1;
    voxel_depth_double_ = 2 * voxel_depth_;
    voxel_to_block_depth_double_ = 2 * voxel_to_block_depth_;
    
    // 计算不同层级的分辨率
    voxel_res_ = sub_voxel_res_ * subvoxel_num_in_voxel_;
    block_res_ = voxel_res_ * voxel_num_in_block_;
    voxel_res_inv_ = 1.0 / voxel_res_;
    block_res_inv_ = 1.0 / block_res_;
    
    // 读取地图尺寸参数
    double map_x = (double)(OccMap_node["map_x"]);
    double map_y = (double)(OccMap_node["map_y"]);
    double map_z = (double)(OccMap_node["map_z"]);
    map_size_ = Eigen::Vector3d(map_x, map_y, map_z);
    
    // 计算地图块数量
    int block_x = std::ceil(map_x / block_res_);
    int block_y = std::ceil(map_y / block_res_);
    int block_z = std::ceil(map_z / block_res_);
    block_num_ = Eigen::Vector3i(block_x, block_y, block_z);
    
    block_num_x_ = block_num_[0];
    block_num_xy_ = block_num_x_ * block_num_[1];
    block_num_z_ = block_num_[2];
    block_num_yz_ = block_num_[1] * block_num_z_;
    
    // 初始化相机位置为原点
    camera_pos_ = Eigen::Vector3d(0, 0, 0);
    // 初始化原点位置 (默认在地图中心)
    origin_block_ = computeBlockOrigin(camera_pos_);

    raycast_num_ = 0;
    
    // 检查地图大小是否合理
    int total_blocks = block_num_[0] * block_num_[1] * block_num_[2];
    if (total_blocks <= 0 || total_blocks > INT_MAX * 0.75) {
        DEBUG_ERROR("地图块数量不合理: " + std::to_string(total_blocks));
        return;
    }
    DEBUG_INFO("Creating block pool with " + std::to_string(total_blocks) + " blocks");
    block_pool_ = std::make_unique<ObjectPool<Block>>(total_blocks);

    double expected_active_ratio = 0.025; // 预期只有5%的块会是活动的
    double expected_voxel_ratio = 0.05;   // 预期只有10%的体素会被分配
    size_t initial_voxel_pool_size = static_cast<size_t>(
        total_blocks * total_voxel_in_block_ * expected_active_ratio * expected_voxel_ratio
    );
    DEBUG_INFO("Creating voxel pool with " + std::to_string(initial_voxel_pool_size) + " voxels");
    voxel_pool_ = std::make_unique<ObjectPool<Voxel>>(initial_voxel_pool_size);
    
    // 初始化块数组
    DEBUG_INFO("Initializing " + std::to_string(total_blocks) + " blocks");
    blocks_.resize(total_blocks);
    for (int i = 0; i < total_blocks; ++i) {
        // blocks_[i] = block_pool_->acquire(); // 从池中获取Block对象
        try {
            blocks_[i] = block_pool_->acquire();
            if (blocks_[i] == nullptr) {
                DEBUG_ERROR("Failed to acquire block " + std::to_string(i));
                return;
            }
        } catch (const std::exception& e) {
            DEBUG_ERROR("Exception when acquiring block " + std::to_string(i) + ": " + std::string(e.what()));
            return;
        }
    }
    DEBUG_INFO("Successfully initialized all blocks");

    flag_traverse_ = std::vector<char>(total_blocks, 0);
    flag_rayend_ = std::vector<char>(total_blocks, 0);

    integral_images_ready_ = false;
    
    // 设置多线程投影的线程数
    num_projection_threads_ = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    num_projection_threads_ = std::min(num_projection_threads_, 16);
    DEBUG_INFO("Using " + std::to_string(num_projection_threads_) + " threads for voxel projection");

    // 读取占据概率参数
    cv::FileNode Prob_node = fs["Probability"];
    double prob_hit = (float)(Prob_node["p_hit"]);
    double prob_miss = (float)(Prob_node["p_miss"]);
    double prob_min = (float)(Prob_node["p_min"]);
    double prob_max = (float)(Prob_node["p_max"]);
    double prob_occupancy = (float)(Prob_node["p_occ"]);

    // 计算对数概率值
    prob_hit_log_ = logit(prob_hit);
    prob_miss_log_ = logit(prob_miss);
    clamp_min_log_ = logit(prob_min);
    clamp_max_log_ = logit(prob_max);
    min_occupancy_log_ = logit(prob_occupancy);

    DEBUG_VERBOSE("prob_hit: " + std::to_string(prob_hit) + ", logit: " + std::to_string(prob_hit_log_));
    DEBUG_VERBOSE("prob_miss: " + std::to_string(prob_miss) + ", logit: " + std::to_string(prob_miss_log_));
    DEBUG_VERBOSE("prob_min: " + std::to_string(prob_min) + ", logit: " + std::to_string(clamp_min_log_));
    DEBUG_VERBOSE("prob_max: " + std::to_string(prob_max) + ", logit: " + std::to_string(clamp_max_log_));
    DEBUG_VERBOSE("prob_occupancy: " + std::to_string(prob_occupancy) + ", logit: " + std::to_string(min_occupancy_log_));

    // 初始化数据结构
    slideClearIndex_.clear();

    // 初始化完成
    DEBUG_INFO("初始化完成, 地图尺寸: " + std::to_string(map_x) + " x " + std::to_string(map_y) + " x " + std::to_string(map_z) + " m");
    DEBUG_INFO("子体素分辨率: " + std::to_string(sub_voxel_res_) + " m, 体素分辨率: " + std::to_string(voxel_res_) 
              + " m, 块分辨率: " + std::to_string(block_res_) + " m");
    DEBUG_INFO("块数量: [" + std::to_string(block_num_[0]) + ", " + std::to_string(block_num_[1]) + ", " + std::to_string(block_num_[2]) + "] 总块数: " + std::to_string(total_blocks));
    DEBUG_VERBOSE("金字塔: " + std::to_string(pyramid_area_threshold_[0]) + ", " 
              + std::to_string(pyramid_area_threshold_[1]) + ", " + std::to_string(pyramid_area_threshold_[2]) + ", " 
              + std::to_string(pyramid_area_threshold_[3]));
    DEBUG_VERBOSE("金字塔最小宽度像素数: " + std::to_string(min_width_pixels_) + ", 最小高度像素数: " + std::to_string(min_height_pixels_));
    DEBUG_VERBOSE("比例参数: occlusion_ratio_threshold: " + std::to_string(occlusion_ratio_threshold_)
              + ", free_ratio_threshold: " + std::to_string(free_ratio_threshold_));
    DEBUG_VERBOSE("最小采样像素数: " + std::to_string(min_sample_pixels_));
    DEBUG_VERBOSE("最大标准差阈值: " + std::to_string(max_std_dev_));
    fs.release();
}

void PCSOGMMap::setCameraParameters(const std::vector<double>& fov_theta_range_deg,
                                     const std::vector<double>& fov_phi_range_deg,
                                     const std::vector<double>& sensor_res_hor_deg,
                                     const std::vector<double>& sensor_res_vert_deg,
                                     double k_depth_scaling_factor,
                                     double depth_maxdist,
                                     double depth_mindist) {
    
    // === 球面投影参数设置 ===
    if (fov_theta_range_deg.size() < 2 || fov_phi_range_deg.size() < 2 ||
        sensor_res_hor_deg.size() != fov_theta_range_deg.size() - 1 ||
        sensor_res_vert_deg.size() != fov_phi_range_deg.size() - 1) {
        DEBUG_ERROR("Invalid FOV range or resolution parameters");
        return;
    }
    
    // 存储角度范围和分辨率参数
    std::vector<double> fov_theta_range_deg_;
    std::vector<double> fov_phi_range_deg_;
    std::vector<double> sensor_res_hor_deg_;
    std::vector<double> sensor_res_vert_deg_;
    fov_theta_range_deg_ = fov_theta_range_deg;
    fov_phi_range_deg_ = fov_phi_range_deg;
    sensor_res_hor_deg_ = sensor_res_hor_deg;
    sensor_res_vert_deg_ = sensor_res_vert_deg;
    
    // 转换为弧度
    fov_theta_range_rad_.clear();
    fov_phi_range_rad_.clear();
    sensor_res_hor_rad_.clear();
    sensor_res_vert_rad_.clear();
    
    for (double deg : fov_theta_range_deg_) {
        fov_theta_range_rad_.push_back(deg * M_PI / 180.0);
    }
    for (double deg : fov_phi_range_deg_) {
        fov_phi_range_rad_.push_back(deg * M_PI / 180.0);
    }
    for (double deg : sensor_res_hor_deg_) {
        sensor_res_hor_rad_.push_back(deg * M_PI / 180.0);
    }
    for (double deg : sensor_res_vert_deg_) {
        sensor_res_vert_rad_.push_back(deg * M_PI / 180.0);
    }
    
    // 设置FOV边界
    fov_theta_min_rad_ = fov_theta_range_rad_.front();
    fov_theta_max_rad_ = fov_theta_range_rad_.back();
    fov_phi_min_rad_ = fov_phi_range_rad_.front();
    fov_phi_max_rad_ = fov_phi_range_rad_.back();
    
    // 深度图尺寸
    setupDepthMapSize();
    
    // === 深度图参数设置 ===
    k_depth_scaling_factor_ = k_depth_scaling_factor;
    inv_depth_scaling_factor_ = 1.0 / k_depth_scaling_factor_;
    depth_maxdist_ = depth_maxdist;
    depth_mindist_ = depth_mindist;
    
    DEBUG_INFO("球面投影参数设置完成:");
    DEBUG_INFO("  水平FOV: [" + std::to_string(fov_theta_range_deg_[0]) + "°, " 
              + std::to_string(fov_theta_range_deg_.back()) + "°]");
    DEBUG_INFO("  垂直FOV: [" + std::to_string(fov_phi_range_deg_[0]) + "°, " 
              + std::to_string(fov_phi_range_deg_.back()) + "°]");
    DEBUG_INFO("  深度图尺寸: " + std::to_string(depth_width_) + "x" + std::to_string(depth_height_));
    DEBUG_INFO("  深度范围: [" + std::to_string(depth_mindist_) + "m, " + std::to_string(depth_maxdist_) + "m]");
}

void PCSOGMMap::setupDepthMapSize() {
    depth_width_ = 0;
    depth_height_ = 0;
    polar_M_.clear();
    polar_N_.clear();
    
    // 计算水平方向的像素数量
    for (size_t i = 1; i < fov_theta_range_rad_.size(); i++) {
        int len = ceil((fov_theta_range_rad_[i] - fov_theta_range_rad_[i - 1]) / sensor_res_hor_rad_[i - 1]);
        polar_M_.push_back(len);
        depth_width_ += len;
    }
    
    // 计算垂直方向的像素数量
    for (size_t i = 1; i < fov_phi_range_rad_.size(); i++) {
        int len = ceil((fov_phi_range_rad_[i] - fov_phi_range_rad_[i - 1]) / sensor_res_vert_rad_[i - 1]);
        polar_N_.push_back(len);
        depth_height_ += len;
    }
    
    DEBUG_VERBOSE("Calculated depth map size: " + std::to_string(depth_width_) + " (width) x " 
              + std::to_string(depth_height_) + " (height)");
}

void PCSOGMMap::update(pcl::PointCloud<pcl::PointXYZ> *ptws_hit_ptr, pcl::PointCloud<pcl::PointXYZ> *ptws_miss_ptr,
        const cv::Mat &depth_image, const Eigen::Matrix3d &R_C_2_W,
        const Eigen::Vector3d &T_C_2_W, Eigen::Vector3d camera_pos){

    DEBUG_ALL("========== PCSOGMMap::update START ==========");
    DEBUG_VERBOSE("Thread ID: " + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())));
    DEBUG_VERBOSE("Input parameters:");
    DEBUG_VERBOSE("- Hit points: " + std::to_string(ptws_hit_ptr ? ptws_hit_ptr->points.size() : 0));
    DEBUG_VERBOSE("- Miss points: " + std::to_string(ptws_miss_ptr ? ptws_miss_ptr->points.size() : 0));
    DEBUG_VERBOSE("- Depth image: " + std::to_string(depth_image.rows) + "x" + std::to_string(depth_image.cols) + 
               ", type: " + std::to_string(depth_image.type()));
    DEBUG_VERBOSE("- Camera position: (" + std::to_string(camera_pos.x()) + ", " + std::to_string(camera_pos.y()) + ", " + std::to_string(camera_pos.z()) + ")");

    static int update_count = 0;
    update_count++;
    
    // 每100次更新打印一次内存使用情况
    if (update_count % 100 == 0) {
        auto block_stats = block_pool_->getStats();
        auto voxel_stats = voxel_pool_->getStats();
        
        DEBUG_INFO("Update #" + std::to_string(update_count) 
                  + " - Active blocks: " + std::to_string(active_block_indices_.size())
                  + ", Block pool: " + std::to_string(block_stats.used_count) + "/" + std::to_string(block_stats.total_capacity)
                  + ", Voxel pool: " + std::to_string(voxel_stats.used_count) + "/" + std::to_string(voxel_stats.total_capacity));
                  
        // 如果使用率过高，发出警告
        if (voxel_stats.used_count > voxel_stats.total_capacity * 0.9) {
            DEBUG_WARNING("Voxel pool usage is very high!");
        }
    }

    // 打印深度图中心像素值用于调试
    // if (depth_width_ > 0 && depth_height_ > 0) {
    //     int center_u = depth_width_ / 2;
    //     int center_v = depth_height_ / 2;
        
    //     if (center_u < depth_image.cols && center_v < depth_image.rows) {
    //         float center_pixel_raw = depth_image.at<float>(center_v, center_u);
    //         double center_pixel_depth = static_cast<double>(center_pixel_raw) * inv_depth_scaling_factor_;
            
    //         std::cout << "[PCSOGMMap DEBUG] Depth image center pixel (" << center_u << ", " << center_v << "): "
    //                   << "raw=" << center_pixel_raw << ", depth=" << center_pixel_depth << "m" << std::endl;
    //     }
    // }

    DEBUG_VERBOSE("Starting slideMap...");
    ros::Time t1 = ros::Time::now();
    slideMap(camera_pos);
    ros::Time t2 = ros::Time::now();
    DEBUG_VERBOSE("slideMap completed in " + std::to_string((t2 - t1).toSec() * 1000) + " ms");
    
    DEBUG_VERBOSE("Starting raycastProcess...");
    t1 = ros::Time::now();
    raycastProcess(ptws_hit_ptr, ptws_miss_ptr, camera_pos);
    t2 = ros::Time::now();
    DEBUG_VERBOSE("raycastProcess completed in " + std::to_string((t2 - t1).toSec() * 1000) + " ms");
    
    DEBUG_VERBOSE("Starting voxelPolarProjectionProcessWithRaycast...");
    t1 = ros::Time::now();
    voxelPolarProjectionProcessWithRaycast(depth_image, R_C_2_W, T_C_2_W);
    t2 = ros::Time::now();
    DEBUG_VERBOSE("voxelPolarProjectionProcessWithRaycast completed in " + std::to_string((t2 - t1).toSec() * 1000) + " ms");
    
    DEBUG_ALL("========== PCSOGMMap::update END ==========");
}

// slide map
void PCSOGMMap::slideMap(const Eigen::Vector3d camera_pos)
{
    slideClearIndex_.clear();

    Eigen::Vector3i new_origin_block;
    Eigen::Vector3i block_shift;

    camera_pos_ = camera_pos;
    new_origin_block = computeBlockOrigin(camera_pos);

    block_shift = new_origin_block - origin_block_;
    if (block_shift(0) == 0 && block_shift(1) == 0 && block_shift(2) == 0)
    {
        return;
    }
    // 处理块级别的滑动
    postShiftBlocks(origin_block_, new_origin_block);
    // 更新原点块
    origin_block_ = new_origin_block;
}

Eigen::Vector3i PCSOGMMap::computeBlockOrigin(const Eigen::Vector3d &camera_pos)
{
    Eigen::Vector3i new_origin_block;
    // 将相机坐标转换为块索引
    worldToBlockIdx(camera_pos, new_origin_block);
    // 计算原点偏移量，使相机位于地图中心
    for (size_t i = 0; i < 3; i++)
    {
        new_origin_block[i] = new_origin_block[i] - (block_num_[i] >> 1);
    }
    return new_origin_block;
}

void PCSOGMMap::postShiftBlocks(const Eigen::Vector3i origin_block, const Eigen::Vector3i new_origin_block)
{
    Eigen::Vector3i clear_width;
    Eigen::Vector3i block_shift;
    block_shift = new_origin_block - origin_block;
    // 计算每个维度需要清除的块数量
    for (size_t i = 0; i < 3; i++)
    {
        clear_width[i] = std::min(abs(block_shift[i]), block_num_[i]);
    }
    // 对每个维度进行处理
    for (size_t i = 0; i < 3; i++)
    {
        if (block_shift[i] > 0)
        {
            // 正向滑动，清除前方的块
            getAndClearBlockSlice(0, clear_width[i], i);
        }
        else if (block_shift[i] < 0)
        {
            // 负向滑动，清除后方的块
            getAndClearBlockSlice(block_num_[i] - clear_width[i], clear_width[i], i);
        }
    }
}

void PCSOGMMap::getAndClearBlockSlice(const int i, const int width, const int dimension)
{
    // set minimum dimensions
    int ixyz_min[3] = {0, 0, 0};
    ixyz_min[dimension] = i;

    // set max dimensions
    int ixyz_max[3] = {block_num_(0), block_num_(1), block_num_(2)};
    ixyz_max[dimension] = i + width;

    Eigen::Vector3i ixyz;
    int local_linear_idx;
    for (int ix = ixyz_min[0]; ix < ixyz_max[0]; ix++)
    {
        for (int iy = ixyz_min[1]; iy < ixyz_max[1]; iy++)
        {
            for (int iz = ixyz_min[2]; iz < ixyz_max[2]; iz++)
            {
                ixyz(0) = ix + origin_block_(0);
                ixyz(1) = iy + origin_block_(1);
                ixyz(2) = iz + origin_block_(2);

                blockIdxToLocalLinear(ixyz, local_linear_idx);
                // 重置该块
                resetBlock(local_linear_idx);
                slideClearIndex_.push_back(local_linear_idx);
            }
        }
    }
}

void PCSOGMMap::resetBlock(int block_idx)
{
    // 检查块索引是否有效
    if (block_idx < 0 || block_idx >= blocks_.size() || blocks_[block_idx] == nullptr) {
        return;
    }
    Block* block = blocks_[block_idx];
    // 确保块指针有效
    if (block == nullptr) {
        return;
    }
    // **** 核心改动：将内部的 Voxel 归还到池中 ****
    block->free_all_voxels(*voxel_pool_);
    // 重置块的状态
    block->occupancy_value_ = 0.0f;
    block->is_free_ = true;
    block->layer_ = LayerType::BLOCK;

    // 从活动索引中移除这个块
    active_block_indices_.erase(block_idx);
}

// main interface
std::vector<int> *PCSOGMMap::getSlideClearIndex()
{
    return &slideClearIndex_;
}

const std::vector<PCSOGMMap::LayerVoxel>& PCSOGMMap::getNewOccupiedLayerVoxels() const {
    return new_occupied_voxels_;
}

// 获取新空闲的多层级体素
const std::vector<PCSOGMMap::LayerVoxel>& PCSOGMMap::getNewFreedLayerVoxels() const {
    return new_freed_voxels_;
}

float PCSOGMMap::getOccupancy(const Eigen::Vector3d pos)
{
    Eigen::Vector3i block_idx;
    worldToBlockIdx(pos, block_idx);
    int index;
    blockIdxToLocalLinear(block_idx, index);
    if (index < 0 || index >= blocks_.size() || blocks_[index] == nullptr)
    {
        return -1.0; // Invalid block index
    }
    Block *block = blocks_[index];
    return block->occupancy_value_;
}

bool PCSOGMMap::isOccupied(const Eigen::Vector3i block_idx)
{
    int index;
    blockIdxToLocalLinear(block_idx, index);
    return isOccupied(index);
}

bool PCSOGMMap::isOccupied(const Eigen::Vector3d pos)
{
    Eigen::Vector3i block_idx;
    worldToBlockIdx(pos, block_idx);
    int index;
    blockIdxToLocalLinear(block_idx, index);
    return isOccupied(index);
}

bool PCSOGMMap::isOccupied(const int index)
{
    if (index < 0 || index >= blocks_.size() || blocks_[index] == nullptr)
    {
        return false; // Invalid block index
    }
    Block *block = blocks_[index];
    return !block->is_free();
}

bool PCSOGMMap::isOccupiedPrecise(const Eigen::Vector3d& pos)
{
    // 1. 先检查块级别
    Eigen::Vector3i block_idx;
    worldToBlockIdx(pos, block_idx);
    int block_linear_idx;
    blockIdxToLocalLinear(block_idx, block_linear_idx);
    
    if (block_linear_idx < 0 || block_linear_idx >= blocks_.size() || blocks_[block_linear_idx] == nullptr)
    {
        return false; // Invalid block index
    }
    
    Block *block = blocks_[block_linear_idx];
    
    // 如果块是空闲的，直接返回false
    if (block->is_free()) {
        return false;
    }
    
    // 2. 根据块的层级进行精确检查
    switch (block->layer_) {
        case LayerType::BLOCK: {
            // 块级别：直接返回块的占据状态
            return !block->is_free();
        }
        
        case LayerType::VOXEL: {
            if (!block->is_voxel_allocated_) {
                return !block->is_free();
            }
            
            // 体素级别：检查对应体素的占据状态
            Eigen::Vector3i voxel_idx;
            worldToVoxelIdx(pos, voxel_idx);
            int local_voxel_idx;
            voxelIdxToLocalLinear(voxel_idx, local_voxel_idx);
            
            if (local_voxel_idx >= 0 && local_voxel_idx < block->voxels_.size() && 
                block->voxels_[local_voxel_idx] != nullptr) {
                return !block->voxels_[local_voxel_idx]->is_free();
            }
            return false;
        }
        
        case LayerType::SUBVOXEL: {
            if (!block->is_voxel_allocated_) {
                return !block->is_free();
            }
            
            // 子体素级别：检查对应子体素的占据状态
            Eigen::Vector3i voxel_idx;
            worldToVoxelIdx(pos, voxel_idx);
            int local_voxel_idx;
            voxelIdxToLocalLinear(voxel_idx, local_voxel_idx);
            
            if (local_voxel_idx >= 0 && local_voxel_idx < block->voxels_.size() && 
                block->voxels_[local_voxel_idx] != nullptr) {
                
                Voxel* voxel = block->voxels_[local_voxel_idx];
                if (!voxel->is_subvoxel_allocated_) {
                    return !voxel->is_free();
                }
                
                // 检查子体素
                Eigen::Vector3i subvoxel_idx;
                worldToSubVoxelIdx(pos, subvoxel_idx);
                int local_subvoxel_idx;
                subVoxelIdxToLocalLinear(subvoxel_idx, local_subvoxel_idx);
                
                if (local_subvoxel_idx >= 0 && local_subvoxel_idx < voxel->subvoxel_values_.size()) {
                    return voxel->subvoxel_values_[local_subvoxel_idx] >= min_occupancy_log_;
                }
            }
            return false;
        }
    }
    
    return false;
}

// get map parameter functions
double PCSOGMMap::getResolution()
{
    return block_res_;
}

double PCSOGMMap::getResInv()
{
    return block_res_inv_;
}

Eigen::Vector3d PCSOGMMap::getSize()
{
    return map_size_;
}

Eigen::Vector3i PCSOGMMap::getOrigin()
{
    return origin_block_;
}

int PCSOGMMap::getNum()
{
    return block_num_[0] * block_num_[1] * block_num_[2];
}

Eigen::Vector3i PCSOGMMap::getNum3dim()
{
    return block_num_;
}

void PCSOGMMap::getBoundary(Eigen::Vector3d &origin, Eigen::Vector3d &size)
{
    blockIdxToWorld(origin_block_, origin);
    size = map_size_;
}

// help functions
Eigen::Vector3d PCSOGMMap::closetPointInMap(Eigen::Vector3d pos, Eigen::Vector3d camera_pos)
{
    Eigen::Vector3d diff = pos - camera_pos;

    Eigen::Vector3d map_max_boundary;
    Eigen::Vector3d map_min_boundary;
    blockIdxToWorld(origin_block_, map_min_boundary);
    blockIdxToWorld(origin_block_ + block_num_, map_max_boundary);

    Eigen::Vector3d max_tc = map_max_boundary - camera_pos;
    Eigen::Vector3d min_tc = map_min_boundary - camera_pos;
    double min_t = 1000000;

    for (size_t i = 0; i < 3; ++i)
    {
        if (fabs(diff[i]) > 0)
        {

            double t1 = max_tc[i] / diff[i];
            if (t1 > 0 && t1 < min_t)
                min_t = t1;

            double t2 = min_tc[i] / diff[i];
            if (t2 > 0 && t2 < min_t)
                min_t = t2;
        }
    }

    return camera_pos + (min_t - 0.05) * diff;
}


void PCSOGMMap::raycastProcess(pcl::PointCloud<pcl::PointXYZ> *ptws_hit_ptr, pcl::PointCloud<pcl::PointXYZ> *ptws_miss_ptr, Eigen::Vector3d camera_pos)
{
    DEBUG_ALL("========== Starting raycastProcess ==========");
    DEBUG_VERBOSE("Thread ID: " + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())));
    
    // 输入验证
    if (!ptws_hit_ptr) {
        DEBUG_ERROR("ptws_hit_ptr is null!");
        return;
    }
    if (!ptws_miss_ptr) {
        DEBUG_ERROR("ptws_miss_ptr is null!");
        return;
    }
    
    DEBUG_VERBOSE("Input validation passed - hit points: " + std::to_string(ptws_hit_ptr->size()) + 
                  ", miss points: " + std::to_string(ptws_miss_ptr->size()));
    DEBUG_VERBOSE("Camera position: [" + std::to_string(camera_pos.x()) + ", " + std::to_string(camera_pos.y()) + ", " + std::to_string(camera_pos.z()) + "]");
    
    // 检查输入数据是否为空
    if (ptws_hit_ptr->size() == 0 && ptws_miss_ptr->size() == 0) {
        // DEBUG_WARNING("Both hit and miss point clouds are empty, exiting raycastProcess");
        return;
    }
    
    DEBUG_VERBOSE("Incrementing raycast counter");
    raycast_num_ += 1;
    char current_raycast = static_cast<char>(raycast_num_ & 0xFF);
    DEBUG_VERBOSE("Current raycast ID: " + std::to_string(static_cast<int>(current_raycast)));
    
    // 确保标志数组大小与地图块数量匹配
    DEBUG_VERBOSE("Checking flag arrays size");
    size_t map_block_count = getNum();
    DEBUG_VERBOSE("Map block count: " + std::to_string(map_block_count));
    
    if (flag_traverse_.size() != map_block_count) {
        DEBUG_VERBOSE("Resizing flag_traverse_ from " + std::to_string(flag_traverse_.size()) + " to " + std::to_string(map_block_count));
        flag_traverse_ = std::vector<char>(map_block_count, 0);
        DEBUG_VERBOSE("flag_traverse_ resize completed");
    }
    if (flag_rayend_.size() != map_block_count) {
        DEBUG_VERBOSE("Resizing flag_rayend_ from " + std::to_string(flag_rayend_.size()) + " to " + std::to_string(map_block_count));
        flag_rayend_ = std::vector<char>(map_block_count, 0);
        DEBUG_VERBOSE("flag_rayend_ resize completed");
    }

    DEBUG_VERBOSE("Computing ray endpoint");
    Eigen::Vector3d ray_end = camera_pos * block_res_inv_;
    DEBUG_VERBOSE("Ray endpoint: [" + std::to_string(ray_end.x()) + ", " + std::to_string(ray_end.y()) + ", " + std::to_string(ray_end.z()) + "]");
    
    // 清空之前收集的块
    DEBUG_VERBOSE("Clearing previous block collections");
    occ_blocks_.clear();
    free_blocks_.clear();
    DEBUG_VERBOSE("Block collections cleared successfully");
    
    // 为防止线程冲突，每个线程使用独立的缓存
    struct ThreadCache {
        std::vector<int> local_occ_blocks;
        std::vector<int> local_free_blocks;
        int processed_count = 0;
    };
    
    DEBUG_ALL("Setting up thread processing");
    
    // 计算点云分块处理策略
    size_t hit_points = ptws_hit_ptr->size();
    size_t miss_points = ptws_miss_ptr->size();
    size_t total_points = hit_points + miss_points;
    
    DEBUG_VERBOSE("Hit points: " + std::to_string(hit_points) + ", Miss points: " + std::to_string(miss_points) + 
              ", Total points: " + std::to_string(total_points) + ", Available threads: " + std::to_string(num_projection_threads_));
    
    // 如果总点数为0，直接返回
    if (total_points == 0) {
        DEBUG_WARNING("No points to process, exiting raycastProcess");
        return;
    }
    
    // 限制线程数量不超过实际点数，且至少为1
    int effective_threads = std::max(1, std::min(num_projection_threads_, static_cast<int>(total_points)));
    int points_per_thread = (total_points + effective_threads - 1) / effective_threads;
    
    DEBUG_ALL("Effective threads: " + std::to_string(effective_threads) + 
              ", Points per thread: " + std::to_string(points_per_thread));
    
    // 创建线程并分配工作
    std::vector<std::thread> threads;
    std::vector<ThreadCache> thread_caches(effective_threads);
    
    DEBUG_ALL("Thread vectors created, reserving cache space");
    
    // 为每个线程的缓存预分配合理空间
    for (int i = 0; i < effective_threads; ++i) {
        auto& cache = thread_caches[i];
        cache.local_occ_blocks.reserve(points_per_thread);
        cache.local_free_blocks.reserve(points_per_thread * 50); // 光线可能穿过多个空闲块
        DEBUG_ALL("Thread " + std::to_string(i) + " cache reserved");
    }
    
    DEBUG_ALL("Starting thread creation and work assignment");
    
    // ros::Time t1 = ros::Time::now();
    for (int t = 0; t < effective_threads; ++t) {
        DEBUG_ALL("Creating thread " + std::to_string(t));
        
        // 计算该线程应处理的总点数范围
        size_t thread_start = t * points_per_thread;
        size_t thread_end = std::min(thread_start + points_per_thread, total_points);
        
        DEBUG_ALL("Thread " + std::to_string(t) + " - total point range: [" + std::to_string(thread_start) + ", " + std::to_string(thread_end) + ")");
        
        // 检查是否有实际工作分配
        if (thread_start >= thread_end) {
            DEBUG_ALL("Thread " + std::to_string(t) + " has no work assigned, skipping");
            continue;
        }
        
        // 分配hit和miss点
        size_t hit_start = 0, hit_end = 0;
        size_t miss_start = 0, miss_end = 0;
        
        if (thread_start < hit_points) {
            // 该线程处理部分或全部hit点
            hit_start = thread_start;
            hit_end = std::min(thread_end, hit_points);
            
            // 如果线程还有剩余容量，处理miss点
            if (hit_end < thread_end && hit_points < thread_end) {
                miss_start = 0;
                miss_end = std::min(thread_end - hit_points, miss_points);
            }
        } else {
            // 该线程只处理miss点
            miss_start = thread_start - hit_points;
            miss_end = std::min(thread_end - hit_points, miss_points);
        }
        
        DEBUG_ALL("Thread " + std::to_string(t) + " - hit range: [" + std::to_string(hit_start) + ", " + std::to_string(hit_end) + 
                  "), miss range: [" + std::to_string(miss_start) + ", " + std::to_string(miss_end) + ")");
        
        DEBUG_ALL("Thread " + std::to_string(t) + " - creating lambda and emplacing thread");
        
        // 创建线程，使用引用捕获避免数据复制
        threads.emplace_back([&, t, hit_start, hit_end, miss_start, miss_end, current_raycast]() {
            DEBUG_ALL("Thread " + std::to_string(t) + " started, creating raycaster");
            
            // 早期检查：如果该线程没有分配到任何工作，直接退出
            if (hit_start >= hit_end && miss_start >= miss_end) {
                DEBUG_ALL("Thread " + std::to_string(t) + " has no work assigned, exiting early");
                return;
            }
            
            try {
                RayCaster raycaster;
                ThreadCache& cache = thread_caches[t];
                
                DEBUG_ALL("Thread " + std::to_string(t) + " - Raycaster created, processing hit points");
            
            // 1. 处理命中点云
            DEBUG_ALL("Thread " + std::to_string(t) + "] Processing " + std::to_string(hit_end - hit_start) + " hit points");
            for (size_t i = hit_start; i < hit_end; ++i) {
                if (i % 100 == 0) {  // 每100个点打印一次进度
                    DEBUG_VERBOSE("Thread " + std::to_string(t) + "] Processing hit point " + std::to_string(i - hit_start + 1) + 
                              "/" + std::to_string(hit_end - hit_start));
                }
                
                // 获取点的世界坐标
                DEBUG_ALL("Thread " + std::to_string(t) + "] Getting world coordinates for point " + std::to_string(i));
                Eigen::Vector3d pt_w{ptws_hit_ptr->at(i).x, ptws_hit_ptr->at(i).y, ptws_hit_ptr->at(i).z};
                DEBUG_ALL("Thread " + std::to_string(t) + "] Point " + std::to_string(i) + ": [" + std::to_string(pt_w.x()) + ", " + std::to_string(pt_w.y()) + ", " + std::to_string(pt_w.z()) + "]");
                
                // 将世界坐标转换为块索引
                DEBUG_ALL("Thread " + std::to_string(t) + "] Converting world to block index");
                Eigen::Vector3i block_idx;
                try {
                    worldToBlockIdx(pt_w, block_idx);
                    DEBUG_ALL("Thread " + std::to_string(t) + "] Block index: [" + std::to_string(block_idx.x()) + ", " + std::to_string(block_idx.y()) + ", " + std::to_string(block_idx.z()) + "]");
                } catch (const std::exception& e) {
                    DEBUG_ERROR("Thread " + std::to_string(t) + "] EXCEPTION in worldToBlockIdx: " + std::string(e.what()));
                    continue;
                } catch (...) {
                    DEBUG_ERROR("Thread " + std::to_string(t) + "] UNKNOWN EXCEPTION in worldToBlockIdx");
                    continue;
                }
                
                if (isBlockIdxInMap(block_idx)) {
                    DEBUG_ALL("Thread " + std::to_string(t) + "] Block is in map, converting to linear index");
                    int block_linear_idx;
                    try {
                        blockIdxToLocalLinear(block_idx, block_linear_idx);
                        DEBUG_ALL("Thread " + std::to_string(t) + "] Block linear index: " + std::to_string(block_linear_idx));
                        
                        // 边界检查
                        if (block_linear_idx < 0 || block_linear_idx >= static_cast<int>(flag_rayend_.size())) {
                            DEBUG_ERROR("Thread " + std::to_string(t) + "] ERROR: block_linear_idx " + std::to_string(block_linear_idx) + 
                                      " out of bounds [0, " + std::to_string(flag_rayend_.size()) + ")");
                            continue;
                        }
                    } catch (const std::exception& e) {
                        DEBUG_ERROR("Thread " + std::to_string(t) + "] EXCEPTION in blockIdxToLocalLinear: " + std::string(e.what()));
                        continue;
                    } catch (...) {
                        DEBUG_ERROR("Thread " + std::to_string(t) + "] UNKNOWN EXCEPTION in blockIdxToLocalLinear");
                        continue;
                    }
                    
                    // 使用原子操作检查和设置flag_rayend_标志
                    DEBUG_ALL("Thread " + std::to_string(t) + "] Checking rayend flag");
                    bool already_marked = false;
                    #pragma omp atomic read
                    already_marked = (flag_rayend_[block_linear_idx] == current_raycast);
                    
                    if (!already_marked) {
                        #pragma omp atomic write
                        flag_rayend_[block_linear_idx] = current_raycast;
                        cache.local_occ_blocks.push_back(block_linear_idx);
                    }
                    
                    // 检查是否已处理过该块的光线投射
                    #pragma omp atomic read
                    already_marked = (flag_traverse_[block_linear_idx] == current_raycast);
                    
                    if (already_marked) {
                        continue; // 如果已处理，则跳过此点
                    }
                    
                    #pragma omp atomic write
                    flag_traverse_[block_linear_idx] = current_raycast;
                    cache.processed_count++;
                } else {
                    // 如果点不在地图中，找到地图边界附近的点
                    pt_w = closetPointInMap(pt_w, camera_pos);
                    worldToBlockIdx(pt_w, block_idx);
                }
                
                // 创建从命中点到相机的光线
                DEBUG_ALL("Thread " + std::to_string(t) + "] Creating ray from hit point to camera");
                Eigen::Vector3d ray_start = pt_w * block_res_inv_;
                DEBUG_ALL("Thread " + std::to_string(t) + "] Ray start: [" + std::to_string(ray_start.x()) + ", " + std::to_string(ray_start.y()) + ", " + std::to_string(ray_start.z()) + "]");
                
                // 光线步进参数化，使用块分辨率
                DEBUG_ALL("Thread " + std::to_string(t) + "] Setting raycaster input");
                try {
                    bool setInput_success = raycaster.setInput(ray_start, ray_end);
                    if (!setInput_success) {
                        DEBUG_WARNING("Thread " + std::to_string(t) + "] raycaster.setInput returned false");
                        continue;
                    }
                    DEBUG_ALL("Thread " + std::to_string(t) + "] Raycaster input set successfully");
                } catch (const std::exception& e) {
                    DEBUG_ERROR("Thread " + std::to_string(t) + "] EXCEPTION in raycaster.setInput: " + std::string(e.what()));
                    continue;
                } catch (...) {
                    DEBUG_ERROR("Thread " + std::to_string(t) + "] UNKNOWN EXCEPTION in raycaster.setInput");
                    continue;
                }
                
                // 收集光线经过的所有块
                DEBUG_ALL("Thread " + std::to_string(t) + "] Starting ray stepping");
                Eigen::Vector3i ray_block;
                int step_count = 0;
                int max_steps = 10000; // 防止无限循环
                
                try {
                    while (raycaster.step(ray_block) && step_count < max_steps) {
                        step_count++;
                        if (step_count % 1000 == 0) {
                            DEBUG_VERBOSE("Thread " + std::to_string(t) + "] Ray step " + std::to_string(step_count) + ", block: [" + 
                                      std::to_string(ray_block.x()) + ", " + std::to_string(ray_block.y()) + ", " + std::to_string(ray_block.z()) + "]");
                        }
                        
                        int block_linear_idx;
                        try {
                            blockIdxToLocalLinear(ray_block, block_linear_idx);
                            
                            // 边界检查
                            if (block_linear_idx < 0 || block_linear_idx >= static_cast<int>(flag_traverse_.size())) {
                                DEBUG_WARNING("Thread " + std::to_string(t) + "] WARNING: block_linear_idx " + std::to_string(block_linear_idx) + 
                                          " out of bounds [0, " + std::to_string(flag_traverse_.size()) + ") in ray step " + std::to_string(step_count));
                                continue;
                            }
                        } catch (const std::exception& e) {
                            DEBUG_ERROR("Thread " + std::to_string(t) + "] EXCEPTION in blockIdxToLocalLinear during ray step " + std::to_string(step_count) + ": " + std::string(e.what()));
                            continue;
                        } catch (...) {
                            DEBUG_ERROR("Thread " + std::to_string(t) + "] UNKNOWN EXCEPTION in blockIdxToLocalLinear during ray step " + std::to_string(step_count));
                            continue;
                        }
                        
                        // 标记未命中的块（光线穿过但不是终点）
                        bool already_marked = false;
                        #pragma omp atomic read
                        already_marked = (flag_traverse_[block_linear_idx] == current_raycast);
                        
                        if (already_marked) {
                            // break; // 如果已处理过，则跳过
                            continue;
                        }
                        
                        #pragma omp atomic write
                        flag_traverse_[block_linear_idx] = current_raycast;
                        cache.processed_count++;
                        
                        // 将光线经过的块添加到空闲列表
                        cache.local_free_blocks.push_back(block_linear_idx);
                    }
                    
                    if (step_count >= max_steps) {
                        DEBUG_WARNING("Thread " + std::to_string(t) + "] WARNING: Ray stepping terminated due to max_steps limit (" + std::to_string(max_steps) + ")");
                    } else {
                        DEBUG_ALL("Thread " + std::to_string(t) + "] Ray stepping completed normally after " + std::to_string(step_count) + " steps");
                    }
                    
                } catch (const std::exception& e) {
                    DEBUG_ERROR("Thread " + std::to_string(t) + "] EXCEPTION during ray stepping at step " + std::to_string(step_count) + ": " + std::string(e.what()));
                } catch (...) {
                    DEBUG_ERROR("Thread " + std::to_string(t) + "] UNKNOWN EXCEPTION during ray stepping at step " + std::to_string(step_count));
                }
            }
            
            // 2. 处理未命中点云
            DEBUG_ALL("Thread " + std::to_string(t) + "] Processing " + std::to_string(miss_end - miss_start) + " miss points");
            for (size_t i = miss_start; i < miss_end; ++i) {
                if ((i - miss_start) % 100 == 0) {  // 每100个点打印一次进度
                    DEBUG_VERBOSE("Thread " + std::to_string(t) + "] Processing miss point " + std::to_string(i - miss_start + 1) + 
                              "/" + std::to_string(miss_end - miss_start));
                }
                
                // 同样获取点的世界坐标
                Eigen::Vector3d pt_w{ptws_miss_ptr->at(i).x, ptws_miss_ptr->at(i).y, ptws_miss_ptr->at(i).z};
                
                // 将世界坐标转换为块索引
                Eigen::Vector3i block_idx;
                try {
                    worldToBlockIdx(pt_w, block_idx);
                    
                    if (!isBlockIdxInMap(block_idx)) {
                        pt_w = closetPointInMap(pt_w, camera_pos);
                        worldToBlockIdx(pt_w, block_idx);
                    }
                } catch (const std::exception& e) {
                    DEBUG_ERROR("Thread " + std::to_string(t) + "] EXCEPTION in miss point worldToBlockIdx: " + std::string(e.what()));
                    continue;
                } catch (...) {
                    DEBUG_ERROR("Thread " + std::to_string(t) + "] UNKNOWN EXCEPTION in miss point worldToBlockIdx");
                    continue;
                }
                
                int block_linear_idx;
                try {
                    blockIdxToLocalLinear(block_idx, block_linear_idx);
                    
                    // 边界检查
                    if (block_linear_idx < 0 || block_linear_idx >= static_cast<int>(flag_traverse_.size())) {
                        DEBUG_ERROR("Thread " + std::to_string(t) + "] ERROR: miss point block_linear_idx " + std::to_string(block_linear_idx) + 
                                  " out of bounds [0, " + std::to_string(flag_traverse_.size()) + ")");
                        continue;
                    }
                } catch (const std::exception& e) {
                    DEBUG_ERROR("Thread " + std::to_string(t) + "] EXCEPTION in miss point blockIdxToLocalLinear: " + std::string(e.what()));
                    continue;
                } catch (...) {
                    DEBUG_ERROR("Thread " + std::to_string(t) + "] UNKNOWN EXCEPTION in miss point blockIdxToLocalLinear");
                    continue;
                }
                
                // 将未命中的终点块标记为空闲
                bool already_marked = false;
                #pragma omp atomic read
                already_marked = (flag_traverse_[block_linear_idx] == current_raycast);
                
                if (!already_marked) {
                    #pragma omp atomic write
                    flag_traverse_[block_linear_idx] = current_raycast;
                    cache.processed_count++;
                    cache.local_free_blocks.push_back(block_linear_idx);
                }
                
                // 从未命中点到相机的光线投射
                Eigen::Vector3d ray_start = pt_w * block_res_inv_;
                
                // 同样使用块分辨率进行光线投射
                raycaster.setInput(ray_start, ray_end);
                
                // 处理光线经过的所有块
                Eigen::Vector3i ray_block;
                while (raycaster.step(ray_block)) {
                    blockIdxToLocalLinear(ray_block, block_linear_idx);
                    
                    bool already_marked = false;
                    #pragma omp atomic read
                    already_marked = (flag_traverse_[block_linear_idx] == current_raycast);
                    
                    if (already_marked) {
                        // break; // 如果已处理过，则跳过
                        continue;
                    }
                    
                    #pragma omp atomic write
                    flag_traverse_[block_linear_idx] = current_raycast;
                    cache.processed_count++;
                    
                    // 将光线经过的块添加到空闲列表
                    cache.local_free_blocks.push_back(block_linear_idx);
                }
            }
            
            DEBUG_ALL("Thread " + std::to_string(t) + "] Thread processing completed successfully");
            
            } catch (const std::exception& e) {
                DEBUG_ERROR("Thread " + std::to_string(t) + "] EXCEPTION caught: " + std::string(e.what()));
            } catch (...) {
                DEBUG_ERROR("Thread " + std::to_string(t) + "] UNKNOWN EXCEPTION caught");
            }
        });
    }
    
    DEBUG_VERBOSE("All threads created, waiting for completion");
    
    // 等待所有线程完成
    for (int i = 0; i < threads.size(); ++i) {
        DEBUG_VERBOSE("Waiting for thread " + std::to_string(i) + " to complete");
        threads[i].join();
        DEBUG_VERBOSE("Thread " + std::to_string(i) + " completed");
    }
    
    DEBUG_VERBOSE("All threads completed, starting result merging");

    // ros::Time t2 = ros::Time::now();
    // std::cout << "raycast time: " << (t2 - t1).toSec() * 1000 << " ms" << std::endl;

    // 合并所有线程的结果
    DEBUG_VERBOSE("Starting result aggregation");
    int total_processed_count = 0;
    
    // 预先计算结果大小，避免多次重新分配内存
    size_t total_occ_size = 0;
    size_t total_free_size = 0;
    for (int i = 0; i < thread_caches.size(); ++i) {
        const auto& cache = thread_caches[i];
        total_occ_size += cache.local_occ_blocks.size();
        total_free_size += cache.local_free_blocks.size();
        total_processed_count += cache.processed_count;
        DEBUG_VERBOSE("Thread " + std::to_string(i) + " stats - occ: " + std::to_string(cache.local_occ_blocks.size()) + 
                  ", free: " + std::to_string(cache.local_free_blocks.size()) + 
                  ", processed: " + std::to_string(cache.processed_count));
    }
    
    DEBUG_VERBOSE("Total stats - occ: " + std::to_string(total_occ_size) + 
              ", free: " + std::to_string(total_free_size) + 
              ", processed: " + std::to_string(total_processed_count));
    
    // 预先分配空间
    DEBUG_VERBOSE("Reserving space for result vectors");
    occ_blocks_.reserve(total_occ_size);
    free_blocks_.reserve(total_free_size);
    DEBUG_VERBOSE("Space reservation completed");

    // t1 = ros::Time::now();
    
    // 合并结果，去除重复项
    DEBUG_VERBOSE("Starting deduplication process");
    std::unordered_set<int> unique_occ_blocks;
    std::unordered_set<int> unique_free_blocks;
    
    for (int i = 0; i < thread_caches.size(); ++i) {
        const auto& cache = thread_caches[i];
        DEBUG_VERBOSE("Processing thread " + std::to_string(i) + " results for deduplication");
        
        for (const auto& block_idx : cache.local_occ_blocks) {
            unique_occ_blocks.insert(block_idx);
        }
        
        for (const auto& block_idx : cache.local_free_blocks) {
            // 如果块已经在占用列表中，不添加到自由列表
            if (unique_occ_blocks.find(block_idx) == unique_occ_blocks.end()) {
                unique_free_blocks.insert(block_idx);
            }
        }
        DEBUG_VERBOSE("Thread " + std::to_string(i) + " deduplication completed");
    }
    
    DEBUG_VERBOSE("Deduplication completed - unique occ: " + std::to_string(unique_occ_blocks.size()) + 
              ", unique free: " + std::to_string(unique_free_blocks.size()));
    
    // 将去重后的结果复制到最终列表
    DEBUG_VERBOSE("Copying deduplicated results to final vectors");
    occ_blocks_.insert(occ_blocks_.end(), unique_occ_blocks.begin(), unique_occ_blocks.end());
    free_blocks_.insert(free_blocks_.end(), unique_free_blocks.begin(), unique_free_blocks.end());
    DEBUG_VERBOSE("Final vector copy completed");
    
    // 更新处理的块数量统计
    processed_blocks_count_ = total_processed_count;
    
    DEBUG_VERBOSE("Final statistics:");
    DEBUG_VERBOSE("- Total occupied blocks: " + std::to_string(occ_blocks_.size()));
    DEBUG_VERBOSE("- Total free blocks: " + std::to_string(free_blocks_.size()));
    DEBUG_VERBOSE("- Total processed blocks: " + std::to_string(processed_blocks_count_));
    DEBUG_VERBOSE("========== raycastProcess completed successfully ==========");
}

double PCSOGMMap::getAdaptiveValidRatio(double distance, double normalized_std_dev) const {
    // 表面一致性因子
    double consistency_factor = std::exp(-consistency_factor_ * normalized_std_dev);
    // 距离因子
    double distance_factor = std::exp(-distance_decay_rate_ * distance);
    double final_ratio = valid_ratio_min_ + (valid_ratio_base_ - valid_ratio_min_) * consistency_factor * distance_factor;
    final_ratio = std::min(final_ratio, 1.0); // 确保不超过1.0
    return std::max(final_ratio, MIN_VALID_RATIO_RATIO_);
}

VoxelProjectionStatus PCSOGMMap::projectVoxelOnce(const cv::Mat &depth_image, 
                                               const Eigen::Matrix3d &R_W_2_C,
                                               const Eigen::Vector3d &T_W_2_C, 
                                               const Eigen::Vector3d &voxel_center,
                                               const LayerType layer_type,
                                               double resolution,
                                               double valid_ratio,
                                               double depth_threshold) {
    // === 步骤 1: 计算体素中心在相机坐标系下的位置 ===
    Eigen::Vector3d center_camera = R_W_2_C * voxel_center + T_W_2_C;

    // 如果体素中心在相机后方，直接返回
    // if (center_camera.z() <= 0) {
    //     return VoxelProjectionStatus::BEHIND_CAMERA;
    // }

    // === 步骤 2: 球面投影中的距离区间计算 + 角度范围计算 ===
    double half_res = resolution / 2.0;
    double distance = center_camera.norm();
    // double radius = half_res * sqrt(3.0); // 体素对角线长度的一半
    double radius = half_res;
    // 计算体素的最小和最大距离（球面距离）
    double voxel_dist_min = std::max(0.0, distance - radius);
    double voxel_dist_max = distance + radius;

    double min_azimuth, max_azimuth, min_elevation, max_elevation;
    computeAngularBounds(center_camera, distance, half_res, min_azimuth, max_azimuth, min_elevation, max_elevation);
    
    bool wrap_around = (min_azimuth > max_azimuth);

    DepthPatchStats tatal_stats = {};

    if (wrap_around) {
        // 第一次查询：从min_azimuth到+180
        int min_u1, min_v1, max_u1, max_v1;
        polarToPixel(min_azimuth, min_elevation, min_u1, min_v1);
        polarToPixel(M_PI, max_elevation, max_u1, max_v1);

        if (min_u1 > max_u1) std::swap(min_u1, max_u1);
        if (min_v1 > max_v1) std::swap(min_v1, max_v1);

        if (layer_type == LayerType::SUBVOXEL && 
            (min_v1 < 0 || max_v1 >= depth_height_)) {
            return VoxelProjectionStatus::OUT_OF_IMAGE;
        }

        // 确保像素坐标在图像范围内
        // min_u1 = std::max(0, std::min(min_u1, depth_width_ - 1));
        // max_u1 = std::max(0, std::min(max_u1, depth_width_ - 1));
        // min_v1 = std::max(0, std::min(min_v1, depth_height_ - 1));
        // max_v1 = std::max(0, std::min(max_v1, depth_height_ - 1));

        DepthPatchStats stats1 = getDepthPatchStats(depth_image, min_u1, max_u1, min_v1, max_v1, 
                                                    voxel_dist_min, voxel_dist_max);

        // 第二次查询：从-180到max_azimuth
        int min_u2, min_v2, max_u2, max_v2;
        polarToPixel(-M_PI, min_elevation, min_u2, min_v2);
        polarToPixel(max_azimuth, max_elevation, max_u2, max_v2);

        if (min_u2 > max_u2) std::swap(min_u2, max_u2);
        if (min_v2 > max_v2) std::swap(min_v2, max_v2);

        if (layer_type == LayerType::SUBVOXEL && 
            (min_v2 < 0 || max_v2 >= depth_height_)) {
            return VoxelProjectionStatus::OUT_OF_IMAGE;
        }

        // 确保像素坐标在图像范围内
        // min_u2 = std::max(0, std::min(min_u2, depth_width_ - 1));
        // max_u2 = std::max(0, std::min(max_u2, depth_width_ - 1));
        // min_v2 = std::max(0, std::min(min_v2, depth_height_ - 1));
        // max_v2 = std::max(0, std::min(max_v2, depth_height_ - 1));
        
        DepthPatchStats stats2 = getDepthPatchStats(depth_image, min_u2, max_u2, min_v2, max_v2, 
                                                    voxel_dist_min, voxel_dist_max);

        // 合并两个查询的统计信息
        if (stats1.has_valid_data && stats2.has_valid_data) {
            tatal_stats.valid_pixels = stats1.valid_pixels + stats2.valid_pixels;
            tatal_stats.total_pixels = stats1.total_pixels + stats2.total_pixels;
            tatal_stats.mean_depth = (stats1.mean_depth * stats1.total_pixels + 
                                      stats2.mean_depth * stats2.total_pixels) / 
                                      (stats1.total_pixels + stats2.total_pixels);
            tatal_stats.std_dev = sqrt((stats1.std_dev * stats1.std_dev * stats1.total_pixels + 
                                        stats2.std_dev * stats2.std_dev * stats2.total_pixels) / 
                                        (stats1.total_pixels + stats2.total_pixels));
            tatal_stats.pixels_in_voxel_ratio = (double)(stats1.valid_pixels + stats2.valid_pixels) / 
                                                (double)(stats1.total_pixels + stats2.total_pixels);
            int pixels_before = stats1.pixels_before_ratio * stats1.total_pixels + 
                                stats2.pixels_before_ratio * stats2.total_pixels;
            int pixels_after = stats1.pixels_after_ratio * stats1.total_pixels + 
                               stats2.pixels_after_ratio * stats2.total_pixels;
            tatal_stats.pixels_before_ratio = (double)pixels_before / 
                                              (double)(stats1.total_pixels + stats2.total_pixels);
            tatal_stats.pixels_after_ratio = (double)pixels_after / 
                                             (double)(stats1.total_pixels + stats2.total_pixels);
            tatal_stats.pyramid_level = std::max(stats1.pyramid_level, stats2.pyramid_level);
            tatal_stats.has_valid_data = true;
        } else if (stats1.has_valid_data) {
            tatal_stats = stats1;
        } else if (stats2.has_valid_data) {
            tatal_stats = stats2;
        } else {
            return VoxelProjectionStatus::NO_DATA;
        }
    } else {
        // 单次查询：从min_azimuth到max_azimuth
        int min_u, min_v, max_u, max_v;
        polarToPixel(min_azimuth, min_elevation, min_u, min_v);
        polarToPixel(max_azimuth, max_elevation, max_u, max_v);

        if (min_u > max_u) std::swap(min_u, max_u);
        if (min_v > max_v) std::swap(min_v, max_v);

        if (layer_type == LayerType::SUBVOXEL && 
            (min_u < 0 || max_u >= depth_width_ || 
             min_v < 0 || max_v >= depth_height_)) {
            return VoxelProjectionStatus::OUT_OF_IMAGE;
        }

        min_u = std::max(0, std::min(min_u, depth_width_ - 1));
        max_u = std::max(0, std::min(max_u, depth_width_ - 1));
        min_v = std::max(0, std::min(min_v, depth_height_ - 1));
        max_v = std::max(0, std::min(max_v, depth_height_ - 1));

        tatal_stats = getDepthPatchStats(depth_image, min_u, max_u, min_v, max_v, 
                                         voxel_dist_min, voxel_dist_max);
    }

    // if (layer_type == LayerType::SUBVOXEL && 
    //     tatal_stats.valid_pixels < 5) {
    //     // ROS_INFO_STREAM("voxel center" << voxel_center.transpose() 
    //     //              << " voxel dist min: " << voxel_dist_min 
    //     //              << " voxel dist max: " << voxel_dist_max
    //     //              << "mean_depth" << tatal_stats.mean_depth
    //     //              << "valid pixels: " << tatal_stats.valid_pixels
    //     //              << "total pixels: " << tatal_stats.total_pixels);
    //     ROS_INFO_STREAM("camera center" << center_camera.transpose() 
    //                  << "before ratio: " << tatal_stats.pixels_before_ratio
    //                  << "after ratio: " << tatal_stats.pixels_after_ratio
    //                  << "in voxel ratio: " << tatal_stats.pixels_in_voxel_ratio
    //                  << "total pixels: " << tatal_stats.total_pixels);
    // }

    // if (tatal_stats.pyramid_level == 0 && tatal_stats.std_dev > 0.1 && tatal_stats.total_pixels > min_sample_pixels_) {
    //     ROS_INFO_STREAM("std_dev" << tatal_stats.std_dev
    //                  << " mean_depth" << tatal_stats.mean_depth
    //                  << " valid pixels: " << tatal_stats.valid_pixels
    //                  << " total pixels: " << tatal_stats.total_pixels
    //                  << " before ratio: " << tatal_stats.pixels_before_ratio
    //                  << " after ratio: " << tatal_stats.pixels_after_ratio
    //                  << " in voxel ratio: " << tatal_stats.pixels_in_voxel_ratio);
    // }

    if (tatal_stats.valid_pixels == tatal_stats.total_pixels && 
        tatal_stats.valid_pixels > 0) {
        return VoxelProjectionStatus::MATCHED;
    }

    if (!tatal_stats.has_valid_data || 
         tatal_stats.std_dev > max_std_dev_ ||
        (tatal_stats.pyramid_level == 0 && tatal_stats.total_pixels <= min_sample_pixels_)) {
        return VoxelProjectionStatus::NO_DATA;
    }

    // if (!tatal_stats.has_valid_data || 
    //     tatal_stats.total_pixels == 0) {
    //     return VoxelProjectionStatus::NO_DATA;
    // }

    if (tatal_stats.valid_pixels == 0) {
        if (tatal_stats.pixels_before_ratio >= occlusion_ratio_threshold_) {
            return VoxelProjectionStatus::OCCLUDED;
        }
        else if (tatal_stats.pixels_after_ratio >= free_ratio_threshold_) {
            return VoxelProjectionStatus::FREE;
        }
        else return VoxelProjectionStatus::NO_VALID_DATA;
    }

    double adaptive_ratio = getAdaptiveValidRatio(distance, tatal_stats.std_dev);
    double final_valid_ratio = valid_ratio * adaptive_ratio;

    if (tatal_stats.pixels_in_voxel_ratio < final_valid_ratio) {
        if (tatal_stats.pixels_before_ratio >= occlusion_ratio_threshold_) {
            return VoxelProjectionStatus::OCCLUDED;
        }
        else if (tatal_stats.pixels_after_ratio >= free_ratio_threshold_) {
            return VoxelProjectionStatus::FREE;
        }
        else return VoxelProjectionStatus::LESS_VALID_DATA;
    }

    // 基于比例的遮挡和空闲判断（性能优化的核心）
    if (tatal_stats.pixels_before_ratio >= occlusion_ratio_threshold_) {
        return VoxelProjectionStatus::OCCLUDED;
    }

    if (tatal_stats.pixels_after_ratio >= free_ratio_threshold_) {
        return VoxelProjectionStatus::FREE;
    }

    if (tatal_stats.pixels_in_voxel_ratio >= final_valid_ratio) {
        // ROS_INFO_STREAM("voxel center" << voxel_center.transpose() 
        //              << " voxel dist min: " << voxel_dist_min 
        //              << " voxel dist max: " << voxel_dist_max
        //              << "mean_depth" << stats.mean_depth
        //              << "valid pixels: " << stats.valid_pixels
        //              << "total pixels: " << stats.total_pixels);
        return VoxelProjectionStatus::MATCHED;
    }

    return VoxelProjectionStatus::NOT_MATCHED;
}

// 修改：更新占据值的辅助函数，使其既可以增加也可以减少
void PCSOGMMap::updateOccupancyValue(float &value, bool &is_free, float update) {
    // 直接使用update值（可以是正值或负值）
    float new_value = value + update;
    float clamped_value = std::min(std::max(new_value, clamp_min_log_), clamp_max_log_);
    
    // 更新free状态
    is_free = (clamped_value < min_occupancy_log_);
    value = clamped_value;
}

// 向上传递概率：从子级到父级更新占据概率
void PCSOGMMap::propagateOccupancyUp(Block* block) {
    if (block == nullptr) {
        return;
    }
    
    // 如果没有分配体素，无需更新
    if (!block->is_voxel_allocated_) {
        return;
    }
    
    // 重置块状态为空闲，然后检查体素
    block->is_free_ = true;
    float total_occupancy = 0.0f;
    int occupied_count = 0;
    
    // 遍历所有体素
    for (int i = 0; i < block->voxels_.size(); ++i) {
        Voxel* voxel = block->voxels_[i];
        if (voxel == nullptr) {
            continue;
        }
        
        // 如果体素有子体素，先更新体素的占据状态
        if (voxel->is_subvoxel_allocated_) {
            voxel->is_free_ = true;
            float voxel_total_occupancy = 0.0f;
            int voxel_occupied_count = 0;
            
            // 计算子体素的聚合占据信息
            for (const auto& subvoxel_value : voxel->subvoxel_values_) {
                if (subvoxel_value > min_occupancy_log_) {  // 使用阈值判断是否被占据
                    voxel_total_occupancy += subvoxel_value;
                    voxel_occupied_count++;
                }
            }
            
            // 更新体素占据信息
            if (voxel_occupied_count > 0) {
                voxel->is_free_ = false;
                voxel->occupancy_value_ = voxel_total_occupancy / voxel_occupied_count;
            } else {
                voxel->occupancy_value_ = 0.0f;
            }
        }
        
        // 检查体素是否被占据，更新块的统计信息
        if (!voxel->is_free_) {
            block->is_free_ = false;
            total_occupancy += voxel->occupancy_value_;
            occupied_count++;
        }
    }
    
    // 更新块的占据概率
    if (occupied_count > 0) {
        block->occupancy_value_ = total_occupancy / occupied_count;
    } else {
        block->occupancy_value_ = 0.0f;
    }
}

// 向下传递概率：将父级的占据概率传递到子级
void PCSOGMMap::propagateOccupancyDown(Block* block, float probability_value) {
    if (block == nullptr) {
        return;
    }
    
    // 更新块的占据信息
    if (probability_value >= min_occupancy_log_) {
        block->is_free_ = false;
        block->occupancy_value_ = probability_value;
    } else {
        block->is_free_ = true;
        block->occupancy_value_ = probability_value;
    }
    
    // 如果没有分配体素，不需要向下传递
    if (!block->is_voxel_allocated_) {
        return;
    }
    
    // 向下传递到所有体素
    for (int i = 0; i < block->voxels_.size(); ++i) {
        Voxel* voxel = block->voxels_[i];
        if (voxel == nullptr) {
            continue;
        }
        
        // 更新体素的占据信息
        if (probability_value >= min_occupancy_log_) {
            voxel->is_free_ = false;
            voxel->occupancy_value_ = probability_value;
        } else {
            voxel->is_free_ = true;
            voxel->occupancy_value_ = probability_value;
        }
        
        // 如果体素有子体素，继续向下传递
        if (voxel->is_subvoxel_allocated_) {
            for (int j = 0; j < voxel->subvoxel_values_.size(); ++j) {
                voxel->subvoxel_values_[j] = probability_value;
            }
        }
    }
}

void PCSOGMMap::switchLayerWithProject(int block_idx, const Eigen::Vector3d& sensor_pos, 
                          const cv::Mat& depth_image,
                          const Eigen::Matrix3d& R_W_2_C,
                          const Eigen::Vector3d& T_W_2_C) {
    // 检查块索引是否有效
    if (block_idx < 0 || block_idx >= blocks_.size() || blocks_[block_idx] == nullptr) {
        return;
    }
    
    Block* block = blocks_[block_idx];
    
    // 计算块的中心位置
    Eigen::Vector3i block_grid_idx = linearToBlockIdx(block_idx);
    Eigen::Vector3d block_center;
    blockIdxToWorld(block_grid_idx, block_center);
    
    // 计算块中心到传感器的距离
    double distance = (block_center - sensor_pos).norm();
    
    // 根据距离决定使用哪个层级
    LayerType target_layer;
    
    if (distance > far_distance_threshold_) {
        // 远距离：使用块级别表示
        target_layer = LayerType::BLOCK;
    } else if (distance > near_distance_threshold_) {
        // 中等距离：使用体素级别表示
        target_layer = LayerType::VOXEL;
    } else {
        // 近距离：使用子体素级别表示
        target_layer = LayerType::SUBVOXEL;
    }
    
    // 如果目标层级与当前层级相同，无需更改
    if (block->layer_ >= target_layer) {
        return;
    }
    
    // 存储当前占据值，用于向下传递
    float current_occupancy = block->occupancy_value_;
    bool is_occupied = !block->is_free_;
    LayerType old_layer = block->layer_;
    
    // 根据目标层级切换表示
    switch (target_layer) {
        case LayerType::BLOCK: {
            block->free_all_voxels(*voxel_pool_);
            block->layer_ = LayerType::BLOCK;
            break;
        }
        
        case LayerType::VOXEL: {
            if (block->layer_ == LayerType::BLOCK) {
                block->allocate_voxels(total_voxel_in_block_, 0.0f, *voxel_pool_);
                
                for (int vox_idx = 0; vox_idx < block->voxels_.size(); ++vox_idx) {
                    Voxel* voxel = block->voxels_[vox_idx];
                    if (voxel == nullptr) continue;
                    
                    // 获取体素的世界坐标
                    Eigen::Vector3i voxel_grid_idx = localLinearToVoxelIdx(vox_idx, block_grid_idx);
                    Eigen::Vector3d voxel_center;
                    voxelIdxToWorld(voxel_grid_idx, voxel_center);

                    // 块是占用的，只有在深度图视野中的体素继承块占据概率
                    VoxelProjectionStatus projection_status = 
                        projectVoxelOnce(depth_image, R_W_2_C, T_W_2_C, voxel_center, LayerType::VOXEL, voxel_res_, MIN_VALID_RATIO_VOXEL_, depth_threshold_voxel_);
                    if (projection_status == VoxelProjectionStatus::MATCHED) {
                        voxel->occupancy_value_ = current_occupancy;
                        voxel->is_free_ = block->is_free();
                    } 
                    else {
                        // 如果不匹配或不可见，设置为默认值
                        voxel->occupancy_value_ = 0.0f;
                        voxel->is_free_ = true;
                    }
                }
            } 
            else if (block->layer_ == LayerType::SUBVOXEL) {
                // 从子体素级别降级到体素级别
                // 对每个体素，聚合其子体素的占据信息
                for (int i = 0; i < block->voxels_.size(); ++i) {
                    if (block->voxels_[i] != nullptr && block->voxels_[i]->is_subvoxel_allocated_) {
                        // 释放子体素内存
                        block->voxels_[i]->free_subvoxels();
                    }
                }
            }
            
            // 设置层级
            block->layer_ = LayerType::VOXEL;
            break;
        }
        
        case LayerType::SUBVOXEL: {
            if (!block->is_voxel_allocated_) {
                // 如果还没有体素，先分配体素
                block->allocate_voxels(total_voxel_in_block_, 0.0f, *voxel_pool_);
                
                for (int vox_idx = 0; vox_idx < block->voxels_.size(); ++vox_idx) {
                    Voxel* voxel = block->voxels_[vox_idx];
                    if (voxel == nullptr) continue;
                    
                    // 获取体素的世界坐标
                    Eigen::Vector3i voxel_grid_idx = localLinearToVoxelIdx(vox_idx, block_grid_idx);
                    Eigen::Vector3d voxel_center;
                    voxelIdxToWorld(voxel_grid_idx, voxel_center);
                    // 块是占用的，只有在深度图视野中的体素继承块占据概率
                    VoxelProjectionStatus projection_status = 
                        projectVoxelOnce(depth_image, R_W_2_C, T_W_2_C, voxel_center, LayerType::VOXEL, voxel_res_, MIN_VALID_RATIO_VOXEL_, depth_threshold_voxel_);
                    if (projection_status == VoxelProjectionStatus::MATCHED) {
                        voxel->occupancy_value_ = current_occupancy;
                        voxel->is_free_ = block->is_free();
                    } 
                    else {
                        // 如果不匹配或不可见，设置为默认值
                        voxel->occupancy_value_ = 0.0f;
                        voxel->is_free_ = true;
                    }
                }
            }
            
            // 为每个体素分配子体素
            for (int i = 0; i < block->voxels_.size(); ++i) {
                Voxel* voxel = block->voxels_[i];
                if (voxel == nullptr) continue;
                
                float voxel_occupancy = voxel->occupancy_value_;
                bool voxel_is_free = voxel->is_free_;
                
                if (!voxel->is_subvoxel_allocated_) {
                    voxel->allocate_subvoxels(total_subvoxel_in_voxel_, 0.0f);
                    
                    Eigen::Vector3i voxel_grid_idx = localLinearToVoxelIdx(i, block_grid_idx);
                    
                    for (int subvox_idx = 0; subvox_idx < voxel->subvoxel_values_.size(); ++subvox_idx) {
                        Eigen::Vector3i subvoxel_grid_idx = localLinearToSubVoxelIdx(subvox_idx, voxel_grid_idx);
                        Eigen::Vector3d subvoxel_center;
                        subVoxelIdxToWorld(subvoxel_grid_idx, subvoxel_center);
                        VoxelProjectionStatus projection_status = 
                            projectVoxelOnce(depth_image, R_W_2_C, T_W_2_C, subvoxel_center, LayerType::SUBVOXEL, sub_voxel_res_, MIN_VALID_RATIO_SUB_, depth_threshold_subvoxel_);
                        if (projection_status == VoxelProjectionStatus::MATCHED) {
                            // 如果子体素在深度图中匹配，继承体素的占据概率
                            voxel->subvoxel_values_[subvox_idx] = voxel_occupancy;
                        } 
                        else {
                            // 如果不匹配或不可见，设置为默认值
                            voxel->subvoxel_values_[subvox_idx] = 0.0f;
                        }
                    }
                }
            }
            // 设置层级并更新块状态
            block->layer_ = LayerType::SUBVOXEL;
            break;
        }
    }

    block = blocks_[block_idx];
    block_grid_idx = linearToBlockIdx(block_idx);
    blockIdxToWorld(block_grid_idx, block_center);
}

bool PCSOGMMap::switchLayerWithProjectWithUpdateGlobal(int block_idx, const Eigen::Vector3d& sensor_pos, 
                          const cv::Mat& depth_image,
                          const Eigen::Matrix3d& R_W_2_C,
                          const Eigen::Vector3d& T_W_2_C) {
    // 检查块索引是否有效
    if (block_idx < 0 || block_idx >= blocks_.size() || blocks_[block_idx] == nullptr) {
        return false;
    }
    
    Block* block = blocks_[block_idx];
    
    // 计算块的中心位置
    Eigen::Vector3i block_grid_idx = linearToBlockIdx(block_idx);
    Eigen::Vector3d block_center;
    blockIdxToWorld(block_grid_idx, block_center);
    
    // 计算块中心到传感器的距离
    double distance = (block_center - sensor_pos).norm();
    
    // 根据距离决定使用哪个层级
    LayerType target_layer;
    
    if (distance > far_distance_threshold_) {
        // 远距离：使用块级别表示
        target_layer = LayerType::BLOCK;
    } else if (distance > near_distance_threshold_) {
        // 中等距离：使用体素级别表示
        target_layer = LayerType::VOXEL;
    } else {
        // 近距离：使用子体素级别表示
        target_layer = LayerType::SUBVOXEL;
    }
    
    // 如果目标层级与当前层级相同，无需更改
    if (block->layer_ >= target_layer) {
        return true;
    }
    // else if (block->layer_ == target_layer) {
    //     return true;
    // }
    
    // 存储当前占据值和层级信息，用于记录变化
    float current_occupancy = block->occupancy_value_;
    bool is_occupied = !block->is_free_;
    LayerType old_layer = block->layer_;

    bool block_need_update = false;
    // 根据目标层级切换表示
    switch (target_layer) {
        case LayerType::BLOCK: {
            // 从更精细的表示转为块级别
            if (block->is_voxel_allocated_) {
                block->free_all_voxels(*voxel_pool_);
            }
            block->layer_ = LayerType::BLOCK;
            updateOccupancyValue(block->occupancy_value_, block->is_free_, prob_hit_log_);
            break;
        }
        
        case LayerType::VOXEL: {
            if (block->layer_ == LayerType::BLOCK) {
                // 从块级别升级到体素级别
                // 分配体素并将块的占据信息向下传递
                block->allocate_voxels(total_voxel_in_block_, current_occupancy, *voxel_pool_);

                for (int vox_idx = 0; vox_idx < block->voxels_.size(); ++vox_idx) {
                    Voxel* voxel = block->voxels_[vox_idx];
                    if (voxel == nullptr) continue;
                    
                    // 获取体素的世界坐标
                    Eigen::Vector3i voxel_grid_idx = localLinearToVoxelIdx(vox_idx, block_grid_idx);
                    Eigen::Vector3d voxel_center;
                    voxelIdxToWorld(voxel_grid_idx, voxel_center);

                    VoxelProjectionStatus projection_status = 
                            projectVoxelOnce(depth_image, R_W_2_C, T_W_2_C, voxel_center, LayerType::VOXEL,voxel_res_, MIN_VALID_RATIO_VOXEL_, depth_threshold_voxel_);
                    if (block->is_free()) {
                        if (projection_status != VoxelProjectionStatus::OUT_OF_IMAGE) {
                            // 块是空闲的，只有在深度图中的体素才继承块概率
                            voxel->occupancy_value_ = current_occupancy;
                            block_need_update = true;
                        } 
                        else {
                            // 如果不匹配或不可见，设置为默认值
                            voxel->occupancy_value_ = 0.0f;
                            voxel->is_free_ = true;
                        }
                    }
                    else {
                        if (projection_status == VoxelProjectionStatus::MATCHED) {
                            // 如果体素在深度图中匹配，继承块的占据概率
                            voxel->occupancy_value_ = current_occupancy;
                            voxel->is_free_ = block->is_free();
                            updateOccupancyValue(voxel->occupancy_value_, voxel->is_free_, prob_hit_log_);
                            block_need_update = true;
                        } 
                        else {
                            // 如果不匹配或不可见，设置为默认值
                            voxel->occupancy_value_ = 0.0f;
                            voxel->is_free_ = true;
                        }
                    }      
                }
            } 
            else if (block->layer_ == LayerType::SUBVOXEL) {
                for (int i = 0; i < block->voxels_.size(); ++i) {
                    if (block->voxels_[i] != nullptr && block->voxels_[i]->is_subvoxel_allocated_) {               
                        block->voxels_[i]->free_subvoxels();
                    }
                }
            }
            
            // 设置层级
            block->layer_ = LayerType::VOXEL;
            break;
        }
        
        case LayerType::SUBVOXEL: {
            if (!block->is_voxel_allocated_) {
                // 如果还没有体素，先分配体素
                block->allocate_voxels(total_voxel_in_block_, current_occupancy, *voxel_pool_);

                for (int vox_idx = 0; vox_idx < block->voxels_.size(); ++vox_idx) {
                    Voxel* voxel = block->voxels_[vox_idx];
                    if (voxel == nullptr) continue;
                    
                    // 获取体素的世界坐标
                    Eigen::Vector3i voxel_grid_idx = localLinearToVoxelIdx(vox_idx, block_grid_idx);
                    Eigen::Vector3d voxel_center;
                    voxelIdxToWorld(voxel_grid_idx, voxel_center);

                    VoxelProjectionStatus projection_status = 
                            projectVoxelOnce(depth_image, R_W_2_C, T_W_2_C, voxel_center, LayerType::VOXEL, voxel_res_, MIN_VALID_RATIO_VOXEL_, depth_threshold_voxel_);
                    
                    if (block->is_free()) {
                        if (projection_status != VoxelProjectionStatus::OUT_OF_IMAGE) {
                            // 块是空闲的，只有在深度图中的体素才继承块概率
                            voxel->occupancy_value_ = current_occupancy;
                            voxel->is_free_ = block->is_free();
                        } 
                        else {
                            // 如果不匹配或不可见，设置为默认值
                            voxel->occupancy_value_ = 0.0f;
                            voxel->is_free_ = true;
                        }
                    }
                    else{
                        if (projection_status == VoxelProjectionStatus::MATCHED) {
                            // 如果体素在深度图中匹配，继承块的占据概率
                            voxel->occupancy_value_ = current_occupancy;
                            voxel->is_free_ = block->is_free();
                            updateOccupancyValue(voxel->occupancy_value_, voxel->is_free_, prob_hit_log_);
                            block_need_update = true;
                        } 
                        else {
                            // 如果不匹配或不可见，设置为默认值
                            voxel->occupancy_value_ = 0.0f;
                            voxel->is_free_ = true;
                        }
                    }
                }
            }
            
            // 为每个体素分配子体素
            for (int i = 0; i < block->voxels_.size(); ++i) {
                Voxel* voxel = block->voxels_[i];
                if (voxel == nullptr) continue;
                
                float voxel_occupancy = voxel->occupancy_value_;
                bool voxel_is_free = voxel->is_free_;
                
                if (!voxel->is_subvoxel_allocated_) {
                    voxel->allocate_subvoxels(total_subvoxel_in_voxel_, voxel_occupancy);
                    
                    Eigen::Vector3i voxel_grid_idx = localLinearToVoxelIdx(i, block_grid_idx);
                    
                    for (int subvox_idx = 0; subvox_idx < voxel->subvoxel_values_.size(); ++subvox_idx) {
                        Eigen::Vector3i subvoxel_grid_idx = localLinearToSubVoxelIdx(subvox_idx, voxel_grid_idx);
                        Eigen::Vector3d subvoxel_center;
                        subVoxelIdxToWorld(subvoxel_grid_idx, subvoxel_center);

                        VoxelProjectionStatus projection_status = 
                                projectVoxelOnce(depth_image, R_W_2_C, T_W_2_C, subvoxel_center, LayerType::SUBVOXEL, sub_voxel_res_, MIN_VALID_RATIO_SUB_, depth_threshold_subvoxel_);
                        
                        if (voxel_is_free) {
                            if (projection_status != VoxelProjectionStatus::OUT_OF_IMAGE) {
                                // 块是空闲的，只有在深度图中的子体素才继承体素概率
                                voxel->subvoxel_values_[subvox_idx] = voxel_occupancy;
                            } 
                            else {
                                voxel->subvoxel_values_[subvox_idx] = 0.0f;
                            }
                        }
                        else{
                            // 块是占用的，只有投影到深度图上实际值和测量值匹配的才继承体素概率
                            if (projection_status == VoxelProjectionStatus::MATCHED) {
                                voxel->subvoxel_values_[subvox_idx] = voxel_occupancy;
                                float &value = voxel->subvoxel_values_[subvox_idx];
                                float new_value = value + prob_hit_log_;
                                value = std::min(std::max(new_value, clamp_min_log_), clamp_max_log_);
                                block_need_update = true;
                            } 
                            else {
                                voxel->subvoxel_values_[subvox_idx] = 0.0f;
                            }
                        }
                    }
                }
            }
            // 设置层级并更新块状态
            block->layer_ = LayerType::SUBVOXEL;
            break;
        }
        if (block_need_update) {
            propagateOccupancyUp(block);
        }
    }

    return false;
}
void PCSOGMMap::voxelPolarProjectionProcessWithRaycast(const cv::Mat &depth_image, 
                                                  const Eigen::Matrix3d &R_C_2_W, 
                                                  const Eigen::Vector3d &T_C_2_W) {
    DEBUG_VERBOSE("========== voxelPolarProjectionProcessWithRaycast START ==========");
    DEBUG_VERBOSE("Thread ID: " + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())));
    DEBUG_VERBOSE("Input parameters:");
    DEBUG_VERBOSE("- Depth image: " + std::to_string(depth_image.rows) + "x" + std::to_string(depth_image.cols) + 
              ", type: " + std::to_string(depth_image.type()));
    DEBUG_VERBOSE("- Free blocks: " + std::to_string(free_blocks_.size()));
    DEBUG_VERBOSE("- Occupied blocks: " + std::to_string(occ_blocks_.size()));
    DEBUG_VERBOSE("- Projection threads: " + std::to_string(num_projection_threads_));

    Eigen::Matrix3d R_W_2_C = R_C_2_W.transpose();
    Eigen::Vector3d T_W_2_C = -R_W_2_C * T_C_2_W;

    // 1. 处理自由空间块 - 多线程
    DEBUG_VERBOSE("========== Processing FREE blocks ==========");
    int free_count = free_blocks_.size();
    int blocks_per_thread = (free_count + num_projection_threads_ - 1) / num_projection_threads_;
    
    DEBUG_VERBOSE("Free blocks count: " + std::to_string(free_count) + ", blocks per thread: " + std::to_string(blocks_per_thread));
    
    std::vector<std::thread> free_threads;
    free_threads.reserve(num_projection_threads_);
    
    for (int t = 0; t < num_projection_threads_; ++t) {
        size_t start_idx = t * blocks_per_thread;
        size_t end_idx = std::min(start_idx + blocks_per_thread, static_cast<size_t>(free_count));
        
        // 如果这个线程没有要处理的块，则跳过
        if (start_idx >= end_idx) {
            continue;
        }
        
        free_threads.emplace_back([this,
            &depth_image, &R_W_2_C, &T_W_2_C, &T_C_2_W, start_idx, end_idx, t]() {
            DEBUG_ALL("Thread " + std::to_string(t) + " Processing free blocks [" + std::to_string(start_idx) + ", " + std::to_string(end_idx) + ")");
            for (size_t i = start_idx; i < end_idx; ++i) {
                int block_idx = free_blocks_[i];
                
                // 快速检查块索引有效性，无需加锁
                if (block_idx < 0 || block_idx >= blocks_.size()) {
                    continue;
                }
                
                Block* block = nullptr;
                Eigen::Vector3i block_grid_idx;
                Eigen::Vector3d block_center;
                
                // 第一次加锁：获取块指针和基本信息
                {
                    std::lock_guard<std::mutex> lock(block_mutex_[block_idx % NUM_BLOCK_MUTEXES]);
                    block = blocks_[block_idx];
                    if (block == nullptr) {
                        continue;
                    }
                    
                    // 获取块的世界坐标
                    block_grid_idx = linearToBlockIdx(block_idx);
                    blockIdxToWorld(block_grid_idx, block_center);
                }
                
                // 无锁区域：进行投影计算（这些是纯计算，不涉及共享数据修改）
                VoxelProjectionStatus block_status = VoxelProjectionStatus::NOT_MATCHED;
                bool should_continue = false;
                
                // 检查块是否应该处理（无锁读取block状态进行初步判断）
                if (block->is_free()) {
                    block_status = projectVoxelOnce(depth_image, R_W_2_C, T_W_2_C, 
                                                    block_center, LayerType::BLOCK, block_res_, 
                                                    MIN_VALID_RATIO_BLOCK_, depth_threshold_block_);
                    // if (block_status != VoxelProjectionStatus::MATCHED) {
                    //     should_continue = true;
                    // }
                    if (block_status == VoxelProjectionStatus::FREE ||
                        block_status == VoxelProjectionStatus::OCCLUDED ||
                        block_status == VoxelProjectionStatus::NO_DATA || 
                        block_status == VoxelProjectionStatus::NO_VALID_DATA ||
                        block_status == VoxelProjectionStatus::NOT_MATCHED) {
                        should_continue = true;
                    }
                }
                
                // 第二次加锁：更新块状态
                {
                    std::lock_guard<std::mutex> lock(block_mutex_[block_idx % NUM_BLOCK_MUTEXES]);
                    
                    // 重新检查块是否仍然有效
                    if (blocks_[block_idx] != block || block == nullptr) {
                        continue;
                    }
                    
                    if (should_continue) {
                        block->free_all_voxels(*voxel_pool_);
                        block->layer_ = LayerType::BLOCK;
                        updateOccupancyValue(block->occupancy_value_, block->is_free_, prob_miss_log_);
                        
                        // 更新活动索引
                        {
                            std::lock_guard<std::mutex> active_lock(active_indices_mutex_);
                            if (!block->is_free()) {
                                active_block_indices_.insert(block_idx);
                            } else {
                                active_block_indices_.erase(block_idx);
                            }
                        }
                        continue;
                    }
                }
                
                // 第三次加锁：执行层级切换和更新
                {
                    std::lock_guard<std::mutex> lock(block_mutex_[block_idx % NUM_BLOCK_MUTEXES]);
                    
                    // 再次验证块状态
                    if (blocks_[block_idx] != block || block == nullptr) {
                        continue;
                    }
                    
                    bool need_switch = true;
                    if (block->layer_ == LayerType::SUBVOXEL) {
                        // 如果是块级别，直接跳过
                        need_switch = false;
                    }
                    
                    if (need_switch) {
                        // 执行层级切换（这个函数内部可能需要进一步优化）
                        switchLayerWithProject(block_idx, T_C_2_W, depth_image, R_W_2_C, T_W_2_C);
                        
                        // 重新获取块引用
                        block = blocks_[block_idx];
                        if (block == nullptr) {
                            continue;
                        }
                    }
                    
                }
                
                // 无锁区域：准备体素/子体素的投影计算
                std::vector<VoxelProjectionResult> voxel_results;
                std::vector<SubVoxelProjectionResult> subvoxel_results;
                
                // 根据层级进行无锁的投影计算
                if (block->layer_ == LayerType::VOXEL && block->is_voxel_allocated_) {
                    voxel_results.reserve(block->voxels_.size());
                    
                    for (int vox_idx = 0; vox_idx < block->voxels_.size(); ++vox_idx) {
                        if (block->voxels_[vox_idx] != nullptr) {
                            Eigen::Vector3i voxel_grid_idx = localLinearToVoxelIdx(vox_idx, block_grid_idx);
                            Eigen::Vector3d voxel_center;
                            voxelIdxToWorld(voxel_grid_idx, voxel_center);
                            
                            VoxelProjectionStatus status = projectVoxelOnce(depth_image, R_W_2_C, T_W_2_C, 
                                                                        voxel_center, LayerType::VOXEL, voxel_res_, 
                                                                        MIN_VALID_RATIO_VOXEL_, depth_threshold_voxel_);
                            
                            voxel_results.push_back({vox_idx, status});
                        }
                    }
                } else if (block->layer_ == LayerType::SUBVOXEL && block->is_voxel_allocated_) {
                    subvoxel_results.reserve(total_voxel_in_block_ * total_subvoxel_in_voxel_);
                    for (int vox_idx = 0; vox_idx < block->voxels_.size(); ++vox_idx) {
                        Voxel* voxel = block->voxels_[vox_idx];
                        if (voxel != nullptr && voxel->is_subvoxel_allocated_) {
                            Eigen::Vector3i voxel_grid_idx = localLinearToVoxelIdx(vox_idx, block_grid_idx);
                            Eigen::Vector3d voxel_center;
                            voxelIdxToWorld(voxel_grid_idx, voxel_center);
                            
                            VoxelProjectionStatus voxel_status = projectVoxelOnce(depth_image, R_W_2_C, T_W_2_C, 
                                                                                voxel_center, LayerType::VOXEL, voxel_res_, 
                                                                                MIN_VALID_RATIO_VOXEL_, depth_threshold_voxel_);
                            
                            // if (voxel_status != VoxelProjectionStatus::OUT_OF_IMAGE) {
                            if (voxel_status == VoxelProjectionStatus::MATCHED || 
                                voxel_status == VoxelProjectionStatus::LESS_VALID_DATA ||
                                voxel_status == VoxelProjectionStatus::OUT_OF_IMAGE ||
                                voxel_status == VoxelProjectionStatus::FREE ||
                                voxel_status == VoxelProjectionStatus::NOT_MATCHED) {
                                for (int subvox_idx = 0; subvox_idx < voxel->subvoxel_values_.size(); ++subvox_idx) {
                                    Eigen::Vector3i subvoxel_grid_idx = localLinearToSubVoxelIdx(subvox_idx, voxel_grid_idx);
                                    Eigen::Vector3d subvoxel_center;
                                    subVoxelIdxToWorld(subvoxel_grid_idx, subvoxel_center);
                                    
                                    VoxelProjectionStatus status = projectVoxelOnce(depth_image, R_W_2_C, T_W_2_C, 
                                                                                subvoxel_center, LayerType::SUBVOXEL, sub_voxel_res_, 
                                                                                MIN_VALID_RATIO_SUB_, depth_threshold_subvoxel_);
                                    
                                    subvoxel_results.push_back({vox_idx, subvox_idx, status});
                                }
                            }
                        }
                    }
                }
                
                // 第四次加锁：应用计算结果
                {
                    std::lock_guard<std::mutex> lock(block_mutex_[block_idx % NUM_BLOCK_MUTEXES]);
                    
                    // 最后一次验证块状态
                    if (blocks_[block_idx] != block || block == nullptr) {
                        continue;
                    }
                    
                    // 应用计算结果
                    if (block->layer_ == LayerType::BLOCK) {
                        updateOccupancyValue(block->occupancy_value_, block->is_free_, prob_miss_log_);
                    } else if (block->layer_ == LayerType::VOXEL) {
                        for (const auto& result : voxel_results) {
                            if (result.index < block->voxels_.size() && block->voxels_[result.index] != nullptr) {
                                Voxel* voxel = block->voxels_[result.index];
                                switch (result.status) {
                                    case VoxelProjectionStatus::MATCHED:
                                        updateOccupancyValue(voxel->occupancy_value_, voxel->is_free_, prob_hit_log_);
                                        break;
                                    case VoxelProjectionStatus::OCCLUDED:
                                    case VoxelProjectionStatus::BEHIND_CAMERA:
                                    case VoxelProjectionStatus::OUT_OF_IMAGE:
                                    case VoxelProjectionStatus::LESS_VALID_DATA:
                                    case VoxelProjectionStatus::NO_DATA:
                                    case VoxelProjectionStatus::NO_VALID_DATA:
                                        continue;
                                    case VoxelProjectionStatus::NOT_MATCHED:
                                    case VoxelProjectionStatus::FREE:
                                    default:
                                        updateOccupancyValue(voxel->occupancy_value_, voxel->is_free_, prob_miss_log_);
                                        break;
                                }
                            }
                        }
                        propagateOccupancyUp(block);
                    } else if (block->layer_ == LayerType::SUBVOXEL) {
                        for (const auto& result : subvoxel_results) {
                            if (result.voxel_index < block->voxels_.size() && 
                                block->voxels_[result.voxel_index] != nullptr &&
                                result.subvoxel_index < block->voxels_[result.voxel_index]->subvoxel_values_.size()) {
                                
                                float &value = block->voxels_[result.voxel_index]->subvoxel_values_[result.subvoxel_index];
                                float new_value = 0.0f;
                                switch (result.status) {
                                    case VoxelProjectionStatus::MATCHED:
                                        new_value = value + prob_hit_log_;
                                        value = std::min(std::max(new_value, clamp_min_log_), clamp_max_log_);
                                        break;
                                    case VoxelProjectionStatus::OCCLUDED:
                                    case VoxelProjectionStatus::BEHIND_CAMERA:
                                    case VoxelProjectionStatus::OUT_OF_IMAGE:
                                    
                                    case VoxelProjectionStatus::LESS_VALID_DATA:
                                    case VoxelProjectionStatus::NO_DATA:
                                    case VoxelProjectionStatus::NO_VALID_DATA:
                                        continue;
                                    case VoxelProjectionStatus::NOT_MATCHED:
                                    case VoxelProjectionStatus::FREE:
                                    
                                    
                                    default:
                                        new_value = value + prob_miss_log_;
                                        value = std::min(std::max(new_value, clamp_min_log_), clamp_max_log_);
                                        break;
                                }
                            }
                        }
                        propagateOccupancyUp(block);
                    }
                    
                    // 更新活动索引
                    {
                        std::lock_guard<std::mutex> active_lock(active_indices_mutex_);
                        if (!block->is_free()) {
                            active_block_indices_.insert(block_idx);
                        } else {
                            active_block_indices_.erase(block_idx);
                        }
                    }
                }
            }
        });
    }
    
    // 等待所有自由空间线程完成
    DEBUG_VERBOSE("Waiting for " + std::to_string(free_threads.size()) + " free block threads to complete...");
    for (size_t i = 0; i < free_threads.size(); ++i) {
        if (free_threads[i].joinable()) {
            free_threads[i].join();
            DEBUG_VERBOSE("Free thread " + std::to_string(i) + " completed");
        }
    }
    DEBUG_VERBOSE("========== All FREE block threads completed ==========");
    
    // 2. 处理占据块部分 - 类似的优化
    DEBUG_VERBOSE("========== Processing OCCUPIED blocks ==========");
    int occ_count = occ_blocks_.size();
    blocks_per_thread = (occ_count + num_projection_threads_ - 1) / num_projection_threads_;
    
    DEBUG_VERBOSE("Occupied blocks count: " + std::to_string(occ_count) + ", blocks per thread: " + std::to_string(blocks_per_thread));
    
    std::vector<std::thread> occ_threads;
    occ_threads.reserve(num_projection_threads_);
    
    for (int t = 0; t < num_projection_threads_; ++t) {
        size_t start_idx = t * blocks_per_thread;
        size_t end_idx = std::min(start_idx + blocks_per_thread, static_cast<size_t>(occ_count));
        
        if (start_idx >= end_idx) {
            continue;
        }
        
        occ_threads.emplace_back([this,
            &depth_image, &R_W_2_C, &T_W_2_C, &T_C_2_W, start_idx, end_idx, t]() {
            DEBUG_ALL("Thread " + std::to_string(t) + " Processing occupied blocks [" + std::to_string(start_idx) + ", " + std::to_string(end_idx) + ")");
            for (size_t i = start_idx; i < end_idx; ++i) {
                int block_idx = occ_blocks_[i];
                
                if (block_idx < 0 || block_idx >= blocks_.size()) {
                    DEBUG_WARNING("Thread " + std::to_string(t) + " Invalid block_idx " + std::to_string(block_idx) + " at position " + std::to_string(i));
                    continue;
                }
                
                Block* block = nullptr;
                Eigen::Vector3i block_grid_idx;
                Eigen::Vector3d block_center;
                
                // 第一次加锁：获取块信息并执行层级切换
                {
                    std::lock_guard<std::mutex> lock(block_mutex_[block_idx % NUM_BLOCK_MUTEXES]);
                    block = blocks_[block_idx];
                    if (block == nullptr) {
                        DEBUG_WARNING("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " is null, skipping");
                        continue;
                    }
                    
                    block_grid_idx = linearToBlockIdx(block_idx);
                    blockIdxToWorld(block_grid_idx, block_center);
                    
                    DEBUG_ALL("Thread " + std::to_string(t) + " Processing block " + std::to_string(block_idx) + 
                              " at position (" + std::to_string(block_center.x()) + ", " + std::to_string(block_center.y()) + ", " + std::to_string(block_center.z()) + ")" + 
                              " layer: " + std::to_string(static_cast<int>(block->layer_)));
                    
                    bool need_update = switchLayerWithProjectWithUpdateGlobal(block_idx, T_C_2_W, depth_image, R_W_2_C, T_W_2_C);
                    
                    if (!need_update) {
                        DEBUG_VERBOSE("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " doesn't need update, skipping projection");
                        {
                            std::lock_guard<std::mutex> active_lock(active_indices_mutex_);
                            if (!block->is_free()) {
                                active_block_indices_.insert(block_idx);
                            } else {
                                active_block_indices_.erase(block_idx);
                            }
                        }
                        continue;
                    }
                    
                    // 重新获取块引用
                    block = blocks_[block_idx];
                    if (block == nullptr) {
                        DEBUG_WARNING("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " became null after layer switch");
                        continue;
                    }
                    
                    DEBUG_VERBOSE("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + 
                              " after layer switch - layer: " + std::to_string(static_cast<int>(block->layer_)) + 
                              " is_free: " + std::to_string(block->is_free()));
                }
                
                // 无锁区域：进行投影计算
                DEBUG_ALL("Thread " + std::to_string(t) + " Starting projection calculation for block " + std::to_string(block_idx));
                std::vector<VoxelProjectionResult> voxel_results;
                std::vector<SubVoxelProjectionResult> subvoxel_results;
                bool block_updated = false;
                
                if (block->layer_ == LayerType::VOXEL && block->is_voxel_allocated_) {
                    voxel_results.reserve(block->voxels_.size());
                    DEBUG_ALL("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " - processing VOXEL layer with " + std::to_string(block->voxels_.size()) + " voxels");
                    
                    for (int vox_idx = 0; vox_idx < block->voxels_.size(); ++vox_idx) {
                        if (block->voxels_[vox_idx] != nullptr) {
                            Eigen::Vector3i voxel_grid_idx = localLinearToVoxelIdx(vox_idx, block_grid_idx);
                            Eigen::Vector3d voxel_center;
                            voxelIdxToWorld(voxel_grid_idx, voxel_center);
                            
                            VoxelProjectionStatus status = projectVoxelOnce(depth_image, R_W_2_C, T_W_2_C, 
                                                                        voxel_center, LayerType::VOXEL, voxel_res_, 
                                                                        MIN_VALID_RATIO_VOXEL_, depth_threshold_voxel_);
                            
                            voxel_results.push_back({vox_idx, status});
                        }
                    }
                    DEBUG_ALL("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " - completed voxel projections: " + std::to_string(voxel_results.size()));
                } else if (block->layer_ == LayerType::SUBVOXEL && block->is_voxel_allocated_) {
                    subvoxel_results.reserve(total_voxel_in_block_ * total_subvoxel_in_voxel_);
                    DEBUG_ALL("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " - processing SUBVOXEL layer");
                    int processed_subvoxels = 0;
                    for (int vox_idx = 0; vox_idx < block->voxels_.size(); ++vox_idx) {
                        Voxel* voxel = block->voxels_[vox_idx];
                        if (voxel != nullptr && voxel->is_subvoxel_allocated_) {
                            Eigen::Vector3i voxel_grid_idx = localLinearToVoxelIdx(vox_idx, block_grid_idx);
                            Eigen::Vector3d voxel_center;
                            voxelIdxToWorld(voxel_grid_idx, voxel_center);
                            
                            VoxelProjectionStatus voxel_status = projectVoxelOnce(depth_image, R_W_2_C, T_W_2_C, 
                                                                                voxel_center, LayerType::VOXEL, voxel_res_, 
                                                                                MIN_VALID_RATIO_VOXEL_, depth_threshold_voxel_);
                            
                            if (voxel_status == VoxelProjectionStatus::MATCHED || 
                                voxel_status == VoxelProjectionStatus::LESS_VALID_DATA ||
                                voxel_status == VoxelProjectionStatus::OUT_OF_IMAGE ||
                                voxel_status == VoxelProjectionStatus::FREE ||
                                voxel_status == VoxelProjectionStatus::NOT_MATCHED) {
                                for (int subvox_idx = 0; subvox_idx < voxel->subvoxel_values_.size(); ++subvox_idx) {
                                    Eigen::Vector3i subvoxel_grid_idx = localLinearToSubVoxelIdx(subvox_idx, voxel_grid_idx);
                                    Eigen::Vector3d subvoxel_center;
                                    subVoxelIdxToWorld(subvoxel_grid_idx, subvoxel_center);
                                    
                                    VoxelProjectionStatus status = projectVoxelOnce(depth_image, R_W_2_C, T_W_2_C, 
                                                                                subvoxel_center, LayerType::SUBVOXEL, sub_voxel_res_, 
                                                                                MIN_VALID_RATIO_SUB_, depth_threshold_subvoxel_);
                                    
                                    subvoxel_results.push_back({vox_idx, subvox_idx, status});
                                    processed_subvoxels++;
                                }
                            }
                            // else if(){
                            //     for (int subvox_idx = 0; subvox_idx < voxel->subvoxel_values_.size(); ++subvox_idx) {
                            //         Eigen::Vector3i subvoxel_grid_idx = localLinearToSubVoxelIdx(subvox_idx, voxel_grid_idx);
                            //         Eigen::Vector3d subvoxel_center;
                            //         subvoxel_results.push_back({vox_idx, subvox_idx, voxel_status});
                            //     }
                            // }
                        }
                    }
                    DEBUG_ALL("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " - completed subvoxel projections: " + std::to_string(processed_subvoxels));
                }
                
                // 第二次加锁：应用计算结果
                DEBUG_ALL("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " - applying projection results (voxels: " + std::to_string(voxel_results.size()) + ", subvoxels: " + std::to_string(subvoxel_results.size()) + ")");
                {
                    std::lock_guard<std::mutex> lock(block_mutex_[block_idx % NUM_BLOCK_MUTEXES]);
                    
                    // 验证块状态
                    if (blocks_[block_idx] != block || block == nullptr) {
                        DEBUG_WARNING("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " state changed during projection, skipping result application");
                        continue;
                    }
                    
                    // 应用计算结果
                    if (block->layer_ == LayerType::BLOCK) {
                        DEBUG_VERBOSE("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " - updating BLOCK layer occupancy");
                        updateOccupancyValue(block->occupancy_value_, block->is_free_, prob_hit_log_);
                    } else if (block->layer_ == LayerType::VOXEL) {
                        DEBUG_VERBOSE("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " - updating VOXEL layer, processing " + std::to_string(voxel_results.size()) + " voxel results");
                        int updated_voxels = 0;
                        for (const auto& result : voxel_results) {
                            if (result.index < block->voxels_.size() && block->voxels_[result.index] != nullptr) {
                                Voxel* voxel = block->voxels_[result.index];
                                switch (result.status) {
                                    case VoxelProjectionStatus::BEHIND_CAMERA:
                                    case VoxelProjectionStatus::OUT_OF_IMAGE:
                                    case VoxelProjectionStatus::OCCLUDED:                                
                                    case VoxelProjectionStatus::LESS_VALID_DATA:
                                    case VoxelProjectionStatus::NO_DATA:    
                                    case VoxelProjectionStatus::NO_VALID_DATA:                                
                                        continue;
                                    case VoxelProjectionStatus::NOT_MATCHED:
                                    case VoxelProjectionStatus::FREE:
                                    
                                        updateOccupancyValue(voxel->occupancy_value_, voxel->is_free_, prob_miss_log_);
                                        updated_voxels++;
                                        break;
                                    case VoxelProjectionStatus::MATCHED:
                                    
                                        updateOccupancyValue(voxel->occupancy_value_, voxel->is_free_, prob_hit_log_);
                                        block_updated = true;
                                        updated_voxels++;
                                        break;
                                }
                            }
                        }
                        DEBUG_VERBOSE("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " - updated " + std::to_string(updated_voxels) + " voxels");
                        
                        if (block_updated) {
                            DEBUG_VERBOSE("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " - propagating voxel layer occupancy up");
                            propagateOccupancyUp(block);
                        }
                    } else if (block->layer_ == LayerType::SUBVOXEL) {
                        DEBUG_VERBOSE("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " - updating SUBVOXEL layer, processing " + std::to_string(subvoxel_results.size()) + " subvoxel results");
                        int updated_subvoxels = 0;
                        for (const auto& result : subvoxel_results) {
                            if (result.voxel_index < block->voxels_.size() && 
                                block->voxels_[result.voxel_index] != nullptr &&
                                result.subvoxel_index < block->voxels_[result.voxel_index]->subvoxel_values_.size()) {
                                
                                float &value = block->voxels_[result.voxel_index]->subvoxel_values_[result.subvoxel_index];
                                switch (result.status) {
                                    case VoxelProjectionStatus::BEHIND_CAMERA:
                                    case VoxelProjectionStatus::OUT_OF_IMAGE:
                                    case VoxelProjectionStatus::OCCLUDED:
                                    case VoxelProjectionStatus::LESS_VALID_DATA:
                                    case VoxelProjectionStatus::NO_DATA:
                                    case VoxelProjectionStatus::NO_VALID_DATA:
                                        continue;
                                    case VoxelProjectionStatus::NOT_MATCHED:
                                    case VoxelProjectionStatus::FREE:
                                        {
                                            float new_value = value + prob_miss_log_;
                                            value = std::min(std::max(new_value, clamp_min_log_), clamp_max_log_);
                                            block_updated = true;
                                            updated_subvoxels++;
                                        }
                                        break;
                                    case VoxelProjectionStatus::MATCHED:
                                        {
                                            float new_value = value + prob_hit_log_;
                                            value = std::min(std::max(new_value, clamp_min_log_), clamp_max_log_);
                                            block_updated = true;
                                            updated_subvoxels++;
                                        }
                                        break;
                                }
                            }
                        }
                        DEBUG_VERBOSE("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " - updated " + std::to_string(updated_subvoxels) + " subvoxels");
                        
                        if (block_updated) {
                            DEBUG_VERBOSE("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " - propagating subvoxel layer occupancy up");
                            propagateOccupancyUp(block);
                        }
                    }
                    
                    // 更新活动索引
                    {
                        std::lock_guard<std::mutex> active_lock(active_indices_mutex_);
                        if (!block->is_free()) {
                            active_block_indices_.insert(block_idx);
                        } else {
                            active_block_indices_.erase(block_idx);
                        }
                    }
                    
                    DEBUG_VERBOSE("Thread " + std::to_string(t) + " Block " + std::to_string(block_idx) + " - completed processing, is_free: " + std::to_string(block->is_free()));
                }
            }
            DEBUG_ALL("Thread " + std::to_string(t) + " completed processing " + std::to_string(end_idx - start_idx) + " occupied blocks");
        });
    }
    
    // 等待所有占据块线程完成
    DEBUG_VERBOSE("Waiting for " + std::to_string(occ_threads.size()) + " occupied block threads to complete...");
    for (size_t i = 0; i < occ_threads.size(); ++i) {
        if (occ_threads[i].joinable()) {
            occ_threads[i].join();
            DEBUG_VERBOSE("Occupied thread " + std::to_string(i) + " completed");
        }
    }
    DEBUG_VERBOSE("========== All OCCUPIED block threads completed ==========");

    // 清空处理过的块列表
    DEBUG_VERBOSE("Clearing processed block lists (free: " + std::to_string(free_blocks_.size()) + ", occ: " + std::to_string(occ_blocks_.size()) + ")");
    free_blocks_.clear();
    occ_blocks_.clear();
    DEBUG_VERBOSE("voxelPolarProjectionProcessWithRaycast completed - Thread ID: " + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())));
}

// 将多层级体素转换为ROS消息
void PCSOGMMap::fillVoxelGridMsg(std::vector<multilayer::VoxelGridMsg>& msg_array, 
                             const std::vector<LayerVoxel>& voxels) const {
    msg_array.clear();
    msg_array.reserve(voxels.size());
    
    for (const auto& voxel : voxels) {
        multilayer::VoxelGridMsg msg;
        msg.position.x = voxel.position.x();
        msg.position.y = voxel.position.y();
        msg.position.z = voxel.position.z();
        msg.layer = static_cast<uint8_t>(voxel.layer);
        
        msg_array.push_back(msg);
    }
}

// 计算点的方位角和仰角（相对于相机坐标系）
void PCSOGMMap::cartesianToPolar(const Eigen::Vector3d& pt_camera, double& azimuth, double& elevation) {
    // 计算方位角（相对于z轴的水平角度）
    azimuth = atan2(pt_camera.y(), pt_camera.x());
    
    // 计算仰角（相对于xz平面的垂直角度）
    elevation = atan2(pt_camera.z(), pt_camera.head<2>().norm());
}

// 极角到像素坐标的转换
// 更新极角到像素坐标的转换以适配球面投影
void PCSOGMMap::polarToPixel(double azimuth, double elevation, int& u, int& v) const {
    u = rad2idx(azimuth, true);   // 水平方向
    v = rad2idx(elevation, false); // 垂直方向
    
    // 确保像素坐标在有效范围内
    // u = std::max(0, std::min(u, depth_width_ - 1));
    // v = std::max(0, std::min(v, depth_height_ - 1));
}

int PCSOGMMap::rad2idx(double rad, bool is_horizontal) const {
    int idx = 0;
    
    if (is_horizontal) {
        // 检查是否在FOV范围内
        if (rad < fov_theta_min_rad_ || rad > fov_theta_max_rad_) {
            return -1; // 超出FOV范围
        }
        
        // 处理边界情况
        if (fabs(rad - fov_theta_max_rad_) < sensor_res_hor_rad_.back()) {
            return depth_width_ - 1;
        }
        
        // 分段计算索引
        for (size_t i = 1; i < fov_theta_range_rad_.size(); ++i) {
            if (rad > fov_theta_range_rad_[i]) {
                idx += polar_M_[i-1];
            } else {
                idx += floor((rad - fov_theta_range_rad_[i-1]) / sensor_res_hor_rad_[i-1]);
                return idx;
            }
        }
    } else {
        // 检查是否在FOV范围内
        if (rad < fov_phi_min_rad_ || rad > fov_phi_max_rad_) {
            return -1; // 超出FOV范围
        }
        
        // 处理边界情况
        if (fabs(rad - fov_phi_max_rad_) < sensor_res_vert_rad_.back()) {
            return 0;
        }
        
        // 分段计算索引
        for (size_t i = 1; i < fov_phi_range_rad_.size(); ++i) {
            if (rad > fov_phi_range_rad_[i]) {
                idx += polar_N_[i-1];
            } else {
                idx += floor((rad - fov_phi_range_rad_[i-1]) / sensor_res_vert_rad_[i-1]);
                return depth_height_ - 1 - idx; // 翻转索引，深度图纵向索引从上到下为0~depth_height_-1
            }
        }
    }
    return idx;
}

// 计算体素边界的极角范围
void PCSOGMMap::computeAngularBounds(const Eigen::Vector3d& center_camera, double distance,
                                       double radius, double& min_azimuth, double& max_azimuth,
                                       double& min_elevation, double& max_elevation) {
    // 计算体素在相机坐标系下的视角范围
    double angular_size = asin(radius / distance);
    
    // 计算中心点的方位角和仰角
    double center_azimuth, center_elevation;
    cartesianToPolar(center_camera, center_azimuth, center_elevation);
    
    // 根据距离和体素大小计算角度范围
    // 使用余弦定理可以获得更精确的角度范围，这里使用简化近似
    min_azimuth = center_azimuth - angular_size;
    max_azimuth = center_azimuth + angular_size;
    min_elevation = center_elevation - angular_size;
    max_elevation = center_elevation + angular_size;
    
    // 确保方位角在[-π, π]范围内
    while (min_azimuth < -M_PI) min_azimuth += 2 * M_PI;
    while (max_azimuth > M_PI) max_azimuth -= 2 * M_PI;
}

DepthPatchStats PCSOGMMap::getDepthPatchStatsFromPyramid(int level,
    int min_u, int max_u, int min_v, int max_v,
    double voxel_z_min, double voxel_z_max) {
    
    DepthPatchStats stats = {};
    
    if (level >= depth_pyramid_.depth_levels.size()) {
        stats.has_valid_data = false;
        return stats;
    }

    stats.pyramid_level = level;
    
    const cv::Mat& depth_image = depth_pyramid_.depth_levels[level];
    double scale_factor = depth_pyramid_.scale_factors[level];
    int level_width = depth_pyramid_.level_sizes[level].first;
    int level_height = depth_pyramid_.level_sizes[level].second;

    // 安全裁剪：确保用于积分图的原图坐标在有效范围内
    // 注意：积分图大小为 (rows+1) x (cols+1)，但这里传入的是原图索引，需要限制在 [0, cols-1] / [0, rows-1]
    int orig_width = depth_width_;
    int orig_height = depth_height_;
    
    // 如果原图宽高未初始化，回退到当前层级尺寸的上采样估计，避免非法访问
    if (orig_width <= 0 || orig_height <= 0) {
        orig_width = level_width;
        orig_height = level_height;
    }
    
    // 规范化区间：确保 min <= max
    if (min_u > max_u) std::swap(min_u, max_u);
    if (min_v > max_v) std::swap(min_v, max_v);
    
    // 裁剪到合法范围
    min_u = std::max(0, std::min(min_u, orig_width - 1));
    max_u = std::max(0, std::min(max_u, orig_width - 1));
    min_v = std::max(0, std::min(min_v, orig_height - 1));
    max_v = std::max(0, std::min(max_v, orig_height - 1));
    
    // 如果裁剪后区间为空，直接返回无效数据
    if (min_u > max_u || min_v > max_v) {
        stats.has_valid_data = false;
        return stats;
    }
    
    // 将原图坐标转换到当前层级坐标
    int scaled_min_u = static_cast<int>(min_u * scale_factor);
    int scaled_max_u = static_cast<int>(max_u * scale_factor);
    int scaled_min_v = static_cast<int>(min_v * scale_factor);
    int scaled_max_v = static_cast<int>(max_v * scale_factor);
    
    // 确保坐标在图像范围内
    scaled_min_u = std::max(0, std::min(scaled_min_u, level_width - 1));
    scaled_max_u = std::max(0, std::min(scaled_max_u, level_width - 1));
    scaled_min_v = std::max(0, std::min(scaled_min_v, level_height - 1));
    scaled_max_v = std::max(0, std::min(scaled_max_v, level_height - 1));
    
    // **使用原始积分图计算均值和标准差（所有层级都使用这个方法）**
    if (integral_images_ready_) {
        // 将原图索引转换为积分图安全索引（+1，并裁剪到边界）
        int ii_min_u = std::max(0, std::min(min_u, depth_integral_.cols - 1));
        int ii_max_u = std::max(0, std::min(max_u + 1, depth_integral_.cols - 1));
        int ii_min_v = std::max(0, std::min(min_v, depth_integral_.rows - 1));
        int ii_max_v = std::max(0, std::min(max_v + 1, depth_integral_.rows - 1));

        // 使用积分图计算统计值（注意积分图第一行/列是0前缀）
        double sum = depth_integral_.at<double>(ii_max_v, ii_max_u) 
                   - depth_integral_.at<double>(ii_max_v, ii_min_u)
                   - depth_integral_.at<double>(ii_min_v, ii_max_u)
                   + depth_integral_.at<double>(ii_min_v, ii_min_u);
                   
        double squared_sum = depth_squared_integral_.at<double>(ii_max_v, ii_max_u)
                           - depth_squared_integral_.at<double>(ii_max_v, ii_min_u)
                           - depth_squared_integral_.at<double>(ii_min_v, ii_max_u)
                           + depth_squared_integral_.at<double>(ii_min_v, ii_min_u);
                           
        int valid_count_integral = depth_valid_count_.at<int>(ii_max_v, ii_max_u)
                                 - depth_valid_count_.at<int>(ii_max_v, ii_min_u)
                                 - depth_valid_count_.at<int>(ii_min_v, ii_max_u)
                                 + depth_valid_count_.at<int>(ii_min_v, ii_min_u);
        
        if (valid_count_integral > 0) {
            stats.has_valid_data = true;
            stats.mean_depth = sum / valid_count_integral;
            
            // 计算标准差
            double variance = (squared_sum / valid_count_integral) - (stats.mean_depth * stats.mean_depth);
            stats.std_dev = std::sqrt(std::max(0.0, variance));
        } else {
            stats.has_valid_data = false;
            return stats;
        }
    } else {
        // 如果积分图不可用，回退到直接计算（这种情况不应该发生）
        stats.has_valid_data = false;
        return stats;
    }
    
    // **对当前层级的深度图进行全采样计算像素比例**
    stats.total_pixels = (scaled_max_u - scaled_min_u + 1) * (scaled_max_v - scaled_min_v + 1);
    
    int pixels_before_count = 0;
    int pixels_after_count = 0;
    int pixels_in_voxel_count = 0;
    int total_sampled = 0;
    
    // 全采样当前层级的深度图
    for (int v = scaled_min_v; v <= scaled_max_v; ++v) {
        if (v >= level_height) break;
        
        for (int u = scaled_min_u; u <= scaled_max_u; ++u) {
            if (u >= level_width) break;
            
            double pixel_depth = 0.0;
            
            pixel_depth = static_cast<double>(depth_image.at<float>(v, u));
            
            if (pixel_depth > depth_mindist_ && pixel_depth < depth_maxdist_) {
                total_sampled++;
                
                
                if (pixel_depth < voxel_z_min) {
                    pixels_before_count++;
                } else if (pixel_depth > voxel_z_max) {
                    pixels_after_count++;
                } else {
                    pixels_in_voxel_count++;
                }
            }
        }
    }
    
    // if(level >= 1 && total_sampled < 16){
    //     ROS_INFO_STREAM("total_sampled: " << total_sampled 
    //                      << ", scaled to level: " << level
    //                      << "mean_depth: " << stats.mean_depth);
    // }

    double upscale_factor = upscale_factor_[level];

    // 计算比例统计量
    if (total_sampled > 0) {
        stats.pixels_before_ratio = static_cast<double>(pixels_before_count) / total_sampled;
        stats.pixels_after_ratio = static_cast<double>(pixels_after_count) / total_sampled;
        stats.pixels_in_voxel_ratio = static_cast<double>(pixels_in_voxel_count) / total_sampled;
        stats.valid_pixels = pixels_in_voxel_count;
        stats.total_pixels = total_sampled;

        if (level > 0) {
            stats.valid_pixels *= upscale_factor;
            stats.total_pixels *= upscale_factor;
        }

        stats.has_valid_data = true;
    } else {
        // 如果当前层级没有有效像素，但积分图有统计信息，则设置默认比例
        stats.pixels_before_ratio = 0.0;
        stats.pixels_after_ratio = 0.0;
        stats.pixels_in_voxel_ratio = 0.0;
        stats.valid_pixels = 0;
    }
    
    return stats;
}

DepthPatchStats PCSOGMMap::getDepthPatchStats(const cv::Mat &depth_image,
                                         int min_u, int max_u, int min_v, int max_v,
                                         double voxel_z_min, double voxel_z_max) {
                                            
    // 计算投影区域面积
    int projection_area = (max_u - min_u + 1) * (max_v - min_v + 1);
    
    // **优先使用金字塔版本**
    if (pyramid_ready_) {
        int pyramid_level = selectPyramidLevel(projection_area);
        return getDepthPatchStatsFromPyramid(pyramid_level, min_u, max_u, min_v, max_v, 
                                           voxel_z_min, voxel_z_max);
    }

    DepthPatchStats stats = {};
    
    // 步骤 1: 执行高效的自适应采样
    int patch_width = max_u - min_u + 1;
    int patch_height = max_v - min_v + 1;
    int total_pixels_in_patch = patch_width * patch_height;
    
    // 根据总体素数量自适应选择采样比例
    double sampling_ratio;
    if (total_pixels_in_patch <= 50) {
        sampling_ratio = 1.0; // 极小范围：全采样
    } else if (total_pixels_in_patch <= 100) {
        sampling_ratio = 0.64;  // 小范围：高采样率
    } else if (total_pixels_in_patch <= 500) {
        sampling_ratio = 0.32;  // 中等范围：中等采样率
    } else if (total_pixels_in_patch <= 1000) {
        sampling_ratio = 0.24; // 大范围：低采样率
    } else {
        sampling_ratio = 0.16; // 超大范围：很低采样率
    }
    
    // 计算采样步长
    int target_sample_count = static_cast<int>(total_pixels_in_patch * sampling_ratio);
    target_sample_count = std::max(target_sample_count, 1);
    
    double target_samples_per_dim = sqrt(static_cast<double>(target_sample_count));
    int step_u = std::max(1, static_cast<int>(patch_width / target_samples_per_dim + 0.5));
    int step_v = std::max(1, static_cast<int>(patch_height / target_samples_per_dim + 0.5));
    
    step_u = std::min(step_u, patch_width);
    step_v = std::min(step_v, patch_height);
    
    // 预分配内存，避免push_back的重复分配
    std::vector<double> total_depths;
    total_depths.reserve(target_sample_count);

    int row_offset = 0;
    int pixels_before_count = 0;
    int pixels_after_count = 0;
    int pixels_in_voxel_count = 0;
    int total_sampled_pixels = 0;
    
    for (int v = min_v; v <= max_v; v += step_v) {
        if (v < 0 || v >= depth_height_) continue;
        
        // const uint16_t* row_ptr_16 = depth_image.ptr<uint16_t>(v);
        const float* row_ptr = depth_image.ptr<float>(v);
        int start_u = min_u + (row_offset % step_u);
        
        for (int u = start_u; u <= max_u; u += step_u) {
            if (u < 0 || u >= depth_width_) continue;
            
            double pixel_depth = static_cast<double>(row_ptr[u]);
            // if(pixel_depth!=-1.0){
            //     ROS_INFO_STREAM("Pixel depth at (" << u << ", " << v << "): " 
            //                 << pixel_depth);
            // }
                
            // 检查是否为有效深度
            if (pixel_depth > depth_mindist_ && pixel_depth < depth_maxdist_) {
                total_sampled_pixels++;
                total_depths.push_back(pixel_depth);
                
                // 基于比例的分类：检查像素相对体素深度范围的位置
                if (pixel_depth < voxel_z_min) {
                    pixels_before_count++;
                } else if (pixel_depth > voxel_z_max) {
                    pixels_after_count++;
                } else {
                    pixels_in_voxel_count++;
                }
            }
        }
        row_offset++;
    }

    // 计算统计信息
    if (total_depths.empty() || total_sampled_pixels == 0) {
        stats.has_valid_data = false;
        return stats;
    }
    
    stats.has_valid_data = true;
    stats.total_pixels = total_sampled_pixels;
    stats.valid_pixels = pixels_in_voxel_count;
    
    // 计算比例统计量（这是核心优化）
    stats.pixels_before_ratio = static_cast<double>(pixels_before_count) / total_sampled_pixels;
    stats.pixels_after_ratio = static_cast<double>(pixels_after_count) / total_sampled_pixels;
    stats.pixels_in_voxel_ratio = static_cast<double>(pixels_in_voxel_count) / total_sampled_pixels;
    
    // 计算平均值
    double sum = std::accumulate(total_depths.begin(), total_depths.end(), 0.0);
    stats.mean_depth = sum / total_depths.size();
    
    // 计算标准差
    double variance = 0.0;
    for (const auto& depth : total_depths) {
        variance += (depth - stats.mean_depth) * (depth - stats.mean_depth);
    }
    stats.std_dev = std::sqrt(variance / total_depths.size());
    
    return stats;
}

// 世界坐标与各级索引转换
void PCSOGMMap::worldToSubVoxelIdx(const Eigen::Vector3d& pos, Eigen::Vector3i& idx) const{
    for (int i = 0; i < 3; i++) {
    idx[i] = static_cast<int>(std::floor(pos[i] * sub_voxel_res_inv_));
}
}
void PCSOGMMap::worldToVoxelIdx(const Eigen::Vector3d& pos, Eigen::Vector3i& idx) const{
    for (int i = 0; i < 3; i++) {
        idx[i] = static_cast<int>(std::floor(pos[i] * voxel_res_inv_));
    }
}
void PCSOGMMap::worldToBlockIdx(const Eigen::Vector3d& pos, Eigen::Vector3i& idx) const{
    for (int i = 0; i < 3; i++) {
        idx[i] = static_cast<int>(std::floor(pos[i] * block_res_inv_));
    }
}

// 索引间转换
void PCSOGMMap::subVoxelIdxToVoxelIdx(const Eigen::Vector3i& subvoxel_idx, Eigen::Vector3i& voxel_idx) const{
    for (int i = 0; i < 3; i++) {
        voxel_idx[i] = subvoxel_idx[i] >> voxel_depth_; 
    }
}
void PCSOGMMap::subVoxelIdxToBlockIdx(const Eigen::Vector3i& subvoxel_idx, Eigen::Vector3i& block_idx) const{
    for (int i = 0; i < 3; i++) {
        block_idx[i] = subvoxel_idx[i] >> block_depth_;
    }
}
void PCSOGMMap::voxelIdxToBlockIdx(const Eigen::Vector3i& voxel_idx, Eigen::Vector3i& block_idx) const{
    for (int i = 0; i < 3; i++) {
        block_idx[i] = voxel_idx[i] >> (block_depth_ - voxel_depth_); 
    }
}

// 各级索引转世界坐标（返回中心点）
void PCSOGMMap::subVoxelIdxToWorld(const Eigen::Vector3i& subvoxel_idx, Eigen::Vector3d& pos) const{
    for (int i = 0; i < 3; i++) {
        pos[i] = (subvoxel_idx[i] + 0.5) * sub_voxel_res_;
    }
}
void PCSOGMMap::voxelIdxToWorld(const Eigen::Vector3i& voxel_idx, Eigen::Vector3d& pos) const{
    for (int i = 0; i < 3; i++) {
        pos[i] = (voxel_idx[i] + 0.5) * voxel_res_;
    }
}
void PCSOGMMap::blockIdxToWorld(const Eigen::Vector3i& block_idx, Eigen::Vector3d& pos) const{
    for (int i = 0; i < 3; i++) {
        pos[i] = (block_idx[i] + 0.5) * block_res_;
    }
}
void PCSOGMMap::subVoxelIdxToLocalLinear(const Eigen::Vector3i& subvoxel_idx, int& local_linear_idx) const{
    local_linear_idx = (subvoxel_idx.x() & local_subvoxel_mask_) + 
                       ((subvoxel_idx.y() & local_subvoxel_mask_) << voxel_depth_) + 
                       ((subvoxel_idx.z() & local_subvoxel_mask_) << voxel_depth_double_);
}
void PCSOGMMap::voxelIdxToLocalLinear(const Eigen::Vector3i& voxel_idx, int& local_linear_idx) const{
    local_linear_idx = (voxel_idx.x() & local_voxel_mask_) + 
                       ((voxel_idx.y() & local_voxel_mask_) << voxel_to_block_depth_) + 
                       ((voxel_idx.z() & local_voxel_mask_) << voxel_to_block_depth_double_);
}
void PCSOGMMap::blockIdxToLocalLinear(const Eigen::Vector3i& block_idx, int& local_linear_idx) const{
    // 计算块在地图范围内的相对位置
    Eigen::Vector3i block_offset = block_idx;
    for (int i = 0; i < 3; i++) {
        // 处理循环索引
        block_offset[i] = block_offset[i] % block_num_[i];
        if (block_offset[i] < 0) {
            block_offset[i] += block_num_[i];
        }
    }
    
    // 转换为线性索引
    local_linear_idx = block_offset[0]  + block_offset[1] * block_num_x_ + block_offset[2] * block_num_xy_;
    // local_linear_idx = block_offset[2] + block_offset[1] * block_num_z_ + block_offset[0] * block_num_yz_;
}

// 局部线性索引转子体素索引
Eigen::Vector3i PCSOGMMap::localLinearToSubVoxelIdx(int linear_idx, const Eigen::Vector3i& voxel_idx) const {
    Eigen::Vector3i local_idx;
    // local_idx[2] = linear_idx % subvoxel_num_in_voxel_;
    // linear_idx /= subvoxel_num_in_voxel_;
    // local_idx[1] = linear_idx % subvoxel_num_in_voxel_;
    // local_idx[0] = linear_idx / subvoxel_num_in_voxel_;
    local_idx[0] = linear_idx & local_subvoxel_mask_;  // 提取 x 分量
    local_idx[1] = (linear_idx >> voxel_depth_) & local_subvoxel_mask_;  // 提取 y 分量
    local_idx[2] = (linear_idx >> voxel_depth_double_) & local_subvoxel_mask_;  // 提取 z 分量
    
    // 计算全局子体素索引
    Eigen::Vector3i subvoxel_idx;
    for (int i = 0; i < 3; i++) {
        // 注意：对带符号的负数进行左移是未定义行为，使用乘法替代以保证语义正确
        subvoxel_idx[i] = voxel_idx[i] * (1 << voxel_depth_) + local_idx[i];
    }
    
    return subvoxel_idx;
}

// 局部线性索引转体素索引
Eigen::Vector3i PCSOGMMap::localLinearToVoxelIdx(int linear_idx, const Eigen::Vector3i& block_idx) const {
    Eigen::Vector3i local_idx;
    // local_idx[2] = linear_idx % voxel_num_in_block_;
    // linear_idx /= voxel_num_in_block_;
    // local_idx[1] = linear_idx % voxel_num_in_block_;
    // local_idx[0] = linear_idx / voxel_num_in_block_;
    local_idx[0] = linear_idx & local_voxel_mask_;  // 提取 x 分量
    local_idx[1] = (linear_idx >> voxel_to_block_depth_) & local_voxel_mask_;  // 提取 y 分量
    local_idx[2] = (linear_idx >> voxel_to_block_depth_double_) & local_voxel_mask_;  // 提取 z 分量
    
    // 计算全局体素索引
    Eigen::Vector3i voxel_idx;
    for (int i = 0; i < 3; i++) {
        // 同理：避免对可能为负数的 block_idx 左移，改为乘法
        voxel_idx[i] = block_idx[i] * (1 << (block_depth_ - voxel_depth_)) + local_idx[i];
    }
    
    return voxel_idx;
}

// 线性索引转块索引
Eigen::Vector3i PCSOGMMap::linearToBlockIdx(int linear_idx) const {
    Eigen::Vector3i map_idx;
    map_idx[2] = linear_idx / block_num_xy_;
    linear_idx -= map_idx[2] * block_num_xy_;
    map_idx[1] = linear_idx / block_num_x_;
    map_idx[0] = linear_idx % block_num_x_;
    // linear_idx -= map_idx[1] * block_num_x_;
    // map_idx[0] = linear_idx;

    // map_idx[0] = linear_idx / block_num_yz_;  // 计算 x 分量
    // linear_idx -= map_idx[0] * block_num_yz_;  // 更新线性索引
    // map_idx[1] = linear_idx / block_num_z_;  // 计算 y 分量
    // map_idx[2] = linear_idx % block_num_z_;  // 计算 z 分量
    
    // 计算全局块索引
    Eigen::Vector3i block_idx;
    for (int i = 0; i < 3; i++) {
        map_idx[i] = (map_idx[i] - origin_block_[i]) % block_num_[i];
        if (map_idx[i] < 0) {
            map_idx[i] += block_num_[i];
        }
    }
    block_idx = map_idx + origin_block_;
    
    return block_idx;
}

// 检查子体素索引是否在地图范围内
bool PCSOGMMap::isSubVoxelIdxInMap(const Eigen::Vector3i& subvoxel_idx) const {
    Eigen::Vector3i block_idx;
    subVoxelIdxToBlockIdx(subvoxel_idx, block_idx);
    return isBlockIdxInMap(block_idx);
}

// 检查体素索引是否在地图范围内
bool PCSOGMMap::isVoxelIdxInMap(const Eigen::Vector3i& voxel_idx) const {
    Eigen::Vector3i block_idx;
    voxelIdxToBlockIdx(voxel_idx, block_idx);
    return isBlockIdxInMap(block_idx);
}

// 检查块索引是否在地图范围内
bool PCSOGMMap::isBlockIdxInMap(const Eigen::Vector3i& block_idx) const {
    Eigen::Vector3i rel_idx;
    for (int i = 0; i < 3; i++) {
        rel_idx[i] = block_idx[i] - origin_block_[i];
        // 考虑循环地图
        if (rel_idx[i] < 0 || rel_idx[i] >= block_num_[i]) {
            return false;
        }
    }
    return true;
}

void PCSOGMMap::getLocalMapState(std::vector<multilayer::VoxelGridMsg>& occupied_cells) const {
    occupied_cells.clear();
    // 预估大小，避免多次内存重分配
    occupied_cells.reserve(active_block_indices_.size() * 16); 

    // 不再遍历整个三维空间，而是只遍历被激活的块！
    // 效率从 O(N*M*K) 降低到 O(ActiveBlockCount)
    for (const int linear_idx : active_block_indices_) {
        if (linear_idx < 0 || linear_idx >= blocks_.size() || blocks_[linear_idx] == nullptr) {
            continue;
        }

        const Block* block = blocks_[linear_idx];

        // 虽然活动列表里的块理论上不应是free的，但为安全起见再检查一次
        if (block->is_free()) {
            continue; 
        }

        // 获取块的三维索引，用于后续计算
        Eigen::Vector3i current_block_idx = linearToBlockIdx(linear_idx);

        // 根据Block当前的层级，提取对应分辨率的占据信息
        switch (block->layer_) {
            case LayerType::BLOCK: {
                multilayer::VoxelGridMsg msg;
                Eigen::Vector3d pos;
                blockIdxToWorld(current_block_idx, pos);
                msg.position.x = pos.x();
                msg.position.y = pos.y();
                msg.position.z = pos.z();
                msg.layer = static_cast<uint8_t>(LayerType::BLOCK);
                occupied_cells.push_back(msg);
                break;
            }
            case LayerType::VOXEL: {
                if (block->is_voxel_allocated_) {
                    for (int i = 0; i < block->voxels_.size(); ++i) {
                        const Voxel* voxel = block->voxels_[i];
                        if (voxel != nullptr && !voxel->is_free_) {
                            multilayer::VoxelGridMsg msg;
                            Eigen::Vector3i voxel_idx = localLinearToVoxelIdx(i, current_block_idx);
                            Eigen::Vector3d pos;
                            voxelIdxToWorld(voxel_idx, pos);
                            msg.position.x = pos.x();
                            msg.position.y = pos.y();
                            msg.position.z = pos.z();
                            msg.layer = static_cast<uint8_t>(LayerType::VOXEL);
                            occupied_cells.push_back(msg);
                        }
                    }
                }
                break;
            }
            case LayerType::SUBVOXEL: {
                if (block->is_voxel_allocated_) {
                    for (int i = 0; i < block->voxels_.size(); ++i) {
                        const Voxel* voxel = block->voxels_[i];
                        if (voxel != nullptr && voxel->is_subvoxel_allocated_) {
                            Eigen::Vector3i voxel_idx = localLinearToVoxelIdx(i, current_block_idx);
                            for (int j = 0; j < voxel->subvoxel_values_.size(); ++j) {
                                // 检查子体素是否被占据
                                if (voxel->subvoxel_values_[j] >= min_occupancy_log_) {
                                    multilayer::VoxelGridMsg msg;
                                    Eigen::Vector3i subvoxel_idx = localLinearToSubVoxelIdx(j, voxel_idx);
                                    Eigen::Vector3d pos;
                                    subVoxelIdxToWorld(subvoxel_idx, pos);
                                    msg.position.x = pos.x();
                                    msg.position.y = pos.y();
                                    msg.position.z = pos.z();
                                    msg.layer = static_cast<uint8_t>(LayerType::SUBVOXEL);
                                    occupied_cells.push_back(msg);
                                }
                            }
                        }
                    }
                }
                break;
            }
        }
    }
}

// 添加到 PCSOGMMap 类的公有方法中
bool PCSOGMMap::saveSemanticKittiVoxels(const std::string& base_directory, 
                                      const Eigen::Vector3d& sensor_pos,
                                      double voxel_size,
                                      int grid_x, int grid_y, int grid_z) {
    // 确保目录存在
    if (!createDirectoryIfNotExists(base_directory)) {
        return false;
    }
    
    // 生成序列文件名
    std::ostringstream filename_stream;
    filename_stream << base_directory;
    if (base_directory.back() != '/') {
        filename_stream << '/';
    }
    filename_stream << std::setfill('0') << std::setw(6) << file_sequence_number << ".bin";
    std::string filename = filename_stream.str();
    
    // 增加序列号
    file_sequence_number++;

    size_t total_voxels = grid_x * grid_y * grid_z;
    std::vector<bool> occupied_grid;
    occupied_grid.reserve(total_voxels);
    
    // 计算网格的起始位置（以传感器为中心）
    Eigen::Vector3d grid_origin;
    grid_origin.x() = sensor_pos.x() - (grid_x * voxel_size) / 2.0;
    grid_origin.y() = sensor_pos.y() - (grid_y * voxel_size) / 2.0;
    grid_origin.z() = sensor_pos.z() - (grid_z * voxel_size) / 2.0;
    
    DEBUG_VERBOSE("[SemanticKITTI] Saving voxel grid centered at sensor position: " 
               + std::to_string(sensor_pos.x()) + ", " + std::to_string(sensor_pos.y()) + ", " + std::to_string(sensor_pos.z()));
    DEBUG_VERBOSE("[SemanticKITTI] Grid origin: " 
                  + std::to_string(grid_origin.x()) + ", " + std::to_string(grid_origin.y()) + ", " + std::to_string(grid_origin.z()));
    DEBUG_VERBOSE("[SemanticKITTI] Grid size: " + std::to_string(grid_x) + "x" + std::to_string(grid_y) + "x" + std::to_string(grid_z) 
               + ", voxel size: " + std::to_string(voxel_size) + "m");
    
    int filled_voxels = 0;
    
    // 遍历网格中的每个体素
    for (int x = 0; x < grid_x; ++x) {
        for (int y = 0; y < grid_y; ++y) {
            for (int z = 0; z < grid_z; ++z) {
                // 计算当前体素的世界坐标
                Eigen::Vector3d voxel_world_pos;
                voxel_world_pos.x() = grid_origin.x() + (x + 0.5) * voxel_size;
                voxel_world_pos.y() = grid_origin.y() + (y + 0.5) * voxel_size;
                voxel_world_pos.z() = grid_origin.z() + (z + 0.5) * voxel_size;
                
                // 检查该位置是否被占据
                bool is_occupied = isOccupiedPrecise(voxel_world_pos);
                
                // 添加到布尔网格
                occupied_grid.push_back(is_occupied);
                
                if (is_occupied) {
                    filled_voxels++;
                }
            }
        }
    }
    
    DEBUG_VERBOSE("[SemanticKITTI] Filled " + std::to_string(filled_voxels) + " out of " 
               + std::to_string(grid_x * grid_y * grid_z) + " voxels");
    
    // 打包成二进制位
    std::vector<unsigned char> binary_data;
    binary_data.reserve(occupied_grid.size() / 8 + 1);
    unsigned char current_byte = 0;
    
    for (size_t i = 0; i < occupied_grid.size(); ++i) {
        if (occupied_grid[i]) {
            current_byte |= (1 << (i % 8));
        }
        if ((i + 1) % 8 == 0 || i == occupied_grid.size() - 1) {
            binary_data.push_back(current_byte);
            current_byte = 0;
        }
    }
    
    // 写入二进制文件
    DEBUG_VERBOSE("[SemanticKITTI] Writing to file: " + filename);
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "[SemanticKITTI] ERROR: Cannot open file " << filename << std::endl;
        return false;
    }
    
    // 写入二进制位数据
    file.write(reinterpret_cast<const char*>(binary_data.data()), binary_data.size());
    
    if (!file.good()) {
        std::cerr << "[SemanticKITTI] ERROR: Failed to write voxel data to " << filename << std::endl;
        file.close();
        return false;
    }
    
    file.close();
    
    DEBUG_VERBOSE("[SemanticKITTI] Successfully saved voxel grid to " + filename);
    
    return true;
}


// 重载版本：使用默认参数
bool PCSOGMMap::saveSemanticKittiVoxels(const std::string& base_directory, 
                                      const Eigen::Vector3d& sensor_pos) {
    // 使用默认的 SemanticKITTI 参数
    double voxel_size = 0.2;  // 20cm 体素
    return saveSemanticKittiVoxels(base_directory, sensor_pos, voxel_size, 256, 256, 32);
}

// 修改创建目录的辅助函数，支持递归创建目录
bool PCSOGMMap::createDirectoryIfNotExists(const std::string& path) {
    // 检查路径是否为空
    if (path.empty()) {
        std::cerr << "[SemanticKITTI] ERROR: Empty path provided" << std::endl;
        return false;
    }
    
    struct stat info;
    
    // 如果目录已存在
    if (stat(path.c_str(), &info) == 0) {
        if (info.st_mode & S_IFDIR) {
            // 目录存在且是目录
            return true;
        } else {
            // 路径存在但不是目录
            std::cerr << "[SemanticKITTI] ERROR: " << path << " exists but is not a directory" << std::endl;
            return false;
        }
    }
    
    // 目录不存在，需要创建
    // 先尝试创建父目录
    size_t pos = path.find_last_of('/');
    if (pos != std::string::npos && pos > 0) {
        std::string parent_path = path.substr(0, pos);
        if (!createDirectoryIfNotExists(parent_path)) {
            return false;
        }
    }
    
    // 创建当前目录
    if (mkdir(path.c_str(), 0755) != 0) {
        int error = errno;
        std::cerr << "[SemanticKITTI] ERROR: Cannot create directory " << path 
                  << " - " << strerror(error) << " (errno: " << error << ")" << std::endl;
        
        // 提供一些常见错误的解决建议
        switch (error) {
            case EACCES:
                std::cerr << "[SemanticKITTI] HINT: Permission denied. Try running with sudo or check directory permissions." << std::endl;
                break;
            case ENOENT:
                std::cerr << "[SemanticKITTI] HINT: Parent directory does not exist." << std::endl;
                break;
            case EEXIST:
                // 如果目录已存在，这实际上是成功的
                if (stat(path.c_str(), &info) == 0 && (info.st_mode & S_IFDIR)) {
                    DEBUG_VERBOSE("[SemanticKITTI] Directory already exists: " + path);
                    return true;
                }
                break;
            case ENOSPC:
                std::cerr << "[SemanticKITTI] HINT: No space left on device." << std::endl;
                break;
            default:
                std::cerr << "[SemanticKITTI] HINT: Unknown error occurred." << std::endl;
                break;
        }
        return false;
    }
    
    DEBUG_VERBOSE("[SemanticKITTI] Successfully created directory: " + path);
    return true;
}

void PCSOGMMap::buildDepthPyramid(const cv::Mat& depth_image) {
    DEBUG_VERBOSE("PCSOGMMap::buildDepthPyramid started");
    
    try {
        depth_pyramid_.clear();
        
        // 第0层：原始图像
        DEBUG_VERBOSE("Creating level 0 (original image): " 
                      + std::to_string(depth_image.cols) + "x" + std::to_string(depth_image.rows));
        depth_pyramid_.depth_levels.push_back(depth_image.clone());
        depth_pyramid_.scale_factors.push_back(1.0);
        depth_pyramid_.level_sizes.push_back({depth_image.cols, depth_image.rows});
        
        // 构建金字塔的其他层级
        cv::Mat current_level = depth_image.clone();
        
        for (int level = 1; level < depth_pyramid_.max_levels; ++level) {
            cv::Mat next_level;
            int new_width = current_level.cols / 2;
            int new_height = current_level.rows / 2;
            
            DEBUG_VERBOSE("Building level " + std::to_string(level) + " -> " 
                          + std::to_string(new_width) + "x" + std::to_string(new_height));
            
            // 防止尺寸过小
            if (new_width < min_width_pixels_ || new_height < min_height_pixels_) {
                DEBUG_VERBOSE("Level " + std::to_string(level) + " too small, stopping pyramid construction");
                break;
            }
        
        // 使用均值池化进行下采样
        try {
            poolDepthImage(current_level, next_level, new_width, new_height);
            DEBUG_VERBOSE("Level " + std::to_string(level) + " created successfully");
        } catch (const std::exception& e) {
            std::cerr << "[ERROR] Failed to pool depth image for level " << level << ": " << e.what() << std::endl;
            break;
        }
        
        depth_pyramid_.depth_levels.push_back(next_level);
        depth_pyramid_.scale_factors.push_back(1.0 / (1 << level)); // 2^(-level)
        depth_pyramid_.level_sizes.push_back({new_width, new_height});
        
        current_level = next_level;
    }
    
    DEBUG_VERBOSE("Depth pyramid built with " + std::to_string(depth_pyramid_.depth_levels.size()) 
               + " levels successfully!");
    
    pyramid_ready_ = true;
    
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Exception in buildDepthPyramid: " << e.what() << std::endl;
        pyramid_ready_ = false;
    }
}


// void PCSOGMMap::poolDepthImage(const cv::Mat& src, cv::Mat& dst, int dst_width, int dst_height) {
//     dst.create(dst_height, dst_width, CV_32FC1);
    
//     double scale_x = static_cast<double>(src.cols) / dst_width;
//     double scale_y = static_cast<double>(src.rows) / dst_height;
    
//     for (int y = 0; y < dst_height; ++y) {
//         uint16_t* dst_row = dst.ptr<uint16_t>(y);
        
//         for (int x = 0; x < dst_width; ++x) {
//             // 计算源图像中对应的区域
//             int src_x_start = static_cast<int>(x * scale_x);
//             int src_x_end = static_cast<int>((x + 1) * scale_x);
//             int src_y_start = static_cast<int>(y * scale_y);
//             int src_y_end = static_cast<int>((y + 1) * scale_y);
            
//             // 确保边界安全
//             src_x_end = std::min(src_x_end, src.cols);
//             src_y_end = std::min(src_y_end, src.rows);
            
//             // 计算区域内有效深度值的均值
//             double sum = 0.0;
//             int count = 0;
            
//             for (int sy = src_y_start; sy < src_y_end; ++sy) {
//                 // const uint16_t* src_row = src.ptr<uint16_t>(sy);
//                 const float* src_row = src.ptr<float>(sy);
//                 for (int sx = src_x_start; sx < src_x_end; ++sx) {
//                     double depth = static_cast<double>(src_row[sx]);
                    
//                     if (depth > depth_mindist_ && depth < depth_maxdist_) {
//                         // sum += depth_val;
//                         sum += depth;
//                         count++;
//                     }
//                 }
//             }
            
//             if (count > 0) {
//                 double avg_depth = sum / count;
//                 dst.at<float>(y, x) = static_cast<float>(avg_depth);
//             } else {
//                 dst.at<float>(y, x) = -1.0f;  // 无效值标记
//             }
//         }
//     }
// }

// void PCSOGMMap::poolDepthImage(const cv::Mat& src, cv::Mat& dst, int dst_width, int dst_height) {
//     dst.create(dst_height, dst_width, CV_16U);
    
//     double scale_x = static_cast<double>(src.cols) / dst_width;
//     double scale_y = static_cast<double>(src.rows) / dst_height;
    
//     for (int y = 0; y < dst_height; ++y) {
//         uint16_t* dst_row = dst.ptr<uint16_t>(y);
        
//         for (int x = 0; x < dst_width; ++x) {
//             // 计算源图像中对应的区域
//             int src_x_start = static_cast<int>(x * scale_x);
//             int src_x_end = static_cast<int>((x + 1) * scale_x);
//             int src_y_start = static_cast<int>(y * scale_y);
//             int src_y_end = static_cast<int>((y + 1) * scale_y);
            
//             // 确保边界安全
//             src_x_end = std::min(src_x_end, src.cols);
//             src_y_end = std::min(src_y_end, src.rows);
            
//             // 使用最小池化：寻找区域内的最小有效深度值
//             uint16_t min_depth_val = 0;
//             bool found_valid = false;
            
//             for (int sy = src_y_start; sy < src_y_end; ++sy) {
//                 const uint16_t* src_row = src.ptr<uint16_t>(sy);
//                 for (int sx = src_x_start; sx < src_x_end; ++sx) {
//                     uint16_t depth_val = src_row[sx];
//                     double depth = static_cast<double>(depth_val) * inv_depth_scaling_factor_;
                    
//                     // 检查是否为有效深度值
//                     if (depth > depth_mindist_ && depth < depth_maxdist_) {
//                         std::cout << "Depth value" 
//                                   << depth_val << std::endl;
//                         if (!found_valid || depth_val < min_depth_val) {
//                             min_depth_val = depth_val;
//                             found_valid = true;
//                         }
//                     }
//                 }
//             }
            
//             // 如果区域内有有效深度值，使用最小值；否则设为0
//             if (found_valid) {
//                 dst_row[x] = min_depth_val;
//             } else {
//                 dst_row[x] = 0;
//             }
//         }
//     }
// }

void PCSOGMMap::poolDepthImage(const cv::Mat& src, cv::Mat& dst, int dst_width, int dst_height) {
    DEBUG_ALL("poolDepthImage: " + std::to_string(src.cols) + "x" + std::to_string(src.rows) 
              + " -> " + std::to_string(dst_width) + "x" + std::to_string(dst_height));
              
    if (src.empty()) {
        std::cerr << "[ERROR] Source image is empty in poolDepthImage!" << std::endl;
        return;
    }
    
    try {
        // 保持与源图像相同的数据类型 - CV_32FC1
        dst.create(dst_height, dst_width, CV_32FC1);
        DEBUG_VERBOSE("Destination image created successfully");
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Failed to create destination image: " << e.what() << std::endl;
        return;
    }
    
    double scale_x = static_cast<double>(src.cols) / dst_width;
    double scale_y = static_cast<double>(src.rows) / dst_height;
    
    for (int y = 0; y < dst_height; ++y) {
        float* dst_row = dst.ptr<float>(y);
        
        for (int x = 0; x < dst_width; ++x) {
            // 计算源图像中对应的区域
            int src_x_start = static_cast<int>(x * scale_x);
            int src_x_end = static_cast<int>((x + 1) * scale_x);
            int src_y_start = static_cast<int>(y * scale_y);
            int src_y_end = static_cast<int>((y + 1) * scale_y);
            
            // 确保边界安全
            src_x_end = std::min(src_x_end, src.cols);
            src_y_end = std::min(src_y_end, src.rows);
            
            // 使用最小池化：寻找区域内的最小有效深度值
            float min_depth_val = 0.0f;
            bool found_valid = false;
            
            for (int sy = src_y_start; sy < src_y_end; ++sy) {
                const float* src_row = src.ptr<float>(sy);
                for (int sx = src_x_start; sx < src_x_end; ++sx) {
                    float depth_val = src_row[sx];
                    
                    // 检查是否为有效深度值
                    if (depth_val > depth_mindist_ && depth_val < depth_maxdist_) {
                        // std::cout << "Depth value" 
                        //           << depth_val << std::endl;
                        if (!found_valid || depth_val < min_depth_val) {
                            min_depth_val = depth_val;
                            found_valid = true;
                        }
                    }
                }
            }
            
            // 如果区域内有有效深度值，使用最小值；否则设为-1.0f（与原始深度图的无效值标记一致）
            if (found_valid) {
                dst_row[x] = min_depth_val;
            } else {
                dst_row[x] = -1.0f;  // 保持与原始深度图相同的无效值标记
            }
        }
    }
}

int PCSOGMMap::selectPyramidLevel(int projection_area) const {
    // 根据投影面积选择合适的金字塔层级
    for (int level = 0; level < 4; ++level) {
        if (projection_area <= pyramid_area_threshold_[level] || 
            level >= depth_pyramid_.depth_levels.size() - 1) {
            return level;
        }
    }
    return depth_pyramid_.depth_levels.size() - 1;
}

void PCSOGMMap::processDepthImageOnce(const cv::Mat &depth_image) {
    DEBUG_VERBOSE("PCSOGMMap::processDepthImageOnce started - depth_image size: " 
               + std::to_string(depth_image.cols) + "x" + std::to_string(depth_image.rows) 
               + ", type: " + std::to_string(depth_image.type()) 
               + ", channels: " + std::to_string(depth_image.channels()));
    
    // 获取深度图尺寸
    int cols = depth_image.cols;
    int rows = depth_image.rows;
    
    // 安全检查
    if (cols <= 0 || rows <= 0) {
        std::cerr << "[ERROR] Invalid depth image dimensions: " << cols << "x" << rows << std::endl;
        return;
    }
    
    if (depth_image.empty()) {
        std::cerr << "[ERROR] Depth image is empty!" << std::endl;
        return;
    }
    
    // === 步骤1: 创建积分图像的临时数据结构 ===
    DEBUG_VERBOSE("Creating integral images...");
    try {
        depth_integral_.create(rows + 1, cols + 1, CV_64F);
        depth_squared_integral_.create(rows + 1, cols + 1, CV_64F);
        depth_valid_count_.create(rows + 1, cols + 1, CV_32S);
        DEBUG_VERBOSE("Integral images created successfully");
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Failed to create integral images: " << e.what() << std::endl;
        return;
    }
    
    // 初始化第一行和第一列为0
    DEBUG_ALL("Initializing integral image borders...");
    try {
        for(int x = 0; x <= cols; ++x) {
            depth_integral_.at<double>(0, x) = 0.0;
            depth_squared_integral_.at<double>(0, x) = 0.0;
            depth_valid_count_.at<int>(0, x) = 0;
        }
        for(int y = 1; y <= rows; ++y) {
            depth_integral_.at<double>(y, 0) = 0.0;
            depth_squared_integral_.at<double>(y, 0) = 0.0;
            depth_valid_count_.at<int>(y, 0) = 0;
        }
        DEBUG_ALL("Borders initialized successfully");
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Failed to initialize borders: " << e.what() << std::endl;
        return;
    }
    
    // === 步骤2: 构建深度图金字塔 ===
    DEBUG_VERBOSE("Building depth pyramid...");
    try {
        buildDepthPyramid(depth_image);
        DEBUG_VERBOSE("Depth pyramid built successfully");
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Failed to build depth pyramid: " << e.what() << std::endl;
        return;
    }
    
    // === 步骤3: 统一遍历深度图 ===
    DEBUG_VERBOSE("Processing depth image pixels...");
    std::vector<double> row_cumsum(cols + 1, 0.0);
    std::vector<double> row_cumsum_squared(cols + 1, 0.0);
    std::vector<int> row_cumcount(cols + 1, 0);
    
    int processed_pixels = 0;
    int valid_pixels = 0;
    
    try {
        for (int v = 0; v < rows; ++v) {
            // const uint16_t* row_ptr = depth_image.ptr<uint16_t>(v);
            const float * row_ptr = depth_image.ptr<float>(v);
            
            if (row_ptr == nullptr) {
                std::cerr << "[ERROR] Null row pointer at row " << v << std::endl;
                return;
            }
            
            // 重置行累计值
            std::fill(row_cumsum.begin(), row_cumsum.end(), 0.0);
            std::fill(row_cumsum_squared.begin(), row_cumsum_squared.end(), 0.0);
            std::fill(row_cumcount.begin(), row_cumcount.end(), 0);
            
            for (int u = 0; u < cols; ++u) {
                // double depth = static_cast<double>(row_ptr[u]) * inv_depth_scaling_factor_;
                double depth = static_cast<double>(row_ptr[u]);
                processed_pixels++;
                
                // 检查深度值是否异常
                if (std::isnan(depth) || std::isinf(depth)) {
                    std::cerr << "[WARNING] Invalid depth value at (" << u << "," << v << "): " << depth << std::endl;
                    depth = 0.0;
                }
                
                // === 3.1: 更新积分图像 ===
                double curr_sum = 0.0;
                double curr_sum_squared = 0.0;
                int curr_count = 0;
                
                if (depth > depth_mindist_ && depth < depth_maxdist_) {
                    curr_sum = depth;
                    curr_sum_squared = depth * depth;
                    curr_count = 1;
                    valid_pixels++;
                }
                
                // 更新行累计值
                row_cumsum[u + 1] = row_cumsum[u] + curr_sum;
                row_cumsum_squared[u + 1] = row_cumsum_squared[u] + curr_sum_squared;
                row_cumcount[u + 1] = row_cumcount[u] + curr_count;
                
                // 更新积分图像
                depth_integral_.at<double>(v + 1, u + 1) = 
                    depth_integral_.at<double>(v, u + 1) + row_cumsum[u + 1];
                depth_squared_integral_.at<double>(v + 1, u + 1) = 
                    depth_squared_integral_.at<double>(v, u + 1) + row_cumsum_squared[u + 1];
                depth_valid_count_.at<int>(v + 1, u + 1) = 
                    depth_valid_count_.at<int>(v, u + 1) + row_cumcount[u + 1];
                
            }
            
            // 每处理100行输出一次进度
            if ((v + 1) % 100 == 0) {
                DEBUG_ALL("Processed " + std::to_string(v + 1) + "/" + std::to_string(rows) + " rows");
            }
        }
        
        DEBUG_VERBOSE("Pixel processing completed. Total: " + std::to_string(processed_pixels) 
                   + ", Valid: " + std::to_string(valid_pixels) 
                   + " (" + std::to_string(100.0 * valid_pixels / processed_pixels) + "%)");
                  
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Exception during pixel processing: " << e.what() << std::endl;
        return;
    }
    
    // 标记各种预处理完成
    integral_images_ready_ = true;
    pyramid_ready_ = true;
    
    DEBUG_VERBOSE("PCSOGMMap::processDepthImageOnce completed successfully!");
}