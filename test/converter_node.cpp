#include "ros_converter.hpp"

int main(int argc, char** argv) {
    ros::init(argc, argv, "pointcloud_to_depthmap_node");
    ros::NodeHandle nh("~"); // 使用私有节点句柄，方便通过launch文件传递参数

    try {
        PointCloudToDepthMapROS converter_ros(nh);
        ros::spin();
    } catch (const std::exception& e) {
        ROS_ERROR("Exception in pointcloud_to_depthmap_node: %s", e.what());
        return 1;
    }

    return 0;
}