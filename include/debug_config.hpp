// 调试级别配置文件
// 可以通过修改这个文件来控制调试输出级别

#ifndef DEBUG_CONFIG_HPP
#define DEBUG_CONFIG_HPP

// 调试级别枚举
enum DebugLevel {
    DEBUG_NONE = 0,      // 无调试输出
    DEBUG_ERROR = 1,     // 只输出错误信息
    DEBUG_WARNING = 2,   // 输出警告和错误信息
    DEBUG_INFO = 3,      // 输出基本信息、警告和错误
    DEBUG_VERBOSE = 4,   // 输出详细调试信息
    DEBUG_ALL = 5        // 输出所有调试信息
};

// 默认调试级别 - 可以修改这里来改变全局调试级别
#ifndef DEFAULT_DEBUG_LEVEL
#define DEFAULT_DEBUG_LEVEL DEBUG_NONE  // 修改这里可以开启/关闭调试
#endif

#endif // DEBUG_CONFIG_HPP
