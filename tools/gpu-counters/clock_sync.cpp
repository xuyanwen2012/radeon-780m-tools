// Prints one line: CLOCK_MONOTONIC in ns, the GPU's clock in ticks, ns per tick, and the uncertainty in ns.
// The GPU's clock is the same for all programs, so two of these lines tie every GPU timestamp to the system's time.
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstring>
#include <vector>
#define CHECK(call) if (VkResult r = (call); r != VK_SUCCESS) { fprintf(stderr, "%s: %d\n", #call, r); return 1; }
int main() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "clock_sync", 1, nullptr, 0, VK_API_VERSION_1_2};
    VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr};
    VkInstance instance;
    CHECK(vkCreateInstance(&info, nullptr, &instance));
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> gpus(count);
    vkEnumeratePhysicalDevices(instance, &count, gpus.data());
    for (VkPhysicalDevice gpu : gpus) {
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(gpu, &properties);
        if (!strstr(properties.deviceName, "780M")) continue;
        float priority = 1;
        VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, &priority};
        const char* extension = "VK_EXT_calibrated_timestamps";
        VkDeviceCreateInfo create{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &queue, 0, nullptr, 1, &extension, nullptr};
        VkDevice device;
        CHECK(vkCreateDevice(gpu, &create, nullptr, &device));
        auto get = (PFN_vkGetCalibratedTimestampsEXT)vkGetDeviceProcAddr(device, "vkGetCalibratedTimestampsEXT");
        VkCalibratedTimestampInfoEXT which[2] = {{VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT, nullptr, VK_TIME_DOMAIN_CLOCK_MONOTONIC_EXT},
                                                 {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT, nullptr, VK_TIME_DOMAIN_DEVICE_EXT}};
        uint64_t best[3] = {0, 0, ~0ull};
        for (int i = 0; i < 100; ++i) {
            uint64_t now[2], deviation;
            CHECK(get(device, 2, which, now, &deviation));
            if (deviation < best[2]) best[0] = now[0], best[1] = now[1], best[2] = deviation;
        }
        printf("%lu %lu %f %lu\n", best[0], best[1], properties.limits.timestampPeriod, best[2]);
        return 0;
    }
    fprintf(stderr, "no Radeon 780M\n");
    return 1;
}
