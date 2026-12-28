// Creates one compute pipeline and ends: for waits.py, which reads what the driver prints about it. Nothing is executed.
//
//   compile_only FILE.spv LANES BINDINGS CONSTANTS
//     LANES      subgroup size, 0: the driver decides
//     BINDINGS   set.binding.VkDescriptorType.count,...  or -
//     CONSTANTS  id=value,...  or -   (specialization constants, 32 bits each)
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#define CHECK(call)                                                    \
    if (VkResult result = (call); result != VK_SUCCESS) {              \
        std::fprintf(stderr, "%s failed: %d\n", #call, int(result));   \
        std::exit(1);                                                  \
    }

int main(int argc, char** argv) {
    if (argc != 5) return std::fprintf(stderr, "compile_only FILE.spv LANES BINDINGS CONSTANTS\n"), 2;
    std::ifstream file(argv[1], std::ios::binary);
    const std::vector<char> code{std::istreambuf_iterator<char>(file), {}};
    if (code.size() < 20) return std::fprintf(stderr, "cannot read %s\n", argv[1]), 1;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, nullptr, 0, nullptr, 0, VK_API_VERSION_1_3};
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app};
    VkInstance instance;
    CHECK(vkCreateInstance(&instance_info, nullptr, &instance));
    uint32_t count = 1;
    VkPhysicalDevice gpu;
    vkEnumeratePhysicalDevices(instance, &count, &gpu);
    if (!count) return std::fprintf(stderr, "no Vulkan device\n"), 1;

    // Everything that the driver has, but no robust access: programs seldom ask for it, and it changes the machine code.
    const char* wanted[] = {"VK_KHR_cooperative_matrix", "VK_KHR_shader_clock", "VK_EXT_shader_atomic_float",
                            "VK_EXT_shader_atomic_float2", "VK_EXT_shader_image_atomic_int64", "VK_EXT_descriptor_indexing"};
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> known(count);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, known.data());
    std::vector<const char*> extensions;
    for (const char* name : wanted)
        if (std::ranges::any_of(known, [&](const auto& one) { return !std::strcmp(one.extensionName, name); }))
            extensions.push_back(name);
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceShaderClockFeaturesKHR clock{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR, &matrix};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &clock};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};
    vkGetPhysicalDeviceFeatures2(gpu, &features);
    features.features.robustBufferAccess = v13.robustImageAccess = matrix.cooperativeMatrixRobustBufferAccess = VK_FALSE;

    const float priority = 1;
    VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, &priority};
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &features, 0, 1, &queue, 0, nullptr,
                                   uint32_t(extensions.size()), extensions.data()};
    VkDevice device;
    CHECK(vkCreateDevice(gpu, &device_info, nullptr, &device));

    std::map<uint32_t, std::vector<VkDescriptorSetLayoutBinding>> sets;
    for (char* text = argv[3]; *text && *text != '-';) {
        uint32_t set, binding, type, number;
        int length = 0;
        if (std::sscanf(text, "%u.%u.%u.%u%n", &set, &binding, &type, &number, &length) != 4) return 2;
        sets[set].push_back({binding, VkDescriptorType(type), number, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        text += length + (text[length] == ',');
    }
    std::vector<VkDescriptorSetLayout> layouts(sets.empty() ? 0 : sets.rbegin()->first + 1);
    for (uint32_t set = 0; set < layouts.size(); ++set) {
        VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0,
                                             uint32_t(sets[set].size()), sets[set].data()};
        CHECK(vkCreateDescriptorSetLayout(device, &info, nullptr, &layouts[set]));
    }
    VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
    VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                           uint32_t(layouts.size()), layouts.data(), 1, &push};
    VkPipelineLayout layout;
    CHECK(vkCreatePipelineLayout(device, &layout_info, nullptr, &layout));

    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint32_t> values;
    for (char* text = argv[4]; *text && *text != '-';) {
        const uint32_t id = std::strtoul(text, &text, 0);
        if (*text++ != '=') return 2;
        entries.push_back({id, uint32_t(4 * values.size()), 4});
        values.push_back(uint32_t(std::strtoll(text, &text, 0)));
        text += *text == ',';
    }
    VkSpecializationInfo constants{uint32_t(entries.size()), entries.data(), 4 * values.size(), values.data()};
    VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size(),
                                         reinterpret_cast<const uint32_t*>(code.data())};
    VkShaderModule module;
    CHECK(vkCreateShaderModule(device, &module_info, nullptr, &module));
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo lanes{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, uint32_t(std::atoi(argv[2]))};
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, lanes.requiredSubgroupSize ? &lanes : nullptr, 0,
                  VK_SHADER_STAGE_COMPUTE_BIT, module, "main", &constants};
    info.layout = layout;
    VkPipeline pipeline;
    CHECK(vkCreateComputePipelines(device, nullptr, 1, &info, nullptr, &pipeline));
    std::fflush(nullptr);
    std::_Exit(0);
}
