// Runs shaders that time themselves, with nothing else on the GPU. cycles.py writes them and explains the numbers.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>

#define CHECK(call)                                                    \
    if (VkResult result = (call); result != VK_SUCCESS) {              \
        std::fprintf(stderr, "%s failed: %d\n", #call, int(result));   \
        std::exit(1);                                                  \
    }

constexpr VkDeviceSize BYTES = 1 << 20;  // of each of the two buffers: zeros to read, and the times
constexpr int RUNS = 50;
struct Time { uint32_t together, cycles, ticks; };  // as in cycles.py

int main(int argc, char** argv) {  // wave size, number of waves, then files of SPIR-V
    const uint32_t wave_size = std::atoi(argv[1]), waves = std::atoi(argv[2]);
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app};
    VkInstance instance;
    CHECK(vkCreateInstance(&instance_info, nullptr, &instance));
    uint32_t one = 1;
    VkPhysicalDevice gpu;
    if (vkEnumeratePhysicalDevices(instance, &one, &gpu) < 0 || !one) return std::puts("no GPU"), 1;

    float priority = 1;
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, &priority};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrices{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, nullptr, VK_TRUE};
    VkPhysicalDeviceShaderClockFeaturesKHR clocks{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR, &matrices,
                                                  VK_TRUE, VK_TRUE};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &clocks};
    v13.subgroupSizeControl = v13.computeFullSubgroups = v13.maintenance4 = VK_TRUE;
    v13.shaderIntegerDotProduct = v13.shaderZeroInitializeWorkgroupMemory = VK_TRUE;
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
    v12.shaderFloat16 = v12.shaderInt8 = v12.storageBuffer8BitAccess = v12.vulkanMemoryModel = VK_TRUE;
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
    v11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};
    features.features.shaderInt16 = features.features.shaderInt64 = VK_TRUE;
    const char* extensions[]{VK_KHR_SHADER_CLOCK_EXTENSION_NAME, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &features, 0, 1, &queue_info, 0, nullptr, 2,
                                   extensions};
    VkDevice device;
    CHECK(vkCreateDevice(gpu, &device_info, nullptr, &device));
    VkQueue queue;
    vkGetDeviceQueue(device, 0, 0, &queue);

    VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 2 * BYTES,
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
    VkBuffer buffer;
    CHECK(vkCreateBuffer(device, &buffer_info, nullptr, &buffer));
    VkMemoryRequirements needs;
    vkGetBufferMemoryRequirements(device, buffer, &needs);
    VkPhysicalDeviceMemoryProperties memories;
    vkGetPhysicalDeviceMemoryProperties(gpu, &memories);
    constexpr VkMemoryPropertyFlags WANTED = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = 0;
    while (!(needs.memoryTypeBits >> type & 1) || (memories.memoryTypes[type].propertyFlags & WANTED) != WANTED) ++type;
    VkMemoryAllocateInfo memory_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, needs.size, type};
    VkDeviceMemory memory;
    CHECK(vkAllocateMemory(device, &memory_info, nullptr, &memory));
    CHECK(vkBindBufferMemory(device, buffer, memory, 0));
    uint32_t* data;
    CHECK(vkMapMemory(device, memory, 0, 2 * BYTES, 0, reinterpret_cast<void**>(&data)));
    std::fill_n(data, 2 * BYTES / sizeof *data, 0);
    uint32_t* arrived = data + BYTES / sizeof *data;
    const Time* times = reinterpret_cast<Time*>(arrived + 1);

    const VkDescriptorSetLayoutBinding bindings[]{
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, bindings};
    VkDescriptorSetLayout set_layout;
    CHECK(vkCreateDescriptorSetLayout(device, &set_info, nullptr, &set_layout));
    VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &set_layout};
    VkPipelineLayout layout;
    CHECK(vkCreatePipelineLayout(device, &layout_info, nullptr, &layout));
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo sets_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &size};
    VkDescriptorPool sets;
    CHECK(vkCreateDescriptorPool(device, &sets_info, nullptr, &sets));
    VkDescriptorSetAllocateInfo set_request{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, sets, 1, &set_layout};
    VkDescriptorSet set;
    CHECK(vkAllocateDescriptorSets(device, &set_request, &set));
    const VkDescriptorBufferInfo halves[]{{buffer, 0, BYTES}, {buffer, BYTES, BYTES}};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 2,
                               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, halves};
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    VkCommandPool pool;
    CHECK(vkCreateCommandPool(device, &pool_info, nullptr, &pool));
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, wave_size};
    for (int i = 3; i < argc; ++i) {
        std::ifstream file(argv[i], std::ios::binary);
        const std::vector<char> code{std::istreambuf_iterator<char>(file), {}};
        VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size(),
                                             reinterpret_cast<const uint32_t*>(code.data())};
        VkShaderModule module;
        CHECK(vkCreateShaderModule(device, &module_info, nullptr, &module));
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &wave,
                      VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, VK_SHADER_STAGE_COMPUTE_BIT, module,
                      "main"};
        info.layout = layout;
        VkPipeline pipeline;
        CHECK(vkCreateComputePipelines(device, nullptr, 1, &info, nullptr, &pipeline));

        VkCommandBufferAllocateInfo request{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                            VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        VkCommandBuffer commands;
        CHECK(vkAllocateCommandBuffers(device, &request, &commands));
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        CHECK(vkBeginCommandBuffer(commands, &begin));
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdDispatch(commands, waves, 1, 1);
        CHECK(vkEndCommandBuffer(commands));
        std::vector<uint32_t> cycles;
        uint32_t together = waves, ticks = 0;
        for (int run = 0; run < RUNS; ++run) {
            *arrived = 0;
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &commands};
            CHECK(vkQueueSubmit(queue, 1, &submit, nullptr));
            CHECK(vkQueueWaitIdle(queue));
            uint32_t last = 0;
            for (uint32_t i = 0; i < waves; ++i) {
                together = std::min(together, times[i].together);
                last = std::max(last, times[i].cycles);
                ticks = std::max(ticks, times[i].ticks);
            }
            cycles.push_back(last);
        }
        std::ranges::nth_element(cycles, cycles.begin() + RUNS / 2);
        std::printf("%u %u %u\n", cycles[RUNS / 2], together, ticks);
        std::fflush(stdout);
    }
    std::_Exit(0);
}
