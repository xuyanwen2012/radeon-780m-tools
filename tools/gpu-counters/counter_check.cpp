// Work of a known size for the hardware counters. check_counters.py knows the answers.
#include <vulkan/vulkan.h>

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(call)                                                    \
    if (VkResult result = (call); result != VK_SUCCESS) {              \
        std::fprintf(stderr, "%s failed: %d\n", #call, int(result));   \
        std::exit(1);                                                  \
    }

const uint32_t VALU[] = {
#include "VALU.inc"
}, LDS[] = {
#include "LDS.inc"
}, READ[] = {
#include "READ.inc"
}, WRITE[] = {
#include "WRITE.inc"
}, CACHED[] = {
#include "CACHED.inc"
};
const struct { const uint32_t* code; size_t size; } SHADERS[] = {
    {VALU, sizeof VALU}, {LDS, sizeof LDS}, {READ, sizeof READ}, {WRITE, sizeof WRITE}, {CACHED, sizeof CACHED}};
constexpr uint32_t WORKGROUPS = 4096;
constexpr VkDeviceSize BYTES = 64 << 20;

int main(int argc, char**) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = argc > 1 ? VK_API_VERSION_1_1 : VK_API_VERSION_1_3;  // test.sh tries the layer with both
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app};
    VkInstance instance;
    CHECK(vkCreateInstance(&instance_info, nullptr, &instance));
    uint32_t one = 1;
    VkPhysicalDevice gpu;
    if (vkEnumeratePhysicalDevices(instance, &one, &gpu) < 0 || !one) return std::puts("no GPU"), 1;

    float priority = 1;
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, &priority};
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT, nullptr, VK_TRUE};
    const char* extension = VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME;
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &features, 0, 1, &queue_info, 0, nullptr, 1,
                                   &extension};
    VkDevice device;
    CHECK(vkCreateDevice(gpu, &device_info, nullptr, &device));
    VkQueue queue;
    vkGetDeviceQueue(device, 0, 0, &queue);

    VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, BYTES,
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VkBuffer buffer;
    CHECK(vkCreateBuffer(device, &buffer_info, nullptr, &buffer));
    VkMemoryRequirements needs;
    vkGetBufferMemoryRequirements(device, buffer, &needs);
    VkPhysicalDeviceMemoryProperties memories;
    vkGetPhysicalDeviceMemoryProperties(gpu, &memories);
    uint32_t type = 0;
    while (!(needs.memoryTypeBits >> type & 1) ||
           !(memories.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
        ++type;
    VkMemoryAllocateInfo memory_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, needs.size, type};
    VkDeviceMemory memory;
    CHECK(vkAllocateMemory(device, &memory_info, nullptr, &memory));
    CHECK(vkBindBufferMemory(device, buffer, memory, 0));

    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &binding};
    VkDescriptorSetLayout set_layout;
    CHECK(vkCreateDescriptorSetLayout(device, &set_info, nullptr, &set_layout));
    VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &set_layout};
    VkPipelineLayout layout;
    CHECK(vkCreatePipelineLayout(device, &layout_info, nullptr, &layout));
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo sets_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &size};
    VkDescriptorPool sets;
    CHECK(vkCreateDescriptorPool(device, &sets_info, nullptr, &sets));
    VkDescriptorSetAllocateInfo set_request{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, sets, 1, &set_layout};
    VkDescriptorSet set;
    CHECK(vkAllocateDescriptorSets(device, &set_request, &set));
    VkDescriptorBufferInfo whole{buffer, 0, BYTES};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1,
                               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &whole};
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

    std::vector<VkPipeline> pipelines;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave64{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 64};
    for (auto [code, bytes] : SHADERS) {
        VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, bytes, code};
        VkShaderModule module;
        CHECK(vkCreateShaderModule(device, &module_info, nullptr, &module));
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &wave64, 0, VK_SHADER_STAGE_COMPUTE_BIT,
                      module, "main"};
        // As in ExecuTorch, beside the value of the constant there are bytes that differ from run to run.
        const uint32_t memory[]{std::random_device{}(), 7};
        const VkSpecializationMapEntry constant{0, sizeof memory[0], sizeof memory[1]};
        const VkSpecializationInfo constants{1, &constant, sizeof memory, memory};
        info.stage.pSpecializationInfo = &constants;
        info.layout = layout;
        CHECK(vkCreateComputePipelines(device, nullptr, 1, &info, nullptr, &pipelines.emplace_back()));
        vkDestroyShaderModule(device, module, nullptr);
    }

    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    VkCommandPool pool;
    CHECK(vkCreateCommandPool(device, &pool_info, nullptr, &pool));
    VkCommandBufferAllocateInfo request{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                        VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer commands;
    CHECK(vkAllocateCommandBuffers(device, &request, &commands));
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(commands, &begin));
    vkCmdFillBuffer(commands, buffer, 0, BYTES, 0);
    vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    for (VkPipeline pipeline : pipelines) {
        VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT,
                              VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
        vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &after, 0, nullptr, 0, nullptr);
        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdDispatch(commands, WORKGROUPS, 1, 1);
    }
    CHECK(vkEndCommandBuffer(commands));
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &commands};
    for (int i = 0; i < 2; ++i) {  // twice, because programs often submit the same commands again
        CHECK(vkQueueSubmit(queue, 1, &submit, nullptr));
        CHECK(vkQueueWaitIdle(queue));
    }

    for (VkPipeline pipeline : pipelines) vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyDescriptorPool(device, sets, nullptr);
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
    vkDestroyBuffer(device, buffer, nullptr);
    vkFreeMemory(device, memory, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    std::puts("done");
}
