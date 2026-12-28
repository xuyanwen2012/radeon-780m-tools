// How long a load waits for its data. Waves follow a chain in random order through a buffer or an image, for growing
// chains: the time of one load rises each time the chain no longer fits into a cache.
//
//     latency info
//     latency buffer|image|linear FILE LANES XxYxZ TOGETHER WAVES,WAVES,... KIB...
//
// linear     an image with linear tiling, as ExecuTorch makes them when the device can (`latency info` says so); its chain fills
//            x first, then y, then z, so that it is one piece of memory. image: the tiling that the driver chooses.
// XxYxZ      the block that one load is about, in elements of 8 bytes. With as many elements as lanes or more every lane reads its
//            own one, as shaders usually do; else all lanes read the first. A buffer has only X.
// TOGETHER   loads, on blocks side by side along X, that are issued before the wave waits for them: one trip
//
// FILE       X.spv, or X: then X.clock.spv or X.stamps.spv is loaded, whichever fits the way to time, see below
// WAVES      8c means 8 for each compute unit
//
// The time comes from the clock of the shader (VK_KHR_shader_clock). If the driver has none, or with TIMING=stamps in the
// environment, it comes from timestamps around whole dispatches of two lengths: the difference is free of their start.
// There is no clock in GHz then, and the cycles are "nan" unless GHZ=2.8 or so is set. CUS=12 sets the compute units.
//
// GHZ_MAX    in the environment: the highest clock of the GPU in GHz. Needed for the clock of the shader, which starts again
//            from zero after 2^20 cycles.
//
// Prints for every size and number of waves: KiB, waves, cycles for one trip (median, 5th and 95th percentile), ns,
// clock in GHz; GB/s that all waves together got while every one of them was running (0: there was no such moment), and
// the share of a run that this was.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define CHECK(call)                                                    \
    if (const VkResult result = (call); result != VK_SUCCESS) {        \
        std::fprintf(stderr, "%s returned %d\n", #call, int(result)); \
        std::exit(1);                                                  \
    }

constexpr VkDeviceSize BYTES = 64 << 20;                              // the longest chain
constexpr VkDeviceSize L2 = 2 << 20;                                  // read before the clock runs, at most
constexpr uint32_t PARTS = 16, PLACES = 4096;                         // as in latency.comp
constexpr uint32_t RUNS = 5;                                          // that count
constexpr double SETTLE = 0.1;                                        // seconds of work before them
constexpr double LONG = 4e6;                                          // ns that two lengths of a dispatch differ
struct Pair { uint32_t x, y; };
struct Time { uint32_t clock, ticks, start, end; };                   // of one part of the trips of a wave
struct Place { uint32_t x, y, z, unused; };

VkPhysicalDevice gpu;
VkDevice device;

VkDeviceMemory allocate(const VkMemoryRequirements& needs, VkMemoryPropertyFlags wanted) {
    VkPhysicalDeviceMemoryProperties memories;
    vkGetPhysicalDeviceMemoryProperties(gpu, &memories);
    for (uint32_t type = 0; type < memories.memoryTypeCount; ++type) {
        if (!(needs.memoryTypeBits >> type & 1) || (memories.memoryTypes[type].propertyFlags & wanted) != wanted) continue;
        VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, needs.size, type};
        VkDeviceMemory memory;
        CHECK(vkAllocateMemory(device, &info, nullptr, &memory));
        return memory;
    }
    std::fputs("no memory of the wanted kind\n", stderr);
    std::exit(1);
}

VkBuffer make_buffer(VkDeviceSize bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags wanted, void** mapped = nullptr) {
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes, usage};
    VkBuffer buffer;
    CHECK(vkCreateBuffer(device, &info, nullptr, &buffer));
    VkMemoryRequirements needs;
    vkGetBufferMemoryRequirements(device, buffer, &needs);
    const VkDeviceMemory memory = allocate(needs, wanted);
    CHECK(vkBindBufferMemory(device, buffer, memory, 0));
    if (mapped) CHECK(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, mapped));
    return buffer;
}

int main(int argc, char** argv) {
    uint32_t block[3]{16, 1, 1};
    const bool info_only = argc == 2 && !std::strcmp(argv[1], "info");
    if (!info_only && (argc < 8 || std::sscanf(argv[4], "%ux%ux%u", block, block + 1, block + 2) != 3))
        return std::fputs("latency info\nlatency buffer|image|linear FILE LANES XxYxZ TOGETHER WAVES,WAVES,... KIB...\n", stderr), 2;
    const bool linear = !std::strcmp(argv[1], "linear"), image_chain = linear || !std::strcmp(argv[1], "image");
    const uint32_t wave_size = info_only ? 0 : std::atoi(argv[3]), together = info_only ? 1 : std::atoi(argv[5]);
    const uint32_t part = 256 / std::max(1u, together);
    const uint32_t elements = block[0] * block[1] * block[2], own = elements >= wave_size;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app};
    VkInstance instance;
    CHECK(vkCreateInstance(&instance_info, nullptr, &instance));
    uint32_t one = 1;
    if (vkEnumeratePhysicalDevices(instance, &one, &gpu) < 0 || !one) return std::fputs("no GPU\n", stderr), 1;
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(gpu, &properties);
    if (properties.apiVersion < VK_API_VERSION_1_3) return std::fputs("the driver must support Vulkan 1.3\n", stderr), 1;

    // What does this driver offer?
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> extensions(count);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, extensions.data());
    const auto has = [&](const char* name) {
        return std::any_of(extensions.begin(), extensions.end(),
                           [&](const VkExtensionProperties& one) { return !std::strcmp(one.extensionName, name); });
    };
    VkPhysicalDeviceShaderClockFeaturesKHR clock_offer{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    VkPhysicalDeviceVulkan12Features v12_offer{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                               has(VK_KHR_SHADER_CLOCK_EXTENSION_NAME) ? &clock_offer : nullptr};
    VkPhysicalDeviceVulkan13Features v13_offer{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &v12_offer};
    VkPhysicalDeviceFeatures2 offer{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v13_offer};
    vkGetPhysicalDeviceFeatures2(gpu, &offer);
    if (!v12_offer.shaderFloat16) return std::fputs("the driver must support shaderFloat16\n", stderr), 1;

    VkPhysicalDeviceShaderCorePropertiesAMD amd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD};
    VkPhysicalDeviceShaderCoreBuiltinsPropertiesARM arm{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_BUILTINS_PROPERTIES_ARM};
    VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    if (has(VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME)) p13.pNext = &amd;
    if (has(VK_ARM_SHADER_CORE_BUILTINS_EXTENSION_NAME)) arm.pNext = p13.pNext, p13.pNext = &arm;
    VkPhysicalDeviceVulkan11Properties p11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES, &p13};
    VkPhysicalDeviceProperties2 more{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p11};
    vkGetPhysicalDeviceProperties2(gpu, &more);

    const char *timing = std::getenv("TIMING"), *units_set = std::getenv("CUS"), *ghz_set = std::getenv("GHZ");
    const char* ghz_most = std::getenv("GHZ_MAX");
    const double ghz_max = ghz_most ? std::atof(ghz_most) : 0;
    const double ghz_known = ghz_set ? std::atof(ghz_set) : NAN;
    const bool clocked = clock_offer.shaderSubgroupClock && clock_offer.shaderDeviceClock &&
                         !(timing && !std::strcmp(timing, "stamps"));
    const bool fixable = v13_offer.subgroupSizeControl && v13_offer.computeFullSubgroups &&
                         (p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
    const bool fixed = fixable && wave_size >= p13.minSubgroupSize && wave_size <= p13.maxSubgroupSize;
    uint32_t units = amd.shaderEngineCount * amd.shaderArraysPerEngineCount * amd.computeUnitsPerShaderArray;
    const char* units_from = "from the driver";
    if (!units) units = arm.shaderCoreCount;
    if (!units) units = 8, units_from = "assumed, the driver does not say; set CUS=N";
    if (units_set) units = std::max(1, std::atoi(units_set)), units_from = "from CUS";
    const double period = properties.limits.timestampPeriod;

    uint32_t families = 0, family = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &families, nullptr);
    std::vector<VkQueueFamilyProperties> queues(families);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &families, queues.data());
    while (family < families && !(queues[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
    if (family == families) return std::fputs("no queue for compute\n", stderr), 1;
    const uint32_t stamp_bits = queues[family].timestampValidBits;
    if (!clocked && !stamp_bits) return std::fputs("neither a shader clock nor timestamps\n", stderr), 1;

    if (clocked && !info_only && !(ghz_max > 0)) return std::fputs("set GHZ_MAX, or TIMING=stamps\n", stderr), 2;
    if (info_only) {
        const uint32_t v = properties.driverVersion, api = properties.apiVersion;
        std::fprintf(stderr, "device       %s\ndriver       %u.%u.%u (0x%x), Vulkan %u.%u.%u\n", properties.deviceName,
                     VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v), v, VK_API_VERSION_MAJOR(api),
                     VK_API_VERSION_MINOR(api), VK_API_VERSION_PATCH(api));
        std::fprintf(stderr, "subgroups    %u lanes if the driver chooses; %s\n", p11.subgroupSize,
                     fixable ? "can be fixed" : "cannot be fixed");
        if (fixable) std::fprintf(stderr, "             at %u to %u lanes\n", p13.minSubgroupSize, p13.maxSubgroupSize);
        std::fprintf(stderr, "             a work group has as many lanes as asked for, in one subgroup only if that can be fixed\n");
        std::fprintf(stderr, "compute units %u, %s\ntimestamps   %u bits, one tick is %g ns\n", units, units_from, stamp_bits, period);
        VkImageFormatProperties limit;  // the question that ExecuTorch asks
        const bool can = vkGetPhysicalDeviceImageFormatProperties(
                             gpu, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_TYPE_3D, VK_IMAGE_TILING_LINEAR,
                             VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, 0, &limit) == VK_SUCCESS;
        std::fprintf(stderr, "3D images    ExecuTorch makes them %s\n", can ? "linear" : "with the tiling of the driver");
        std::fprintf(stderr, "timing       %s\n", clocked ? "clock of the shader" : "timestamps around whole dispatches");
        if (!clocked) std::fprintf(stderr, "             cycles %s\n", ghz_set ? "from GHZ" : "are nan, because GHZ is not set");
        return 0;
    }
    std::vector<uint32_t> wave_counts;
    for (const char* next = argv[6]; next; next = std::strchr(next, ',') ? std::strchr(next, ',') + 1 : nullptr) {
        char* end;
        const uint32_t number = std::strtoul(next, &end, 10);
        wave_counts.push_back(*end == 'c' ? number * units : number);
    }
    const uint32_t most_waves = *std::max_element(wave_counts.begin(), wave_counts.end());
    if (!wave_size || most_waves > PLACES || !part || part % 16) return std::fputs("too many waves or loads\n", stderr), 2;
    if (!fixed)
        std::fprintf(stderr, "%u lanes are a work group, not one subgroup: the driver cannot fix that size\n", wave_size);

    float priority = 1;
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, family, 1, &priority};
    VkPhysicalDeviceShaderClockFeaturesKHR clocks{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR, nullptr,
                                                  VK_TRUE, VK_TRUE};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, clocked ? &clocks : nullptr};
    v12.shaderFloat16 = VK_TRUE;
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &v12};
    v13.subgroupSizeControl = v13.computeFullSubgroups = fixed;
    v13.maintenance4 = v13.synchronization2 = VK_TRUE;
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v13};
    const char* extension = VK_KHR_SHADER_CLOCK_EXTENSION_NAME;
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &features, 0, 1, &queue_info, 0, nullptr, clocked,
                                   &extension};
    CHECK(vkCreateDevice(gpu, &device_info, nullptr, &device));
    VkQueue queue;
    vkGetDeviceQueue(device, family, 0, &queue);

    constexpr VkMemoryPropertyFlags VISIBLE = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    Pair* words;      // the chain as the CPU writes it
    Place* places;    // where the waves are, and behind it the times
    const VkDeviceSize out_bytes = PLACES * sizeof(Place) + VkDeviceSize(most_waves) * PARTS * sizeof(Time);
    const VkBuffer staging =
        make_buffer(BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VISIBLE, reinterpret_cast<void**>(&words));
    const VkBuffer out_buffer =
        make_buffer(out_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VISIBLE, reinterpret_cast<void**>(&places));
    const Time* times = reinterpret_cast<const Time*>(places + PLACES);
    const VkBuffer chain = make_buffer(BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkImageCreateInfo image_info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image_info.imageType = VK_IMAGE_TYPE_3D;
    image_info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    image_info.extent = {256, 256, BYTES / 8 / 256 / 256};
    image_info.mipLevels = image_info.arrayLayers = 1;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = linear ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImageFormatProperties limit;
    if (linear && vkGetPhysicalDeviceImageFormatProperties(gpu, image_info.format, image_info.imageType, image_info.tiling,
                                                           image_info.usage, 0, &limit) != VK_SUCCESS)
        return std::fputs("this device has no linear 3D images\n", stderr), 3;
    VkImage image;
    CHECK(vkCreateImage(device, &image_info, nullptr, &image));
    VkMemoryRequirements needs;
    vkGetImageMemoryRequirements(device, image, &needs);
    CHECK(vkBindImageMemory(device, image, allocate(needs, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), 0));
    VkImageViewCreateInfo view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, image, VK_IMAGE_VIEW_TYPE_3D,
                                    image_info.format, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkImageView view;
    CHECK(vkCreateImageView(device, &view_info, nullptr, &view));

    const VkDescriptorSetLayoutBinding bindings[]{
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, bindings};
    VkDescriptorSetLayout set_layout;
    CHECK(vkCreateDescriptorSetLayout(device, &set_info, nullptr, &set_layout));
    const VkPushConstantRange constants{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Pair)};
    VkPipelineLayoutCreateInfo layout_info{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &set_layout, 1, &constants};
    VkPipelineLayout layout;
    CHECK(vkCreatePipelineLayout(device, &layout_info, nullptr, &layout));
    const VkDescriptorPoolSize sizes[]{{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1}};
    VkDescriptorPoolCreateInfo sets_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 2, sizes};
    VkDescriptorPool sets;
    CHECK(vkCreateDescriptorPool(device, &sets_info, nullptr, &sets));
    VkDescriptorSetAllocateInfo set_request{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, sets, 1, &set_layout};
    VkDescriptorSet set;
    CHECK(vkAllocateDescriptorSets(device, &set_request, &set));
    const VkDescriptorBufferInfo buffers[]{{chain, 0, VK_WHOLE_SIZE}, {out_buffer, 0, VK_WHOLE_SIZE}};
    const VkDescriptorImageInfo picture{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkWriteDescriptorSet writes[]{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, buffers},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 2, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &picture}};
    vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);

    std::string name = argv[2];
    if (!name.ends_with(".spv")) name += clocked ? ".clock.spv" : ".stamps.spv";
    std::ifstream file(name, std::ios::binary);
    const std::vector<char> code{std::istreambuf_iterator<char>(file), {}};
    if (code.empty()) return std::fprintf(stderr, "cannot read %s\n", name.c_str()), 2;
    VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size(),
                                         reinterpret_cast<const uint32_t*>(code.data())};
    VkShaderModule module;
    CHECK(vkCreateShaderModule(device, &module_info, nullptr, &module));
    const uint32_t chosen[]{wave_size, together, block[0], block[1], block[2]};
    const VkSpecializationMapEntry entries[]{{0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}, {4, 16, 4}};
    const VkSpecializationInfo choice{5, entries, sizeof chosen, chosen};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, wave_size};
    VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    const VkPipelineShaderStageCreateFlags full = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    pipeline_info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, fixed ? &wave : nullptr, fixed ? full : 0,
                           VK_SHADER_STAGE_COMPUTE_BIT, module, "main", &choice};
    pipeline_info.layout = layout;
    VkPipeline pipeline;
    CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline));

    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                      VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, family};
    VkCommandPool pool;
    CHECK(vkCreateCommandPool(device, &pool_info, nullptr, &pool));
    VkCommandBufferAllocateInfo commands_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                              VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer commands;
    CHECK(vkAllocateCommandBuffers(device, &commands_info, &commands));
    const auto record = [&](auto&& content) {
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        CHECK(vkBeginCommandBuffer(commands, &begin));
        content();
        CHECK(vkEndCommandBuffer(commands));
    };
    const auto submit = [&] {
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &commands};
        CHECK(vkQueueSubmit(queue, 1, &info, VK_NULL_HANDLE));
        CHECK(vkQueueWaitIdle(queue));
    };
    VkQueryPoolCreateInfo stamps_info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 2};
    VkQueryPool stamps;
    CHECK(vkCreateQueryPool(device, &stamps_info, nullptr, &stamps));
    const auto barrier = [&](VkPipelineStageFlags2 from, VkAccessFlags2 written, VkPipelineStageFlags2 to, VkAccessFlags2 read,
                             VkImageLayout before, VkImageLayout after) {
        VkMemoryBarrier2 all{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, from, written, to, read};
        VkImageMemoryBarrier2 one_image{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr, from, written, to, read, before,
                                        after, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, image,
                                        view_info.subresourceRange};
        VkDependencyInfo info{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &all, 0, nullptr, 1, &one_image};
        vkCmdPipelineBarrier2(commands, &info);
    };

    std::mt19937 random(1);
    double settle = 1;  // the first time longer: the clock has to come up
    const uint32_t limits[]{image_chain ? image_info.extent.width : uint32_t(BYTES / 8),
                            image_chain ? image_info.extent.height : 1, image_chain ? image_info.extent.depth : 1};
    for (int argument = 7; argument < argc; ++argument) {
        const uint32_t kib = std::atoi(argv[argument]), nodes = kib * 128 / (elements * together);
        // The nodes of the chain fill a box, as nearly a cube as the limits allow; if linear, x before y before z.
        uint32_t box[]{block[0] * together, block[1], block[2]};
        const uint32_t node[]{box[0], box[1], box[2]};
        const auto grow = [&](uint32_t factor) {
            uint32_t* best = nullptr;
            for (uint32_t axis = 0; axis < 3; ++axis)
                if (box[axis] * factor <= limits[axis] && (!best || (!linear && box[axis] < *best))) best = &box[axis];
            if (best) *best *= factor;
            return best != nullptr;
        };
        bool fits = nodes > 1 && kib * 128 % (elements * together) == 0;
        uint32_t twos = 0;
        while (fits && (nodes >> twos) % 2 == 0) ++twos;
        fits = fits && grow(nodes >> twos);
        while (fits && twos--) fits = grow(2);
        if (!fits) {
            std::fprintf(stderr, "left out: %u KiB cannot be filled with such blocks\n", kib);
            continue;
        }
        const auto corner = [&](uint32_t i) {
            const uint32_t across = box[0] / node[0], down = box[1] / node[1];
            return Place{i % across * node[0], i / across % down * node[1], i / across / down * node[2], 0};
        };
        // A random cycle through all nodes: order[0] -> order[1] -> ... -> order[0]
        std::vector<uint32_t> order(nodes);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), random);
        for (uint32_t i = 0; i < nodes; ++i) {
            const Place here = corner(order[i]), next = corner(order[(i + 1) % nodes]);
            for (uint32_t z = 0; z < node[2]; ++z)
                for (uint32_t y = 0; y < node[1]; ++y)
                    for (uint32_t x = 0; x < node[0]; ++x) {
                        const uint32_t to_x = next.x + x % block[0], to_y = next.y + y, to_z = next.z + z;
                        words[((here.z + z) * box[1] + here.y + y) * box[0] + here.x + x] =
                            image_chain ? Pair{0x40004000 | to_y << 16 | to_x, 0x40004000 | to_z} : Pair{to_x, to_x};
                    }
        }

        record([&] {
            barrier(0, 0, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            if (image_chain) {
                VkBufferImageCopy region{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {}, {box[0], box[1], box[2]}};
                vkCmdCopyBufferToImage(commands, staging, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            } else {
                VkBufferCopy region{0, 0, VkDeviceSize(kib) << 10};
                vkCmdCopyBuffer(commands, staging, chain, 1, &region);
            }
            barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        });
        submit();
        const uint32_t to_fill_l2 = std::min<uint32_t>(nodes, L2 / 8 / (elements * together));
        const Pair run{(std::max(to_fill_l2, 512 / together) + 15) / 16 * 16, own};

        for (const uint32_t waves : wave_counts) {
            for (uint32_t i = 0; i < waves; ++i) places[i] = corner(order[uint64_t(i) * nodes / waves]);
            uint64_t walked = 0;  // trips of every wave
            const auto prepare = [&](uint32_t warm) {
                record([&] {
                    const Pair push{warm, own};
                    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                    vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
                    vkCmdPushConstants(commands, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
                    if (!clocked) vkCmdResetQueryPool(commands, stamps, 0, 2);
                    if (!clocked) vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, stamps, 0);
                    vkCmdDispatch(commands, waves, 1, 1);
                    if (!clocked) vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, stamps, 1);
                });
                return 1 + warm + PARTS * part;  // trips
            };
            const auto check = [&] {  // did every wave take every trip?
                for (uint64_t i = 0; i < waves; ++i) {
                    const Place end = corner(order[(i * nodes / waves + walked) % nodes]);
                    if (places[i].x == end.x && places[i].y == end.y && places[i].z == end.z) continue;
                    std::fprintf(stderr, "%u KiB: wave %u is at the wrong place\n", kib, uint32_t(i));
                    std::exit(1);
                }
            };
            const uint32_t trips = prepare(run.x);
            const auto go = [&](uint32_t steps) { submit(), walked += steps; };
            go(trips);
            check();

            using Clock = std::chrono::steady_clock;
            for (const auto begin = Clock::now(); std::chrono::duration<double>(Clock::now() - begin).count() < settle;)
                go(trips);
            settle = SETTLE;
            std::vector<double> cycles, ns, ghz, rate, share;
            if (!clocked) {
                const auto took = [&](uint32_t warm) {
                    const uint32_t steps = prepare(warm);
                    go(steps);
                    uint64_t stamp[2];
                    CHECK(vkGetQueryPoolResults(device, stamps, 0, 2, sizeof stamp, stamp, 8,
                                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                    const uint64_t mask = stamp_bits < 64 ? (uint64_t(1) << stamp_bits) - 1 : ~uint64_t(0);
                    return ((stamp[1] - stamp[0]) & mask) * period;
                };
                const double a_trip = std::max(1.0, took(run.x) / trips);
                const uint32_t extra = uint32_t(std::clamp(LONG / a_trip, 64.0, 4e6) + 15) / 16 * 16;
                for (uint32_t i = 0; i < RUNS; ++i) {
                    const double less = took(run.x), one_trip = (took(run.x + extra) - less) / extra;
                    ns.push_back(one_trip), ghz.push_back(ghz_known), cycles.push_back(one_trip * ghz_known);
                    rate.push_back(waves * together * 8.0 * (own ? wave_size : 1) / one_trip), share.push_back(NAN);
                }
            }
            for (uint32_t i = 0; clocked && i < RUNS; ++i) {
                go(trips);
                for (uint32_t j = 0; j < waves * PARTS; ++j) {
                    const auto [clock, ticks, start, end] = times[j];
                    const double time = ticks * period;
                    // The clock starts again from zero after 2^20 cycles, 0.37 ms at 2.8 GHz, and it is never faster than GHZ_MAX.
                    const double all = clock + std::floor(std::max(0.0, time * ghz_max - clock) / (1 << 20)) * (1 << 20);
                    cycles.push_back(all / part);
                    ns.push_back(time / part);
                    ghz.push_back(all / time);
                }
                // From the moment when the last wave has started to the moment when the first one is done
                int32_t from = INT32_MIN, to = INT32_MAX, first = INT32_MAX, last = INT32_MIN;
                const auto since = [&](uint32_t ticks) { return int32_t(ticks - times[0].start); };
                for (uint32_t j = 0; j < waves * PARTS; j += PARTS) {
                    from = std::max(from, since(times[j].start)), first = std::min(first, since(times[j].start));
                    to = std::min(to, since(times[j + PARTS - 1].end)), last = std::max(last, since(times[j + PARTS - 1].end));
                }
                double trips = 0;
                for (uint32_t j = 0; j < waves * PARTS && from < to; ++j) {
                    const int32_t start = since(times[j].start), end = since(times[j].end);
                    trips += part * std::max(0.0, double(std::min(end, to) - std::max(start, from))) / std::max(1, end - start);
                }
                const double bytes = trips * together * 8 * (own ? wave_size : 1);
                rate.push_back(from < to ? bytes / ((to - from) * period) : 0);
                share.push_back(from < to ? double(to - from) / (last - first) : 0);
            }
            check();
            const auto at = [](std::vector<double>& values, double share) {
                std::sort(values.begin(), values.end());
                return values[size_t(share * (values.size() - 1))];
            };
            std::printf("%u %u %.1f %.1f %.1f %.1f %.2f %.1f %.2f\n", kib, waves, at(cycles, .5), at(cycles, .05), at(cycles, .95),
                        at(ns, .5), at(ghz, .5), at(rate, .5), at(share, .5));
            std::fflush(stdout);
        }
    }
}
