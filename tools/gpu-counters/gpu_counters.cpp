// A Vulkan layer that puts a hardware counter query around every dispatch of a program
// and writes the results to a CSV file.
//
// capture.py --counters sets it up, see docs/profiling.md in the repository radeon-780m:
//   GPU_COUNTERS_OUT     the CSV file to write
//   GPU_COUNTERS_GROUP   which counters, from 1: the hardware cannot count all of them at once
//   GPU_COUNTERS_CLOCKS  the file in which the kernel names the state of the GPU's clocks
//   GPU_COUNTERS_SHADERS a folder with .spv files, to name the shaders; without it they are hashes
//
// With GPU_COUNTERS_STATISTICS=FILE it counts nothing, needs no clocks, and writes to that CSV file what the
// driver's compiler says about every compute pipeline: registers, shared memory, waves per SIMD (see shader_stats.py).
//
// GPU_COUNTERS_CODE=FILE writes the same table while it counts. It holds the checksum of the machine code, so the run
// that was counted says itself which code it ran.
//
// Counting needs a GPU whose clocks somebody holds, because a sleeping GPU loses its counters.
// This layer never changes the clocks. Without held clocks it stops the program. That is also
// why it leaves out vkAcquireProfilingLockKHR, which only changes the clocks in RADV.

#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t QUERIES = 128;  // per pool; a command buffer gets as many pools as it needs

#define DEVICE_FUNCTIONS(F)                                                                            \
    F(DestroyDevice) F(CreateShaderModule) F(CreateComputePipelines)                                    \
    F(CreateCommandPool) F(DestroyCommandPool) F(AllocateCommandBuffers) F(FreeCommandBuffers)         \
    F(BeginCommandBuffer) F(CmdBindPipeline) F(CmdDispatch) F(CmdDispatchBase) F(CmdDispatchIndirect)  \
    F(QueueSubmit) F(QueueSubmit2) F(QueueWaitIdle)                                                    \
    F(CreateQueryPool) F(DestroyQueryPool) F(ResetQueryPool) F(GetQueryPoolResults)                    \
    F(CmdBeginQuery) F(CmdEndQuery)                                                                    \
    F(GetPipelineExecutablePropertiesKHR) F(GetPipelineExecutableStatisticsKHR)

struct Dispatch {
    std::string shader;
    uint32_t x, y, z;  // workgroups, 0 when the GPU decides
};

struct Commands {  // a command buffer
    VkCommandPool pool;
    bool countable;
    std::string shader;
    std::vector<VkQueryPool> queries;
    std::vector<Dispatch> dispatches;  // number i uses query i % QUERIES of queries[i / QUERIES]
};

struct Device {
    VkDevice handle;
    PFN_vkGetDeviceProcAddr next;
#define F(name) PFN_vk##name name;
    DEVICE_FUNCTIONS(F)
#undef F
    std::vector<uint32_t> counters;  // of the chosen group
    std::string columns;             // their names, each after a comma
    std::vector<VkPerformanceCounterStorageKHR> storage;
    uint32_t family;  // the queue family that can count
    std::unordered_map<VkCommandPool, uint32_t> pools;  // to their queue family
    std::unordered_map<VkCommandBuffer, Commands> commands;
    std::unordered_map<VkShaderModule, std::string> modules;
    std::unordered_map<VkPipeline, std::string> shaders;
};

struct Instance {
    VkInstance handle;
    PFN_vkGetInstanceProcAddr next;
};

std::mutex mutex;  // for all of these
std::unordered_map<void*, Instance> instances;
std::unordered_map<void*, std::unique_ptr<Device>> devices;
std::ofstream csv, code;  // the counts, and what the compiler says about the pipelines
uint64_t submissions = 0, uncounted = 0;
const char* const statistics = std::getenv("GPU_COUNTERS_STATISTICS");
const char* const code_path = statistics ? statistics : std::getenv("GPU_COUNTERS_CODE");

// The loader gives a device, its queues and its command buffers the same first word.
void* key(const void* handle) { return *static_cast<void* const*>(handle); }

Device& device_of(const void* handle) {
    std::lock_guard guard(mutex);
    return *devices.at(key(handle));
}

void say(const std::string& text) { std::fprintf(stderr, "gpu-counters: %s\n", text.c_str()); }

uint64_t hash(const void* data, size_t size) {  // FNV-1a
    uint64_t value = 0xcbf29ce484222325;
    for (auto byte : std::string_view(static_cast<const char*>(data), size))
        value = (value ^ static_cast<unsigned char>(byte)) * 0x100000001b3;
    return value;
}

std::string name_of(const void* code, size_t size) {
    static const auto names = [] {
        std::unordered_map<uint64_t, std::string> found;
        if (const char* folder = std::getenv("GPU_COUNTERS_SHADERS"))
            for (const auto& file : std::filesystem::recursive_directory_iterator(folder))
                if (file.path().extension() == ".spv") {
                    std::ifstream stream(file.path(), std::ios::binary);
                    const std::string text{std::istreambuf_iterator<char>(stream), {}};
                    const std::string name = file.path().stem();
                    auto [known, fresh] = found.try_emplace(hash(text.data(), text.size()), name);
                    if (!fresh) known->second = std::min(known->second, name);  // equal files: always the same name
                }
        return found;
    }();
    const uint64_t value = hash(code, size);
    auto known = names.find(value);
    return known == names.end() ? std::format("{:016x}", value) : known->second;
}

// "1=64 2=1". Only the values, because between them the memory of the program may hold anything.
std::string constants_of(const VkSpecializationInfo* info) {
    std::string text;
    for (uint32_t i = 0; info && i < info->mapEntryCount; ++i) {
        const VkSpecializationMapEntry& entry = info->pMapEntries[i];
        uint64_t value = 0;
        std::memcpy(&value, static_cast<const char*>(info->pData) + entry.offset, std::min(entry.size, sizeof value));
        text += std::format("{}{}={}", i ? " " : "", entry.constantID, value);
    }
    return text;
}

template <typename T>
T* find(const void* chain, VkStructureType type) {
    for (auto* item = static_cast<const VkBaseInStructure*>(chain); item; item = item->pNext)
        if (item->sType == type) return reinterpret_cast<T*>(const_cast<VkBaseInStructure*>(item));
    return nullptr;
}

template <typename T, typename Info>
T* find_link(const Info* info, VkStructureType type) {
    for (auto* item = static_cast<const T*>(info->pNext); item; item = static_cast<const T*>(item->pNext))
        if (item->sType == type && item->function == VK_LAYER_LINK_INFO) return const_cast<T*>(item);
    return nullptr;
}

// A program for an older Vulkan version gets the newer functions only by the names of their extensions.
template <typename Function>
void get(Function& function, PFN_vkGetDeviceProcAddr next, VkDevice device, const std::string& name) {
    for (const char* suffix : {"", "KHR", "EXT"})
        if ((function = reinterpret_cast<Function>(next(device, (name + suffix).c_str())))) return;
}

// ---- choosing the counters

struct Gpu {
    VkPhysicalDevice handle;
    const Instance& instance;

    template <typename Function>
    Function get(const char* name) const {
        return reinterpret_cast<Function>(instance.next(instance.handle, name));
    }
};
#define GET(gpu, name) (gpu).get<PFN_vk##name>("vk" #name)

bool can_count(const Gpu& gpu) {
    uint32_t count = 0;
    GET(gpu, EnumerateDeviceExtensionProperties)(gpu.handle, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> all(count);
    GET(gpu, EnumerateDeviceExtensionProperties)(gpu.handle, nullptr, &count, all.data());
    return std::ranges::any_of(all, [](auto& extension) {
        return std::string_view(extension.extensionName) == VK_KHR_PERFORMANCE_QUERY_EXTENSION_NAME;
    });
}

bool clocks_are_held() {
    const char* path = std::getenv("GPU_COUNTERS_CLOCKS");
    std::string state;
    if (path) std::ifstream(path) >> state;
    return state.starts_with("profile_");  // else "auto" or "manual"
}

uint32_t passes(const Gpu& gpu, uint32_t family, const std::vector<uint32_t>& counters) {
    VkQueryPoolPerformanceCreateInfoKHR info{VK_STRUCTURE_TYPE_QUERY_POOL_PERFORMANCE_CREATE_INFO_KHR, nullptr, family,
                                             static_cast<uint32_t>(counters.size()), counters.data()};
    uint32_t number = 0;
    GET(gpu, GetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR)(gpu.handle, &info, &number);
    return number;
}

// Sort all counters into as few groups as fit into the hardware together, and take one group.
bool choose(Device& device, const Gpu& gpu) {
    auto enumerate = GET(gpu, EnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR);
    uint32_t count = 0;
    enumerate(gpu.handle, device.family, &count, nullptr, nullptr);
    std::vector<VkPerformanceCounterKHR> all(count, {VK_STRUCTURE_TYPE_PERFORMANCE_COUNTER_KHR});
    std::vector<VkPerformanceCounterDescriptionKHR> names(count, {VK_STRUCTURE_TYPE_PERFORMANCE_COUNTER_DESCRIPTION_KHR});
    enumerate(gpu.handle, device.family, &count, all.data(), names.data());

    std::vector<std::vector<uint32_t>> groups;
    for (uint32_t counter = 0; counter < count; ++counter) {
        auto fits = [&](std::vector<uint32_t> group) {
            group.push_back(counter);
            return passes(gpu, device.family, group) == 1;
        };
        auto group = std::ranges::find_if(groups, fits);
        if (group == groups.end()) group = groups.insert(groups.end(), std::vector<uint32_t>{});
        group->push_back(counter);
    }

    const char* wanted = std::getenv("GPU_COUNTERS_GROUP");
    size_t number = wanted ? std::strtoul(wanted, nullptr, 10) : 1;
    if (number < 1 || number > groups.size()) {
        say(std::format("there is no group {}, this GPU has {}", number, groups.size()));
        return false;
    }
    device.counters = groups[number - 1];
    for (uint32_t counter : device.counters) {
        device.storage.push_back(all[counter].storage);
        device.columns += std::string(",") + names[counter].name;
        if (all[counter].unit == VK_PERFORMANCE_COUNTER_UNIT_PERCENTAGE_KHR) device.columns += " (%)";
        if (all[counter].unit == VK_PERFORMANCE_COUNTER_UNIT_BYTES_KHR) device.columns += " (bytes)";
    }
    say(std::format("group {} of {}: {}", number, groups.size(), device.columns.substr(1)));
    return true;
}

// ---- reading them

double number(const VkPerformanceCounterResultKHR& result, VkPerformanceCounterStorageKHR storage) {
    switch (storage) {
        case VK_PERFORMANCE_COUNTER_STORAGE_INT32_KHR: return result.int32;
        case VK_PERFORMANCE_COUNTER_STORAGE_INT64_KHR: return static_cast<double>(result.int64);
        case VK_PERFORMANCE_COUNTER_STORAGE_UINT32_KHR: return result.uint32;
        case VK_PERFORMANCE_COUNTER_STORAGE_UINT64_KHR: return static_cast<double>(result.uint64);
        case VK_PERFORMANCE_COUNTER_STORAGE_FLOAT32_KHR: return result.float32;
        default: return result.float64;
    }
}

// Wait for the submitted work, then write a line per dispatch.
VkResult read(Device& device, VkQueue queue, const std::vector<VkCommandBuffer>& submitted) {
    std::unique_lock guard(mutex);
    if (std::ranges::none_of(submitted, [&](auto handle) { return !device.commands.at(handle).dispatches.empty(); }))
        return VK_SUCCESS;
    guard.unlock();
    if (VkResult result = device.QueueWaitIdle(queue); result != VK_SUCCESS) return result;
    guard.lock();
    ++submissions;
    size_t line = 0;
    std::vector<VkPerformanceCounterResultKHR> results(device.counters.size());
    const size_t size = results.size() * sizeof(results[0]);
    for (VkCommandBuffer handle : submitted) {
        Commands& commands = device.commands.at(handle);
        for (size_t i = 0; i < commands.dispatches.size(); ++i) {
            VkQueryPool pool = commands.queries[i / QUERIES];
            const uint32_t query = i % QUERIES;
            VkResult result = device.GetQueryPoolResults(device.handle, pool, query, 1, size, results.data(), size, 0);
            if (result != VK_SUCCESS) {
                say(std::format("submission {} has no result for dispatch {}", submissions, line + 1));
                return VK_ERROR_DEVICE_LOST;
            }
            device.ResetQueryPool(device.handle, pool, query, 1);  // a program may submit the same commands again
            const Dispatch& dispatch = commands.dispatches[i];
            csv << std::format("{},{},{},{},{},{}", submissions, ++line, dispatch.shader, dispatch.x, dispatch.y,
                               dispatch.z);
            for (size_t j = 0; j < results.size(); ++j) {
                const double value = number(results[j], device.storage[j]);
                csv << (std::isnan(value) ? ",nan" : std::format(",{}", value));  // 0 of 0 has no ratio
            }
            csv << '\n';
        }
    }
    csv.flush();
    return csv ? VK_SUCCESS : VK_ERROR_DEVICE_LOST;
}

// ---- hooks for the instance and the device

VKAPI_ATTR VkResult VKAPI_CALL CreateInstance(const VkInstanceCreateInfo* info, const VkAllocationCallbacks* allocator,
                                              VkInstance* instance) {
    auto* link = find_link<VkLayerInstanceCreateInfo>(info, VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO);
    if (!link) return VK_ERROR_INITIALIZATION_FAILED;
    auto next = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    auto create = reinterpret_cast<PFN_vkCreateInstance>(next(VK_NULL_HANDLE, "vkCreateInstance"));
    VkResult result = create(info, allocator, instance);
    if (result == VK_SUCCESS) {
        std::lock_guard guard(mutex);
        instances[key(*instance)] = {*instance, next};
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyInstance(VkInstance instance, const VkAllocationCallbacks* allocator) {
    if (!instance) return;
    void* const ours = key(instance);
    reinterpret_cast<PFN_vkDestroyInstance>(instances.at(ours).next(instance, "vkDestroyInstance"))(instance, allocator);
    std::lock_guard guard(mutex);
    instances.erase(ours);
}

// The extensions of the program and ours. The result must live as long as `info`.
std::vector<const char*> with(VkDeviceCreateInfo& info, std::initializer_list<std::string_view> ours) {
    std::vector<const char*> all(info.ppEnabledExtensionNames, info.ppEnabledExtensionNames + info.enabledExtensionCount);
    for (std::string_view name : ours)
        if (std::ranges::find(all, name) == all.end()) all.push_back(name.data());
    info.enabledExtensionCount = static_cast<uint32_t>(all.size());
    info.ppEnabledExtensionNames = all.data();
    return all;
}

VkResult remember(std::unique_ptr<Device> device, VkDevice handle, PFN_vkGetDeviceProcAddr next, const char* path,
                  const std::string& header) {
    device->handle = handle;
    device->next = next;
#define F(name) get(device->name, next, handle, "vk" #name);
    DEVICE_FUNCTIONS(F)
#undef F
    std::lock_guard guard(mutex);
    if (path && !csv.is_open()) {
        csv.open(path);
        csv << header;
    }
    if (code_path && !code.is_open()) code.open(code_path);
    devices[key(handle)] = std::move(device);
    return csv && code ? VK_SUCCESS : VK_ERROR_INITIALIZATION_FAILED;
}

// Whoever compares two runs has to know the driver of each: "RADV Mesa 26.3.3".
void name_driver(const Gpu& gpu) {
    auto ask = GET(gpu, GetPhysicalDeviceProperties2);
    if (!ask) ask = gpu.get<PFN_vkGetPhysicalDeviceProperties2>("vkGetPhysicalDeviceProperties2KHR");
    if (!ask) return;
    VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
    ask(gpu.handle, &properties);
    const char* name = driver.driverID == VK_DRIVER_ID_MESA_RADV ? "RADV" : driver.driverName;
    say(std::format("driver: {} {}", name, driver.driverInfo));
}

// Let the program's device tell what its compiler did. `ours` must live as long as `info`.
void explainable(VkDeviceCreateInfo& info, VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR& ours) {
    ours = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
            const_cast<void*>(info.pNext), VK_TRUE};
    if (auto* theirs = find<VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR>(info.pNext, ours.sType))
        theirs->pipelineExecutableInfo = VK_TRUE;
    else
        info.pNext = &ours;
}

// The program's device, and it can also tell what its compiler did.
VkResult create_explaining_device(const Gpu& gpu, const VkDeviceCreateInfo* original,
                                  const VkAllocationCallbacks* allocator, VkDevice* handle,
                                  PFN_vkGetDeviceProcAddr next) {
    VkDeviceCreateInfo info = *original;
    const auto extensions = with(info, {VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME});
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR ours;
    explainable(info, ours);
    VkResult result = GET(gpu, CreateDevice)(gpu.handle, &info, allocator, handle);
    if (result != VK_SUCCESS) return result;
    auto device = std::make_unique<Device>();
    device->family = VK_QUEUE_FAMILY_IGNORED;  // so nothing is counted
    return remember(std::move(device), *handle, next, nullptr, "");
}

VKAPI_ATTR VkResult VKAPI_CALL CreateDevice(VkPhysicalDevice physical, const VkDeviceCreateInfo* original,
                                            const VkAllocationCallbacks* allocator, VkDevice* handle) {
    auto* link = find_link<VkLayerDeviceCreateInfo>(original, VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO);
    if (!link) return VK_ERROR_INITIALIZATION_FAILED;
    const Gpu gpu{physical, instances.at(key(physical))};
    auto next = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;

    if (code_path) name_driver(gpu);
    if (statistics) return create_explaining_device(gpu, original, allocator, handle, next);

    const char* path = std::getenv("GPU_COUNTERS_OUT");
    if (!path || !can_count(gpu)) {
        say(path ? "this driver has no counters for this GPU" : "GPU_COUNTERS_OUT is not set");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!clocks_are_held()) {
        say("nobody holds the clocks of this GPU: use capture.py --counters");
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    auto device = std::make_unique<Device>();
    std::optional<uint32_t> family;
    for (uint32_t i = 0; i < original->queueCreateInfoCount && !family; ++i) {
        const uint32_t candidate = original->pQueueCreateInfos[i].queueFamilyIndex;
        uint32_t count = 0;
        GET(gpu, EnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR)
        (physical, candidate, &count, nullptr, nullptr);
        if (count) family = candidate;
    }
    if (!family) {
        say("the program uses no queue that can count");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    device->family = *family;
    if (!choose(*device, gpu)) return VK_ERROR_INITIALIZATION_FAILED;

    // Ask for two extensions and their features, in the program's own structures where it has them.
    VkDeviceCreateInfo info = *original;
    const auto extensions =
        with(info, {VK_KHR_PERFORMANCE_QUERY_EXTENSION_NAME, VK_EXT_HOST_QUERY_RESET_EXTENSION_NAME});
    VkPhysicalDevicePerformanceQueryFeaturesKHR counting{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PERFORMANCE_QUERY_FEATURES_KHR, const_cast<void*>(info.pNext), VK_TRUE};
    info.pNext = &counting;
    VkPhysicalDeviceHostQueryResetFeatures reset{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES, nullptr,
                                                 VK_TRUE};
    VkBool32* theirs = nullptr;
    if (auto* f = find<VkPhysicalDeviceVulkan12Features>(original->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES))
        theirs = &f->hostQueryReset;
    else if (auto* f = find<VkPhysicalDeviceHostQueryResetFeatures>(original->pNext, reset.sType))
        theirs = &f->hostQueryReset;
    else {
        reset.pNext = const_cast<void*>(info.pNext);
        info.pNext = &reset;
    }
    std::vector<const char*> more;
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR telling;
    if (code_path) {
        more = with(info, {VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME});
        explainable(info, telling);
    }
    const VkBool32 before = theirs ? std::exchange(*theirs, VK_TRUE) : VK_FALSE;
    auto create = reinterpret_cast<PFN_vkCreateDevice>(gpu.instance.next(gpu.instance.handle, "vkCreateDevice"));
    VkResult result = create(physical, &info, allocator, handle);
    if (theirs) *theirs = before;
    if (result != VK_SUCCESS) return result;

    const std::string header = "submission,dispatch,shader,x,y,z" + device->columns + '\n';
    return remember(std::move(device), *handle, next, path, header);
}

void drop_queries(Device& device, Commands& commands) {
    for (VkQueryPool pool : commands.queries) device.DestroyQueryPool(device.handle, pool, nullptr);
}

VKAPI_ATTR void VKAPI_CALL DestroyDevice(VkDevice handle, const VkAllocationCallbacks* allocator) {
    if (!handle) return;
    void* const ours = key(handle);
    Device& device = device_of(handle);
    for (auto& [_, commands] : device.commands) drop_queries(device, commands);
    device.DestroyDevice(handle, allocator);
    std::lock_guard guard(mutex);
    if (uncounted && !statistics) say(std::format("{} dispatches were not counted (secondary commands or another queue)", uncounted));
    devices.erase(ours);
}

// ---- hooks that remember which shader a pipeline runs

VKAPI_ATTR VkResult VKAPI_CALL CreateShaderModule(VkDevice handle, const VkShaderModuleCreateInfo* info,
                                                  const VkAllocationCallbacks* allocator, VkShaderModule* module) {
    Device& device = device_of(handle);
    VkResult result = device.CreateShaderModule(handle, info, allocator, module);
    if (result == VK_SUCCESS) {
        std::lock_guard guard(mutex);
        device.modules[*module] = name_of(info->pCode, info->codeSize);
    }
    return result;
}

std::string text_of(const VkPipelineExecutableStatisticKHR& statistic) {
    switch (statistic.format) {
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: return std::to_string(statistic.value.b32);
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: return std::to_string(statistic.value.i64);
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: return std::to_string(statistic.value.u64);
        default: return std::format("{}", statistic.value.f64);
    }
}

// One line for each program in the pipeline: Intel's compiler can make several, for other subgroup sizes.
void explain(Device& device, VkPipeline pipeline, const std::string& shader) {
    const VkPipelineInfoKHR whole{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, pipeline};
    static std::string columns;  // of the table
    const auto unknown = [&] { say("the driver does not tell the machine code of " + shader); };
    uint32_t parts = 0;
    if (device.GetPipelineExecutablePropertiesKHR(device.handle, &whole, &parts, nullptr) != VK_SUCCESS) return unknown();
    std::vector<VkPipelineExecutablePropertiesKHR> properties(
        parts, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    if (device.GetPipelineExecutablePropertiesKHR(device.handle, &whole, &parts, properties.data()) != VK_SUCCESS)
        return unknown();
    for (uint32_t part = 0; part < parts; ++part) {
        const VkPipelineExecutableInfoKHR which{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, pipeline, part};
        uint32_t count = 0;
        if (device.GetPipelineExecutableStatisticsKHR(device.handle, &which, &count, nullptr) != VK_SUCCESS)
            return unknown();
        std::vector<VkPipelineExecutableStatisticKHR> all(count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        if (device.GetPipelineExecutableStatisticsKHR(device.handle, &which, &count, all.data()) != VK_SUCCESS)
            return unknown();
        std::string names = "shader,constants,subgroup size";
        for (auto& statistic : all) names += std::string(",") + statistic.name;
        if (columns.empty()) code << (columns = names) << '\n';
        if (!count || names != columns) return unknown();  // the line would not fit under the names of the columns
        code << shader << ',' << properties[part].subgroupSize;
        for (auto& statistic : all) code << ',' << text_of(statistic);
        code << std::endl;  // the program may end badly, when nothing really ran
    }
}

VKAPI_ATTR VkResult VKAPI_CALL CreateComputePipelines(VkDevice handle, VkPipelineCache cache, uint32_t count,
                                                      const VkComputePipelineCreateInfo* originals,
                                                      const VkAllocationCallbacks* allocator, VkPipeline* pipelines) {
    Device& device = device_of(handle);
    std::vector<VkComputePipelineCreateInfo> infos(originals, originals + count);
    if (code_path)
        for (auto& info : infos) info.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    VkResult result = device.CreateComputePipelines(handle, cache, count, infos.data(), allocator, pipelines);
    std::lock_guard guard(mutex);
    for (uint32_t i = 0; i < count; ++i) {
        const VkPipelineShaderStageCreateInfo& stage = infos[i].stage;
        auto* source = find<VkShaderModuleCreateInfo>(stage.pNext, VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        std::string shader = source ? name_of(source->pCode, source->codeSize) : "unknown";
        if (auto known = device.modules.find(stage.module); known != device.modules.end()) shader = known->second;
        const std::string constants = constants_of(stage.pSpecializationInfo);
        if (!constants.empty())
            shader += std::format("+{:08x}", static_cast<uint32_t>(hash(constants.data(), constants.size())));
        if (pipelines[i]) device.shaders[pipelines[i]] = shader;
        if (pipelines[i] && code_path) explain(device, pipelines[i], shader + ',' + constants);
    }
    return result;
}

// ---- hooks for the commands

VKAPI_ATTR VkResult VKAPI_CALL CreateCommandPool(VkDevice handle, const VkCommandPoolCreateInfo* info,
                                                 const VkAllocationCallbacks* allocator, VkCommandPool* pool) {
    Device& device = device_of(handle);
    VkResult result = device.CreateCommandPool(handle, info, allocator, pool);
    if (result == VK_SUCCESS) {
        std::lock_guard guard(mutex);
        device.pools[*pool] = info->queueFamilyIndex;
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyCommandPool(VkDevice handle, VkCommandPool pool,
                                              const VkAllocationCallbacks* allocator) {
    Device& device = device_of(handle);
    device.DestroyCommandPool(handle, pool, allocator);
    std::lock_guard guard(mutex);
    std::erase_if(device.commands, [&](auto& item) {
        if (item.second.pool != pool) return false;
        drop_queries(device, item.second);
        return true;
    });
    device.pools.erase(pool);
}

VKAPI_ATTR VkResult VKAPI_CALL AllocateCommandBuffers(VkDevice handle, const VkCommandBufferAllocateInfo* info,
                                                      VkCommandBuffer* buffers) {
    Device& device = device_of(handle);
    VkResult result = device.AllocateCommandBuffers(handle, info, buffers);
    if (result == VK_SUCCESS) {
        std::lock_guard guard(mutex);
        const bool countable =
            info->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && device.pools.at(info->commandPool) == device.family;
        for (uint32_t i = 0; i < info->commandBufferCount; ++i)
            device.commands[buffers[i]] = Commands{info->commandPool, countable};
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL FreeCommandBuffers(VkDevice handle, VkCommandPool pool, uint32_t count,
                                              const VkCommandBuffer* buffers) {
    Device& device = device_of(handle);
    device.FreeCommandBuffers(handle, pool, count, buffers);
    std::lock_guard guard(mutex);
    for (uint32_t i = 0; i < count; ++i)
        if (auto known = device.commands.find(buffers[i]); known != device.commands.end()) {
            drop_queries(device, known->second);
            device.commands.erase(known);
        }
}

Commands& commands_of(Device& device, VkCommandBuffer buffer) {
    std::lock_guard guard(mutex);
    return device.commands.at(buffer);  // stays valid: the program may not free it meanwhile
}

VKAPI_ATTR VkResult VKAPI_CALL BeginCommandBuffer(VkCommandBuffer buffer, const VkCommandBufferBeginInfo* info) {
    Device& device = device_of(buffer);
    Commands& commands = commands_of(device, buffer);
    commands.dispatches.clear();
    commands.shader.clear();
    return device.BeginCommandBuffer(buffer, info);
}

VKAPI_ATTR void VKAPI_CALL CmdBindPipeline(VkCommandBuffer buffer, VkPipelineBindPoint point, VkPipeline pipeline) {
    Device& device = device_of(buffer);
    if (point == VK_PIPELINE_BIND_POINT_COMPUTE) {
        Commands& commands = commands_of(device, buffer);
        std::lock_guard guard(mutex);
        commands.shader = device.shaders[pipeline];
    }
    device.CmdBindPipeline(buffer, point, pipeline);
}

bool add_queries(Device& device, Commands& commands) {
    VkQueryPoolPerformanceCreateInfoKHR which{VK_STRUCTURE_TYPE_QUERY_POOL_PERFORMANCE_CREATE_INFO_KHR, nullptr,
                                              device.family, static_cast<uint32_t>(device.counters.size()),
                                              device.counters.data()};
    VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, &which, 0,
                               VK_QUERY_TYPE_PERFORMANCE_QUERY_KHR, QUERIES};
    VkQueryPool pool;
    if (device.CreateQueryPool(device.handle, &info, nullptr, &pool) != VK_SUCCESS) return false;
    device.ResetQueryPool(device.handle, pool, 0, QUERIES);
    commands.queries.push_back(pool);
    return true;
}

template <typename Command>
void count(VkCommandBuffer buffer, uint32_t x, uint32_t y, uint32_t z, Command dispatch) {
    Device& device = device_of(buffer);
    Commands& commands = commands_of(device, buffer);
    const size_t index = commands.dispatches.size();
    if (!commands.countable || (index == commands.queries.size() * QUERIES && !add_queries(device, commands))) {
        std::lock_guard guard(mutex);
        ++uncounted;
        return dispatch(device);
    }
    commands.dispatches.push_back({commands.shader, x, y, z});
    device.CmdBeginQuery(buffer, commands.queries[index / QUERIES], index % QUERIES, 0);
    dispatch(device);
    device.CmdEndQuery(buffer, commands.queries[index / QUERIES], index % QUERIES);
}

VKAPI_ATTR void VKAPI_CALL CmdDispatch(VkCommandBuffer buffer, uint32_t x, uint32_t y, uint32_t z) {
    count(buffer, x, y, z, [&](Device& device) { device.CmdDispatch(buffer, x, y, z); });
}

VKAPI_ATTR void VKAPI_CALL CmdDispatchBase(VkCommandBuffer buffer, uint32_t base_x, uint32_t base_y, uint32_t base_z,
                                           uint32_t x, uint32_t y, uint32_t z) {
    count(buffer, x, y, z,
          [&](Device& device) { device.CmdDispatchBase(buffer, base_x, base_y, base_z, x, y, z); });
}

VKAPI_ATTR void VKAPI_CALL CmdDispatchIndirect(VkCommandBuffer buffer, VkBuffer arguments, VkDeviceSize offset) {
    count(buffer, 0, 0, 0, [&](Device& device) { device.CmdDispatchIndirect(buffer, arguments, offset); });
}

// ---- hooks for the queues

VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit(VkQueue queue, uint32_t count, const VkSubmitInfo* submits, VkFence fence) {
    Device& device = device_of(queue);
    VkResult result = device.QueueSubmit(queue, count, submits, fence);
    std::vector<VkCommandBuffer> buffers;
    for (uint32_t i = 0; i < count; ++i)
        buffers.insert(buffers.end(), submits[i].pCommandBuffers,
                       submits[i].pCommandBuffers + submits[i].commandBufferCount);
    return result == VK_SUCCESS ? read(device, queue, buffers) : result;
}

VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit2(VkQueue queue, uint32_t count, const VkSubmitInfo2* submits,
                                            VkFence fence) {
    Device& device = device_of(queue);
    VkResult result = device.QueueSubmit2(queue, count, submits, fence);
    std::vector<VkCommandBuffer> buffers;
    for (uint32_t i = 0; i < count; ++i)
        for (uint32_t j = 0; j < submits[i].commandBufferInfoCount; ++j)
            buffers.push_back(submits[i].pCommandBufferInfos[j].commandBuffer);
    return result == VK_SUCCESS ? read(device, queue, buffers) : result;
}

// ---- how the loader finds the hooks

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetInstanceProcAddr(VkInstance instance, const char* name);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice handle, const char* name);

PFN_vkVoidFunction hook(std::string_view name) {
#define HOOK(name) {"vk" #name, reinterpret_cast<PFN_vkVoidFunction>(name)}
    static const std::unordered_map<std::string_view, PFN_vkVoidFunction> hooks{
        HOOK(GetInstanceProcAddr), HOOK(GetDeviceProcAddr), HOOK(CreateInstance), HOOK(DestroyInstance),
        HOOK(CreateDevice), HOOK(DestroyDevice), HOOK(CreateShaderModule), HOOK(CreateComputePipelines),
        HOOK(CreateCommandPool), HOOK(DestroyCommandPool), HOOK(AllocateCommandBuffers), HOOK(FreeCommandBuffers),
        HOOK(BeginCommandBuffer), HOOK(CmdBindPipeline), HOOK(CmdDispatch), HOOK(CmdDispatchBase),
        {"vkCmdDispatchBaseKHR", reinterpret_cast<PFN_vkVoidFunction>(CmdDispatchBase)}, HOOK(CmdDispatchIndirect),
        HOOK(QueueSubmit), HOOK(QueueSubmit2), {"vkQueueSubmit2KHR", reinterpret_cast<PFN_vkVoidFunction>(QueueSubmit2)},
    };
    auto found = hooks.find(name);
    return found == hooks.end() ? nullptr : found->second;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetInstanceProcAddr(VkInstance instance, const char* name) {
    if (auto ours = hook(name)) return ours;
    if (!instance) return nullptr;
    std::lock_guard guard(mutex);
    return instances.at(key(instance)).next(instance, name);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice handle, const char* name) {
    auto theirs = device_of(handle).next(handle, name);
    auto ours = hook(name);
    return theirs && ours ? ours : theirs;
}

}  // namespace

extern "C" __attribute__((visibility("default"))) VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* version) {
    version->loaderLayerInterfaceVersion = std::min(version->loaderLayerInterfaceVersion, 2u);
    version->pfnGetInstanceProcAddr = GetInstanceProcAddr;
    version->pfnGetDeviceProcAddr = GetDeviceProcAddr;
    version->pfnGetPhysicalDeviceProcAddr = nullptr;
    return VK_SUCCESS;
}
