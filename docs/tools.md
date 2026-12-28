# 在 Radeon 780M 上检查过的所有分析工具

截至 2026-12-23，在 `gpu-host` 上一共看了 33 种：22 种测试过或者每天在用，4 种没有测试，7 种在这里用不了。有的行合并了几种。好用的工具怎样运行，见 [profiling.md](profiling.md)；怎样用它们分析问题，见 [performance.md](performance.md)。

## 好用

| 工具 | 能看到什么 | 依据 | 要守护吗 |
|---|---|---|---|
| `shader_stats.py`（编译统计，`RADV_DEBUG`） | 寄存器、共享内存、指令数、放得下几个波次 | 模拟的 GPU 和真 GPU 给出的数，70 个 shader 全部相同 | 不要 |
| `cycles.py`（shader 自己的时钟） | 一条指令或几行 GLSL 要几个周期 | 乘加测得 5 个周期，与 LLVM 的模型一致 | 不要 |
| `latency.py`（沿着随机的链读） | 从 L0、GL1、L2、内存读一次要等多久，波次多了以后怎样变 | 台阶正好在 32 KiB、256 KiB 和 2 MiB，就是三级缓存的大小；每个波次走到的终点与 CPU 算的相同 | 不要 |
| `waits.py`（读机器码） | 每个循环里，波次要停下来等几次数据 | 知道答案的程序数得对：256 次读取，4 次一组，等 64 次 | 不要 |
| GFXReconstruct | 把程序录下来，之后不用原来的数据就能重放 | 重放的指令数相同，字节数和周期相差 2 % 以内 | 不要 |
| `capture.py` 加 Radeon GPU Profiler 或 `rgp_report.py`（SQTT） | 时间花在哪条指令，每个波次何时运行 | 抓取 139 次没有卡死，包括以前会卡死的那些负载 | 要 |
| `capture.py --counters` | 每个 dispatch 的指令数、读写字节数、缓存命中率 | 28 个已知值连测 12 次全对，字节数误差 0.5 % 以内 | 要 |
| `capture.py --counters` 加 `wave_time.py` | 每个 shader 的波次在等什么：读取、共享内存、`barrier()`、自己的结果，还是忙着的单元 | 25 个知道答案的程序，146 项核对全对；各种等待相加，与总数相差不到波次时间的 0.5 % | 要 |
| `capture.py --timeline`（`MESA_GPU_TRACES`，Perfetto） | 每个 dispatch 的耗时，GPU 有没有在等程序 | Llama 3.2 1B 的 786 个 dispatch 都录到了 | 要 |
| `capture.py --spm` | 等待、缓存未命中、共享内存冲突随时间的变化 | 用我们改过的驱动停止 3,600 次，没有一次卡住 | 要 |
| `traffic.py`（内存控制器计数，`perf` 的 `amd_umc`） | 平时运行时读写的字节数，以及时钟 | 已知读写量的误差在 1.4 % 以内 | 要 |
| 时间戳、ExecuTorch ETDump、传感器、`nvtop` | 一个 dispatch 或算子的耗时，时钟、功耗、温度 | 每天在用，没有拿已知值单独核对 | 不要 |

## 能用，但有限制

| 工具 | 限制 |
|---|---|
| Radeon GPU Analyzer 2.15.1 | 能为 `gfx1103` 编译普通的和矩阵乘的 shader，但用的是 AMD 的编译器，机器码可能和 RADV 实际运行的不同 |
| AMD 矩阵指令计算器 | 寄存器布局是对的。它说一条矩阵乘要 32 个周期，我们测得 34 |
| `umr` | 能读寄存器、列出正在运行的波次。需要 root |
| 内核跟踪点（`gpu_scheduler`、`amdgpu`） | 能看到每个任务何时排队、开始和结束。需要 root，而且 `--timeline` 更详细 |
| Vulkan 验证层 | 检查 API 用法很好。对 ExecuTorch 只给出一条性能提示，看上去是误报 |

## 不好用，或者失败了

| 工具 | 问题 |
|---|---|
| `llvm-mca` | 把矩阵乘算成 1 个周期，实际是 34 个 |
| 计数器 `VALU Busy (%)` | 一个矩阵乘 shader 有 60 % 左右的时间在忙，它显示 6 % |
| `umr` 停住波次或采样 | 试了 5 次，没有得到可用的结果，图形队列被复位 3 次。被测的程序会死，机器没事 |
| 手动设置 `MESA_VK_TRACE` | 2026-09-11 和 2026-10-05 各让机器卡死一次。用 `capture.py` 代替 |
| 没改过的 Mesa | 系统的 26.1.1 在这块 GPU 上不能计数。26.3.3 停止采样计数器 2,752 次，有 9 次卡住；采样之后，普通计数里有几列会偏小。`radv.patch` 修好了这两处 |

## 没有测试

| 工具 | 原因 |
|---|---|
| RenderDoc、Radeon Memory Visualizer、AMD uProf | 分别用来查错误结果、内存分配和 CPU 热点，对优化 shader 帮助不大 |
| Tracy | 能看到 CPU 在同一时间做什么，但要改被测的程序。GPU 在等程序的时候值得一试 |

`gpuvis` 和 `amdgpu_top` 对优化 shader 没有用。

## 在这里用不了

| 工具 | 原因 |
|---|---|
| ROCm PC sampling | 只支持 Instinct 计算卡 |
| `rocprofv3`、ROCm Compute Profiler | 看不到 Vulkan 程序 |
| Radeon Developer Panel、GPUPerfAPI | 不支持 RADV 驱动 |
| Radeon Raytracing Analyzer | 只用于光线追踪 |
| Radeon GPU Detective、PIX | 只有 Windows 版 |
