# 复习：从 GLSL 到 SPIR-V，再到机器码

你写的 GLSL 要翻译两次才能在 GPU 上跑：先变成 SPIR-V，再变成机器码（ISA）。**性能要看机器码。** SPIR-V 里没有寄存器、没有等待，也看不出快慢。

| 形式 | 谁产生 | 什么时候 | 能用在哪 |
|---|---|---|---|
| GLSL | 你 | | |
| SPIR-V | `glslc` | 编译程序时，随程序一起发布 | 任何厂商的 GPU，它是 Khronos 的标准 |
| 机器码（ISA） | 显卡驱动里的编译器。我们用的驱动 RADV，编译器叫 ACO | 程序创建 pipeline 时 | 只有 `gfx1103` |

所以换一个驱动版本，程序不变，机器码也会变。比较性能时要记下 Mesa 的版本。

## 1. 一个完整的例子

`y = a * x + y`，三种形式的完整文件在 [examples](examples)。

```glsl
layout(local_size_x = 64) in;
layout(binding = 0) readonly buffer X { float x[]; };
layout(binding = 1) buffer Y { float y[]; };
layout(push_constant) uniform Params { float a; };

void main() {
  uint i = gl_GlobalInvocationID.x;
  y[i] = a * x[i] + y[i];
}
```

**SPIR-V** 里真正计算的部分。为了好读，我把数字编号改成了名字：

```
%i   = OpLoad %uint  %gl_GlobalInvocationID.x
%a   = OpLoad %float %Params.a
%px  = OpAccessChain %ptr_float %X %int_0 %i     ; x[i] 的地址
%xi  = OpLoad %float %px
%mul = OpFMul %float %a %xi
%py  = OpAccessChain %ptr_float %Y %int_0 %i
%yi  = OpLoad %float %py
%sum = OpFAdd %float %mul %yi
       OpStore %py %sum
```

**机器码**，wave32，Mesa 26.3.3。一共 13 条：

| 指令 | 做什么 |
|---|---|
| `s_mov_b32 s3, s1` | 把 `a` 放到 s3。push constant 一开始就在标量寄存器里 |
| `s_movk_i32 s1, 0x8000` | 补上描述符地址的高位 |
| `s_load_b256 s[8:15], s[0:1], null` | 读两个 buffer 的描述符 |
| `v_lshl_add_u32 v0, s2, 6, v0` | i = 组号 × 64 + 组内编号 |
| `s_delay_alu instid0(VALU_DEP_1)` | 提示：下一条要用刚才的结果 |
| `v_lshlrev_b32_e32 v0, 2, v0` | 字节地址 = i × 4 |
| `s_waitcnt lgkmcnt(0)` | 等描述符回来 |
| `buffer_load_b32 v1, v0, s[8:11], 0 offen` | 读 x[i]，只是发出请求 |
| `buffer_load_b32 v2, v0, s[12:15], 0 offen` | 读 y[i] |
| `s_waitcnt vmcnt(0)` | 等两个数都回来。**时间大多花在这里** |
| `v_fmac_f32_e32 v2, s3, v1` | v2 = v2 + a × x[i] |
| `buffer_store_b32 v2, v0, s[12:15], 0 offen` | 写 y[i]，不等它写完 |
| `s_endpgm` | 结束 |

从这个例子能看到四件事：

1. SPIR-V 里的乘和加，在机器码里合成了一条 `v_fmac_f32`。
2. 真正的计算只有 1 条，其他 12 条都在算地址、读写和等待。
3. 两次读取连着发出，只等了一次。
4. 只看机器码，不知道要等多久。那取决于数据在缓存里还是在内存里，要靠测量。

## 2. 怎样读 SPIR-V

一个 SPIR-V 文件是一张很长的指令表，按固定的次序分成几段：

| 段 | 例子 | 看什么 |
|---|---|---|
| 能力 | `OpCapability CooperativeMatrixKHR` | shader 需要 GPU 支持哪些可选功能 |
| 入口 | `OpExecutionMode %main LocalSize 64 1 1` | 组的大小 |
| 名字 | `OpName` | 只供人看，加 `-O` 编译就没有了 |
| 修饰 | `OpDecorate %X Binding 0`、`NonWritable` | 绑定的编号。`NonWritable` 就是 `readonly`，写上它编译器更敢调整读取的次序 |
| 类型和常量 | `OpTypeFloat 16`、`OpSpecConstant` | 精度是不是你想要的 |
| 函数 | `OpFunction` 到 `OpFunctionEnd` | 真正的计算 |

读一行：`%mul = OpFMul %float %a %xi`，左边是结果的编号，然后是操作、结果的类型、输入。每个编号只赋值一次。

指针带着“在哪种内存里”：`StorageBuffer` 是 buffer，`Workgroup` 是 `shared`，`Uniform` 和 `PushConstant` 是常量，`UniformConstant` 是图像，`Function` 是局部变量。

完整的标准见 Khronos 的 [SPIR-V 规范](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html)。

## 3. 怎样读机器码

**先看开头**，它说明指令在哪个部件上执行：

| 开头 | 部件 | 说明 |
|---|---|---|
| `v_` | 向量单元 | 每条通道各算一次 |
| `v_dual_… :: v_dual_…` | 向量单元 | 双发射，两条一起算 |
| `v_pk_` | 向量单元 | 一个寄存器里放两个 16 位数，一起算 |
| `s_` | 标量单元 | 整个波次算一次，例如地址、循环次数 |
| `ds_` | 共享内存 | |
| `buffer_`、`global_`、`image_` | 内存 | 经过 L0、GL1、L2 |
| `scratch_` | 内存 | 寄存器放不下，存到内存，也就是 spill；或者是用变量当下标的局部大数组 |
| `s_waitcnt`、`s_barrier`、`s_cbranch_`、`s_clause` | 控制 | 等待、barrier、跳转、把几条读取捆在一起 |

**再看结尾**，它说明类型：`f32`、`f16`、`i32`、`u32`，`b32` 是不管类型的 32 位。有两个类型时，前面是结果，后面是输入：`v_wmma_f32_16x16x16_f16` 输入 FP16，结果 FP32。`_e32` 和 `_e64` 是编码的长度，4 或 8 字节，不影响计算。

**操作数**，第一个是结果，写入内存的指令除外：

| 写法 | 意思 |
|---|---|
| `v2`、`s3` | 一个向量寄存器、一个标量寄存器 |
| `v[4:7]` | 连着的 4 个寄存器，放 16 字节的数 |
| `v1.l`、`v1.h` | 寄存器的低 16 位、高 16 位 |
| `vcc_lo`、`exec_lo` | 比较的结果、哪些通道有效 |
| `-\|v2\|`、`clamp` | 取负、取绝对值、限制到 0 和 1 之间。**都包含在同一条指令里**（ISA 手册第 55、58 页） |
| `offset:16` | 地址再加 16 字节 |

不认识的指令，查 AMD 的 RDNA3 ISA 手册。

## 4. 写什么，变成什么

每一行都实际编译过（wave32，Mesa 26.3.3）。

**计算**

| GLSL | SPIR-V | 780M 的指令 | 要点 |
|---|---|---|---|
| `a * b + c` | `OpFMul`、`OpFAdd` | `v_fmac_f32` | 自动合成一条 |
| 同上，`f16vec2` | 同上 | `v_pk_fmac_f16` | 一条算两个数，比 FP32 快一倍 |
| `float(x16) * float(y16) + c` | `OpFConvert`、`OpFMul`、`OpFAdd` | `v_fma_mix_f32` | FP16 转 FP32 不多花指令 |
| `dotPacked4x8EXT(a, b)` | `OpSDot`，参数是 `uint` 时 `OpUDot` | `v_dot4_i32_iu8`，`uint` 时 `v_dot4_u32_u8` | 一条做 4 次 INT8 乘加 |
| `coopMatMulAdd(a, b, c)` | `OpCooperativeMatrixMulAddKHR` | `v_wmma_…` | 一条做 4096 次乘加 |
| `a * b`，整数 | `OpIMul` | `v_mul_lo_u32` | 慢 4 倍。编译器能推出两个数都不超过 24 位时，会改用全速的 `v_mul_u32_u24` |
| `a / b` | `OpFDiv` | `v_rcp_f32`、`v_mul_f32` | 倒数慢 4 倍。反复除以同一个数时，先在循环外算好倒数 |
| `exp(x)` | `Exp` | `v_mul_f32`、`v_exp_f32` | `exp2(x)` 少一条 |
| `clamp(-abs(a) * b, 0.0, 1.0)` | `FAbs`、`OpFNegate`、`OpFMul`、`FClamp` | 一条 `v_mul_f32` | 取负、绝对值、限幅都不另占指令 |

**分支和子组**

| GLSL | SPIR-V | 780M 的指令 | 要点 |
|---|---|---|---|
| `c ? a : b` | `OpSelectionMerge` 等 | `v_cmp_…`、`v_cndmask_b32` | 没有跳转 |
| `if (c) { … }` | `OpBranchConditional` | `v_cmpx_…`、`s_cbranch_execz` | 全部通道都不成立才跳过 |
| `subgroupAdd(x)` | `OpGroupNonUniformFAdd` | 5 条 `v_add_f32`，加几条辅助指令 | 不是一条指令 |
| `subgroupBroadcastFirst(x)` | `OpGroupNonUniformBroadcastFirst` | `v_readfirstlane_b32` | 便宜 |
| `subgroupShuffle(x, i)` | `OpGroupNonUniformShuffle` | `ds_bpermute_b32` | 要走共享内存的硬件 |

**读写**

| GLSL | SPIR-V 里的内存 | 780M 的指令 | 要点 |
|---|---|---|---|
| 读写 buffer | `StorageBuffer` | `buffer_load_b32`、`buffer_store_b32` | 相邻的几个数会合成一条，例如 `vec4` 是 `b128` |
| `texelFetch`、`imageLoad` | `UniformConstant` | `image_load` | |
| 读 `uniform`，整组的下标相同 | `Uniform` | `s_buffer_load_b32` | 整个波次只读一次 |
| 读 `uniform`，每个线程下标不同 | `Uniform` | `buffer_load_b32` | 和普通 buffer 一样贵 |
| push constant | `PushConstant` | 几个字时没有指令 | 一开始就在标量寄存器里。放不下的，或者用变量当下标的，用 `s_load` 从内存读 |
| 读写 `shared` | `Workgroup` | `ds_load_b32`、`ds_store_b32` | |
| `atomicAdd(n[0], x)` | `StorageBuffer` | 先在波次内加好，再一条 `buffer_atomic_add_u32` | 整个波次都加到同一个地址时，编译器自动这样做，加的数可以各不相同 |

## 5. 矩阵乘的例子

```glsl
coopMatLoad(x, a, 0, 2, gl_CooperativeMatrixLayoutRowMajor);
coopMatLoad(y, b, 0, 2, gl_CooperativeMatrixLayoutColumnMajor);
coopMatLoad(z, c, 0, 16, gl_CooperativeMatrixLayoutRowMajor);
z = coopMatMulAdd(x, y, z);
```

编译成 37 条指令，其中只有最后这一条在做乘法。节选：

```asm
v_and_b32_e32 v1, 15, v0                          // 通道 16–31 和 0–15 读同样的数据
buffer_load_b128 v[8:11], v1, s[8:11], 0 offen    // A 的一行，共 32 字节
buffer_load_b128 v[12:15], v1, s[8:11], 0 offen offset:16
buffer_load_b128 v[16:19], v1, s[12:15], 0 offen  // B 的一列，共 32 字节
buffer_load_b128 v[20:23], v1, s[12:15], 0 offen offset:16
buffer_load_b32 v24, v0, s[0:3], 0 offen          // C，这样的一共 8 条
…
s_waitcnt vmcnt(0)
v_wmma_f32_16x16x16_f16 v[24:31], v[8:15], v[16:23], v[24:31]
```

- **寄存器**：A 占 v8 到 v15，B 占 v16 到 v23，C 和结果占 v24 到 v31，一共 24 个。
- **A 按行存，B 按列存。** 这样每条通道要的 32 字节连在一起，两条读取就够。把 A 改成按列存，读 A 要 16 条，整个 shader 从 37 条变成 52 条。
- C 不管怎样存，每条通道都要读 8 次，所以应该让它留在寄存器里累加，少读写。

## 6. 看自己的 shader

在桌面机上，不需要 780M：

```bash
glslc -O --target-env=vulkan1.3 axpy.comp -o axpy.spv
spirv-dis axpy.spv
rga -s vk-spv-offline -c gfx1103 --isa $PWD/axpy.txt --comp axpy.spv
```

最后一条是 AMD 的 Radeon GPU Analyzer，结果在 `gfx1103_axpy_comp.txt`。它用 AMD 自己的编译器，结果和 RADV 相近，但不完全一样。要看真正运行的机器码，就在 `gpu-host` 上：

| 想看 | 命令 |
|---|---|
| 几行 GLSL 变成什么，要几个周期 | `~/tools/gpu-counters/cycles.py --show 'f = fma(f, g, h);'` |
| 一个程序的全部 shader | `RADV_DEBUG=shaders MESA_SHADER_CACHE_DISABLE=true 程序 2> dump.txt`，每个 shader 的机器码在 `disasm:` 后面 |
| 每个 shader 的寄存器和指令数 | `shader_stats.py`，见 [profiling.md](profiling.md) |
| 每条指令花了多少时间 | 抓一次 trace，用 `rgp_report.py`，见 [performance.md](performance.md) |

拿到机器码以后，在最里层的循环里找这几样：

1. **`s_waitcnt vmcnt(0)` 有几条？** 每条都可能是一次来回。能不能先把读取都发出去，再一起等？
2. **有没有 `scratch_`？** 有就是寄存器不够了，或者有一个用变量当下标的局部大数组。加上 `RADV_DEBUG=shaderstats` 运行就能分清：后一种的 `Spilled VGPRs` 是 0。
3. **`v_` 指令里有多少不是在算结果？** 算地址、`v_mov`、格式转换都占用向量单元。
4. **有没有 `s_load`？** 描述符或常量在循环里反复读。
5. **一长串 `buffer_load_b32`？** 也许换一种存放次序就能合成 `b128`。

## 7. 自测

<details><summary>1. <code>v_wmma_i32_16x16x16_iu8</code> 的输入和结果各是什么类型？</summary>

输入是 8 位整数，有符号或无符号都可以；结果是 INT32。
</details>

<details><summary>2. <code>buffer_store_b32 v2, v0, s[12:15], 0 offen</code> 里，哪个是要写的数，哪个是地址？</summary>

`v2` 是要写的数，`v0` 是字节地址，`s[12:15]` 是 buffer 的描述符。写入指令没有结果，所以第一个操作数是数据。
</details>

<details><summary>3. SPIR-V 里有 <code>OpFMul</code> 和 <code>OpFAdd</code> 两条，是不是说明没有用上乘加指令？</summary>

不是。合成一条由驱动的编译器来做，要在机器码里看有没有 `v_fmac_f32` 或 `v_fma_f32`。
</details>

<details><summary>4. 循环里看到 <code>v_mul_lo_u32</code>，可以怎样改？</summary>

它比普通指令慢 4 倍，常常来自算下标。可以把乘法移到循环外，循环里只做加法。
</details>

<details><summary>5. 同一个程序，升级 Mesa 以后变快了。能说是硬件或程序的原因吗？</summary>

不能。SPIR-V 没有变，但机器码是新的编译器产生的。先比较两个版本的机器码。
</details>
