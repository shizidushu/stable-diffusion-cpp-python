
使用以下 python 环境：
```
source /mnt/data/App/Comfy-Installs/ComfyUI-v0.45.6/.venv/bin/activate
```

## 构建

```bash
CMAKE_ARGS="-DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native" \
  uv pip install --no-cache-dir --force-reinstall . --verbose
```

**`-DCMAKE_CUDA_ARCHITECTURES=native` 不能省**。`ggml/src/ggml-cuda/CMakeLists.txt` 只在
自己的目录作用域里设置 `CMAKE_CUDA_ARCHITECTURES`，不会传播给
`vendor/stable-diffusion.cpp/src/core/cuda/`（rope/modulate/affine/bf16/w4/int8/
registration/sage_attention/sol_attention + 5 个 cutlass 文件，共 16 个 CUDA 翻译单元）；
上游顶层 `CMakeLists.txt` 也没设置，于是这些目标会退回 CMake 默认架构 **sm_75**。
sm_75 的 SASS 无法在 sm_89（本机 RTX 4060）上运行，驱动只能去 JIT 那份 PTX，而本机驱动
（615.71.09，仅支持到 CUDA 13.4）无法 JIT CUDA 13.5 生成的 PTX → 运行时
`CUDA error: the provided PTX was compiled with an unsupported toolchain`（错误码 222），
且报错位置与真正原因相隔很远（报在 GET_ROWS，实际是更早加载的 sm_75 模块）。

构建后校验：
```bash
cuobjdump --list-ptx <venv>/lib/python3.13/site-packages/stable_diffusion_cpp/lib/libstable-diffusion.so
# 期望 "No PTX file found"
cuobjdump --list-elf <同一路径> | grep -oP 'sm_\d+' | sort | uniq -c
# 期望只有本机架构（本机 162 个 sm_89）
```

降级 CUDA 不是出路：`/usr/local/cuda-12.9` 的 nvcc 不支持 gcc 15，且与 glibc 2.41 的
`cospi/sinpi/rsqrt` 异常规范冲突，无法编译。

## 升级 stable-diffusion.cpp 子模块后必须重做绑定

`stable_diffusion_cpp/stable_diffusion_cpp.py` 里的 ctypes 结构体与枚举是按
`vendor/stable-diffusion.cpp/include/stable-diffusion.h` 手写的，升级子模块**不会**自动同步，
而上游 `william-murray1204/stable-diffusion-cpp-python` 也没有与新版子模块配套的绑定提交。
C API 的破坏性变更很频繁：2026-11-28 那次升级 `sd_ctx_params_t` 从 42 字段变 55、第 9 个
字段起全部错位，另有 5 个结构体错位，`generate_image` / `generate_video` / `upscale` /
`new_upscaler_ctx` 改了签名（前三者改为填充一个自己拥有像素内存的结果结构体）。

注意枚举在 C 侧是 `int`，`ctypes` 不接受 `IntEnum` 作为字段类型，必须映射成 `ctypes.c_int`。

**验证方式**（唯一可靠）：写个 C 程序导出各结构体的 `sizeof`/`offsetof`，与 ctypes 的
`sizeof`/`.offset` 逐字段比对；再比对各函数声明的参数个数与 C 原型，并确认头文件导出的
符号都能在共享库中解析。

## 其它

- `ggml` 是 `vendor/stable-diffusion.cpp` 里的**嵌套**子模块，改动它需要三级提交才能持久化。
- 该 venv 里没有 `ninja`，CMake 只能用 Unix Makefiles 生成器：`cmake --build ... -- -k 0`
  会失败（gmake 把 `0` 当成目标名），要用 `-- -k`。
- `stable_diffusion_cpp/_logger.py` 的日志级别映射曾与 C 枚举反向，新增级别时记得同步。
