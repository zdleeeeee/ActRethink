# BF16 inference performance

2026-11-07：默认 `KV_CACHE_MODE=prefix`，`off` 保留原完整重算路径。
权重、图片分辨率、思考间隔、历史窗口、采样与输出协议均不改动。

## 诊断证据

真实轨迹第2轮推理约1.1–1.5秒，第61轮约10.9秒；输出通常20–30token。
花园第63轮输入58381token。药水推理等待总计约584.9秒，中位6.34秒，
最长24.85秒。未同步采样GPU占用，不能定量归因额外波动。环境step约0.2秒。

旧服务每轮重做所有历史图片视觉编码和完整语言prefill。上游server.py的
reasoning_reprefill则在连续段复用，只在段边界重建。

## 新行为

HF生成、PhaseSampling仍保留。完整核对token、4轴文本/视觉M-RoPE位置和
历史图片指纹才复用注意力KV及线性注意力递归状态。只把新增图片交给视觉
编码器，语言模型只prefill未缓存后缀；未写入cache的最后采样token留到下轮。
reset、目标变化、历史压缩、异常、前缀失配时清空重建，不裁剪混合递归cache。

CPU保留完整逻辑token/位置校验，但warm仅解码和预处理新图；旧图只存哈希与
grid，不存pixel_values。token/位置失配后才重处理完整历史。完整文本分词、
图像哈希与位置计算仍可能随历史增长，不能声称端到端恒定耗时。
未移植FP8、MTP、CUDA graph，也没有缩短历史或减少输入图片来获取加速。

```bash
# 先确认空闲GPU和独占端口。
CUDA_VISIBLE_DEVICES=0 PORT=8002 KV_CACHE_MODE=prefix bash scripts/serve_stage3_bf16.sh
# 回退对照：
CUDA_VISIBLE_DEVICES=0 PORT=8002 KV_CACHE_MODE=off bash scripts/serve_stage3_bf16.sh
```

health记录cache_mode和last_timings。JSONL generation.timing包含
preprocess_ms、prefill_ms（含视觉）、decode_ms、generate_ms、cached_tokens、
prefill_tokens、prefill_images、processed_images、input_rebuilt。总prompt_tokens仍是完整逻辑输入，不是实际
重算量。正常warm请求应cached_tokens>0、prefill_images=1；首轮/边界为0缓存。

验证包括真实小型Qwen3.5 CPU模型、多图连续生成、线性+全注意力、非零RoPE
delta及空间位置差异；缓存与完整生成输出一致，logits比较atol=1e-5、rtol=1e-4。
另有token/位置/图片失配、reset/error和接口回归。CPU一致性不保证A100 BF16
逐位一致。尚无空闲GPU完成9B性能实测，不能报告真实加速倍数。

正式对照应新建批次、保存cache_mode，不和旧off结果混作相同运行配置。
旧full_20261107_005326若仅复现原协议，恢复时显式设置KV_CACHE_MODE=off。
本次没有改动该批次STOP标记、调度状态或墙钟预算。

## 增量预处理：2026-11-07 后续优化

参考原 `server.py::_tokenise`，先对未展开的模板分词，再按各图grid展开
image token；直接复用checkpoint官方文本默认值和image_processor，保持CPU
resize/normalize/patch像素数值。`ReasoningSlidingHistory`仍直接导入原实现。
warm的旧图不解码、不resize、不patchify，仅用已记录grid构建完整位置校验。
若KV/token/位置校验失败，用保留的原始URL重建全部图片。

新增 `bf16_inputs.py`，off仍走完整官方processor。phase采样借鉴原
`phase_temperature.py`的设备端状态更新，去掉每token的GPU→CPU整段tolist与
历史扫描；保留现有HF采样算法及BF16标量温度舍入，不直接调用其T=4投机采样器。
设备端top-p仍有排序开销，decode加速幅度尚未实测。

CPU预处理基准：本次collect_dirt的1280×720帧重复组成历史，8线程，3次中位数。
参考路径预先解码PIL输入，新路径包括新帧解码；不含模型、位置计算和HTTP。

| 逻辑图片数 | 官方完整processor | 新图路径 | 新图处理数 |
| --- | --- | --- | --- |
| 1 | 26.36 ms | 18.33 ms | 1 |
| 32 | 752.87 ms | 35.77 ms | 1 |

该32图样本的预处理约21倍差异，不代表完整推理加速倍数。真实processor测试
逐项比较token、mask、类型、grid与新图像素（含不同长宽）；tiny真实多模态
hybrid模型测试验证warm复用、旧文本变化后的全图重建及reset。未测9B GPU
端到端新旧配对速度，未实现新的BF16 CUDA Graph。

原server在模块导入时加载FP8权重和GraphExecutor，不能安全import它来借用
预处理函数。其CUDA Graph位于 `infer.py::GraphExecutor.setup_graph`、
`vit_forward`，依赖自定义FP8算子、MTP、静态缓存，不能直接接入HF hybrid cache。
保留原上游源码不改，未冒充复用该graph。新的health字段
`input_preparation=new_images_only_with_grid_metadata`可确认已重启至新版本。
