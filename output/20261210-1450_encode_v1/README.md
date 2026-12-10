# encode_bench — MJPEG 编码耗时测量

测量 3072×768 全景帧的 JPEG 编码耗时（OpenCV / nvJPEG / GStreamer），**不修改任何运行时源码**。

## 构建

```bash
cd /home/a1/hik-4/avm_pipeline/tools/encode_bench
./build.sh
```

依赖：OpenCV 4.8（`/usr/include/opencv4` + `/usr/lib`，与 `hik_quad_live` 实际链接版本一致）、
CUDA 13.2（`/usr/local/cuda`）、`libnvjpeg`。

> 注意：`pkg-config --cflags opencv4` 指向一个不存在的 `/usr/local` 4.8 安装，
> 所以 `build.sh` 显式写死 `/usr/include/opencv4` 与 `-L/usr/lib`。

## 运行

```bash
./encode_bench \
  --frame ../../output/20261204-1400_base_v1/20261204-1400_base_v1_pano_ramp8_audit1840.png \
  --tag bright --iters 60 --out ../../output/20261210-1450_encode_v1
```

输出 CSV 到 stdout（`variant,frame,ms_p50,ms_p95,ms_mean,bytes,mbps10,fps_capacity,notes`），
并把画质对比用的 JPEG 写到 `--out`。

## 它测什么

- `cv::imencode`：BGR / BGRX 输入、q82/80/75、4:2:0/4:2:2/4:1:1/4:4:4、optimize、progressive
- 缩放：`INTER_AREA` 到 2048×512、1536×384（**resize 计入耗时**）
- 多线程：2 / 4 条竖切并行
- nvJPEG：`NVJPEG_ENC_BACKEND_GPU` 与 `HARDWARE`，含 H2D，另报 encode+retrieve
- D2H：9.4 MB BGRA 回读耗时（对比「帧留在 GPU」能省多少）

**OpenCV 采样率常量是 `0x221111`(4:2:0) / `0x211111`(4:2:2) / `0x411111`(4:1:1) / `0x111111`(4:4:4)，
不是 `0x420`**——写错会被静默忽略。

## GStreamer 复跑

```bash
# 100 帧 I420 原始帧（bench 目录下用 python 生成，或任意 3072x768 I420）
# nvjpegenc：整条管线 559 ms / 100 帧，其中纯 I/O 195 ms
gst-launch-1.0 -q \
  multifilesrc location=/tmp/gstf/f%03d.i420 start-index=0 stop-index=99 ! \
  rawvideoparse format=i420 width=3072 height=768 framerate=10/1 ! \
  nvjpegenc quality=80 ! filesink location=/tmp/gstout/jpg80.bin

# H.264：948 ms / 100 帧，6 Mbps
gst-launch-1.0 -q \
  multifilesrc location=/tmp/gstf/f%03d.i420 start-index=0 stop-index=99 ! \
  rawvideoparse format=i420 width=3072 height=768 framerate=10/1 ! \
  nvvidconv ! "video/x-raw(memory:NVMM),format=NV12" ! \
  nvv4l2h264enc bitrate=6000000 ! h264parse ! filesink location=/tmp/gstout/h264.bin
```

`/tmp/gstf/f000.i420` 由 Python 生成：`cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)`，其余 99 个是符号链接。

## 已知限制

- 测量时机器有其他负载（loadavg ~8.3–9.6 / 4 核），p95 偏噪；p50 与线上 `/status` 吻合。
- 输入是存盘的全景帧，不是实时相机画面；字节数随内容浮动。
- nvJPEG 的 `HARDWARE` 编码后端在 Orin NX(sm_87) 上返回 `ARCH_MISMATCH`，不可用；
  GStreamer `nvjpegenc` 走独立 NVJPG 硬件块，可用。
