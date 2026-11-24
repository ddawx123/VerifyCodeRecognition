import tensorflow as tf
import time

print("=" * 50)
print("TensorFlow GPU 性能测试")
print("=" * 50)

# 1. 查看 TensorFlow 版本和 GPU
print("TensorFlow 版本:", tf.__version__)
print("可用 GPU:", tf.config.list_physical_devices('GPU'))

# 2. 设置矩阵规模
SIZE = 4000
REPEAT = 5

print(f"\n矩阵规模: {SIZE} x {SIZE}")
print(f"重复计算次数: {REPEAT}")

# 3. 生成测试矩阵
a = tf.random.normal((SIZE, SIZE))
b = tf.random.normal((SIZE, SIZE))

# 4. GPU 测试
print("\n开始 GPU 测试...")

with tf.device('/GPU:0'):
    # 预热，避免首次初始化影响测试
    c = tf.matmul(a, b)
    _ = c.numpy()

    start = time.perf_counter()

    for i in range(REPEAT):
        c = tf.matmul(a, b)

    # 等待 GPU 计算完成
    result_gpu = c.numpy()

    gpu_time = (time.perf_counter() - start) / REPEAT

print("GPU 计算设备:", c.device)
print("GPU 平均耗时: {:.4f} 秒".format(gpu_time))

# 5. CPU 测试
print("\n开始 CPU 测试...")

with tf.device('/CPU:0'):
    # 预热
    c_cpu = tf.matmul(a, b)
    _ = c_cpu.numpy()

    start = time.perf_counter()

    for i in range(REPEAT):
        c_cpu = tf.matmul(a, b)

    result_cpu = c_cpu.numpy()

    cpu_time = (time.perf_counter() - start) / REPEAT

print("CPU 计算设备:", c_cpu.device)
print("CPU 平均耗时: {:.4f} 秒".format(cpu_time))

# 6. 性能对比
print("\n" + "=" * 50)
print("测试结果")
print("=" * 50)

print("GPU 耗时: {:.4f} 秒".format(gpu_time))
print("CPU 耗时: {:.4f} 秒".format(cpu_time))
print("GPU 加速比: {:.2f} 倍".format(cpu_time / gpu_time))

# 7. 检查结果是否一致
max_diff = abs(result_gpu - result_cpu).max()

print("CPU/GPU 最大误差:", max_diff)
print("测试结果:", "通过" if max_diff < 0.1 else "请检查计算结果")

print("\n测试完成！")
