#!/usr/bin/env python3
import requests
import sys
from switch_clash_node import switch_proxy

node = sys.argv[1] if len(sys.argv) > 1 else None
if not node:
    print("用法: python quick_test_node.py <节点名称或编号>")
    sys.exit(1)

# 切换节点
print(f"切换到: {node}")
switch_proxy(node)

# 等待生效
import time
time.sleep(2)

# 测试连接
proxies = {'http': 'http://127.0.0.1:7890', 'https': 'http://127.0.0.1:7890'}
try:
    r = requests.get('https://huggingface.co/api/models/Qwen/Qwen2.5-3B-Instruct', 
                     proxies=proxies, timeout=10)
    if r.status_code == 200:
        print(f"✅ 连接成功! 响应时间: {r.elapsed.total_seconds():.2f}秒")
        sys.exit(0)
    else:
        print(f"❌ 状态码: {r.status_code}")
        sys.exit(1)
except Exception as e:
    print(f"❌ 连接失败: {str(e)[:80]}")
    sys.exit(1)









