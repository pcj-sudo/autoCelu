#!/usr/bin/env python3
"""
批量测试 Clash 节点连接 Hugging Face 的能力
"""

import requests
import time
import sys
from switch_clash_node import get_proxies, switch_proxy, get_current_proxy

PROXY_GROUP = "🔰 选择节点"
TEST_URL = "https://huggingface.co/api/models/Qwen/Qwen2.5-3B-Instruct"
TIMEOUT = 15

def test_node(proxy_name):
    """测试单个节点的连接"""
    print(f"\n测试节点: {proxy_name}")
    print("-" * 60)
    
    # 切换到节点
    if not switch_proxy(proxy_name):
        return False, "切换失败"
    
    # 等待切换生效
    time.sleep(2)
    
    # 测试连接
    proxies = {
        "http": "http://127.0.0.1:7890",
        "https": "http://127.0.0.1:7890"
    }
    
    try:
        start_time = time.time()
        response = requests.get(
            TEST_URL,
            proxies=proxies,
            timeout=TIMEOUT
        )
        elapsed = time.time() - start_time
        
        if response.status_code == 200:
            print(f"✅ 连接成功! 响应时间: {elapsed:.2f}秒")
            return True, f"成功 ({elapsed:.2f}s)"
        else:
            print(f"⚠️  状态码: {response.status_code}")
            return False, f"状态码 {response.status_code}"
    except requests.exceptions.Timeout:
        print(f"❌ 连接超时 (> {TIMEOUT}秒)")
        return False, "超时"
    except requests.exceptions.ConnectionError as e:
        print(f"❌ 连接错误: {str(e)[:100]}")
        return False, "连接错误"
    except Exception as e:
        print(f"❌ 其他错误: {str(e)[:100]}")
        return False, f"错误: {type(e).__name__}"

def main():
    # 获取所有节点
    proxies_data = get_proxies()
    if not proxies_data:
        return
    
    proxy_group = proxies_data.get("proxies", {}).get(PROXY_GROUP, {})
    all_proxies = proxy_group.get("all", [])
    
    # 过滤掉 DIRECT
    test_proxies = [p for p in all_proxies if p != "DIRECT"]
    
    print("=" * 60)
    print(f"开始测试 {len(test_proxies)} 个节点")
    print("=" * 60)
    
    results = []
    working_nodes = []
    
    # 优先测试 IEPL 节点和其他地区节点
    priority_keywords = ["IEPL", "新加坡", "台湾", "美国", "日本Z0[2-9]", "香港Z0[2-9]"]
    
    # 按优先级排序
    priority_list = []
    normal_list = []
    
    for proxy in test_proxies:
        is_priority = any(keyword in proxy for keyword in priority_keywords)
        if is_priority:
            priority_list.append(proxy)
        else:
            normal_list.append(proxy)
    
    test_order = priority_list + normal_list
    
    for i, proxy in enumerate(test_order, 1):
        print(f"\n[{i}/{len(test_order)}] ", end="")
        success, reason = test_node(proxy)
        results.append((proxy, success, reason))
        
        if success:
            working_nodes.append(proxy)
            print(f"\n🎉 找到可用节点: {proxy}")
            print("\n是否继续测试其他节点？(y/n): ", end="")
            # 自动继续测试前5个，然后询问
            if len(working_nodes) >= 3:
                response = input().strip().lower()
                if response != 'y':
                    break
    
    # 总结
    print("\n" + "=" * 60)
    print("测试结果总结")
    print("=" * 60)
    
    print(f"\n✅ 可用节点 ({len(working_nodes)} 个):")
    for node in working_nodes:
        print(f"   - {node}")
    
    print(f"\n❌ 不可用节点 ({len(results) - len(working_nodes)} 个):")
    for node, success, reason in results:
        if not success:
            print(f"   - {node}: {reason}")
    
    if working_nodes:
        print(f"\n推荐使用: {working_nodes[0]}")
        print(f"\n切换到推荐节点:")
        print(f"  python switch_clash_node.py switch \"{working_nodes[0]}\"")
    else:
        print("\n⚠️  没有找到可用的节点")
        print("建议:")
        print("  1. 检查代理服务是否正常")
        print("  2. 使用离线模式: export HF_HUB_OFFLINE=1")
        print("  3. 使用镜像: export HF_ENDPOINT=https://hf-mirror.com")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n测试被用户中断")
        sys.exit(1)









