#!/usr/bin/env python3
"""
Clash 节点切换工具
通过 Clash RESTful API 切换代理节点
"""

import requests
import json
import sys

CLASH_API = "http://127.0.0.1:9090"
PROXY_GROUP = "🔰 选择节点"

def get_proxies():
    """获取所有可用的代理节点列表"""
    try:
        response = requests.get(f"{CLASH_API}/proxies", timeout=5)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"❌ 无法连接到 Clash API: {e}")
        print(f"   请确保 Clash 正在运行，并且 API 地址为 {CLASH_API}")
        return None

def get_current_proxy():
    """获取当前选择的代理节点"""
    try:
        response = requests.get(
            f"{CLASH_API}/proxies/{PROXY_GROUP}",
            timeout=5
        )
        response.raise_for_status()
        data = response.json()
        return data.get("now", "Unknown")
    except Exception as e:
        print(f"❌ 获取当前节点失败: {e}")
        return None

def list_proxies():
    """列出所有可用的代理节点"""
    proxies_data = get_proxies()
    if not proxies_data:
        return
    
    proxy_group = proxies_data.get("proxies", {}).get(PROXY_GROUP, {})
    if not proxy_group:
        print(f"❌ 未找到代理组: {PROXY_GROUP}")
        return
    
    all_proxies = proxy_group.get("all", [])
    current = get_current_proxy()
    
    print(f"\n当前选择的节点: {current}")
    print(f"\n可用的代理节点列表 ({len(all_proxies)} 个):")
    print("=" * 60)
    
    for i, proxy in enumerate(all_proxies, 1):
        marker = "👉" if proxy == current else "  "
        print(f"{marker} {i:2d}. {proxy}")
    
    return all_proxies

def switch_proxy(proxy_name):
    """切换到指定的代理节点"""
    try:
        response = requests.put(
            f"{CLASH_API}/proxies/{PROXY_GROUP}",
            json={"name": proxy_name},
            timeout=5
        )
        response.raise_for_status()
        print(f"✅ 成功切换到节点: {proxy_name}")
        return True
    except Exception as e:
        print(f"❌ 切换节点失败: {e}")
        return False

def test_proxy(proxy_name=None):
    """测试代理节点连接"""
    if proxy_name:
        # 先切换到指定节点
        if not switch_proxy(proxy_name):
            return False
    
    import time
    print("\n正在测试连接...")
    time.sleep(1)  # 等待切换生效
    
    try:
        # 测试访问 Hugging Face
        proxies = {
            "http": "http://127.0.0.1:7890",
            "https": "http://127.0.0.1:7890"
        }
        response = requests.get(
            "https://huggingface.co/api/models/Qwen/Qwen2.5-3B-Instruct",
            proxies=proxies,
            timeout=10
        )
        print(f"✅ 连接测试成功 (状态码: {response.status_code})")
        return True
    except requests.exceptions.Timeout:
        print("❌ 连接超时 - 节点可能不可用")
        return False
    except Exception as e:
        print(f"❌ 连接测试失败: {e}")
        return False

def main():
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "list" or command == "ls":
            list_proxies()
        
        elif command == "switch" or command == "sw":
            if len(sys.argv) < 3:
                print("用法: python switch_clash_node.py switch <节点名称或编号>")
                print("\n先运行 'python switch_clash_node.py list' 查看可用节点")
                return
            
            target = sys.argv[2]
            proxies = list_proxies()
            
            if not proxies:
                return
            
            # 如果是数字，转换为节点名称
            if target.isdigit():
                idx = int(target) - 1
                if 0 <= idx < len(proxies):
                    target = proxies[idx]
                else:
                    print(f"❌ 无效的节点编号: {target}")
                    return
            
            switch_proxy(target)
        
        elif command == "test":
            proxy_name = sys.argv[2] if len(sys.argv) > 2 else None
            test_proxy(proxy_name)
        
        elif command == "current" or command == "cur":
            current = get_current_proxy()
            if current:
                print(f"当前节点: {current}")
        
        else:
            print(f"未知命令: {command}")
            print_help()
    else:
        print_help()
        list_proxies()

def print_help():
    print("Clash 节点切换工具")
    print("=" * 60)
    print("用法:")
    print("  python switch_clash_node.py list          # 列出所有节点")
    print("  python switch_clash_node.py switch <名称> # 切换到指定节点")
    print("  python switch_clash_node.py switch <编号> # 通过编号切换节点")
    print("  python switch_clash_node.py test [节点]   # 测试连接")
    print("  python switch_clash_node.py current       # 查看当前节点")
    print("=" * 60)

if __name__ == "__main__":
    main()

