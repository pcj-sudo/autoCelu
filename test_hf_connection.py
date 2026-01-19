#!/usr/bin/env python3
"""
Test script to diagnose Hugging Face Hub connection issues.
Run this to check if your proxy/network setup is working correctly.
"""

import os
import sys
import requests
from transformers import AutoTokenizer

def test_proxy():
    """Test if proxy is accessible."""
    print("=" * 60)
    print("Testing proxy connection...")
    print("=" * 60)
    
    proxy = os.getenv("https_proxy") or os.getenv("HTTPS_PROXY")
    if proxy:
        print(f"✓ Proxy configured: {proxy}")
        try:
            # Test proxy with a simple request
            response = requests.get("https://www.google.com", proxies={"https": proxy}, timeout=10)
            print(f"✓ Proxy is working (status: {response.status_code})")
            return True
        except Exception as e:
            print(f"✗ Proxy test failed: {e}")
            return False
    else:
        print("✗ No proxy configured")
        return False

def test_hf_connection():
    """Test connection to Hugging Face Hub."""
    print("\n" + "=" * 60)
    print("Testing Hugging Face Hub connection...")
    print("=" * 60)
    
    proxies = {}
    if os.getenv("https_proxy") or os.getenv("HTTPS_PROXY"):
        proxy = os.getenv("https_proxy") or os.getenv("HTTPS_PROXY")
        proxies = {"https": proxy, "http": proxy}
    
    try:
        # Test API endpoint
        response = requests.get(
            "https://huggingface.co/api/models/Qwen/Qwen2.5-3B-Instruct",
            proxies=proxies,
            timeout=30
        )
        print(f"✓ Hugging Face API accessible (status: {response.status_code})")
        return True
    except requests.exceptions.Timeout:
        print("✗ Connection timeout - proxy node may be slow or blocked")
        return False
    except requests.exceptions.ConnectionError as e:
        print(f"✗ Connection error: {e}")
        return False
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        return False

def test_tokenizer_load():
    """Test loading tokenizer."""
    print("\n" + "=" * 60)
    print("Testing tokenizer loading...")
    print("=" * 60)
    
    model_name = "Qwen/Qwen2.5-3B-Instruct"
    
    # Check if offline mode is enabled
    if os.getenv("HF_HUB_OFFLINE") == "1":
        print("⚠ Offline mode enabled - will only use local cache")
    
    try:
        print(f"Attempting to load tokenizer: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=False)
        print(f"✓ Tokenizer loaded successfully!")
        print(f"  Vocab size: {len(tokenizer)}")
        return True
    except Exception as e:
        print(f"✗ Failed to load tokenizer: {e}")
        print("\nSuggestions:")
        print("1. Check if proxy node is working in Clash")
        print("2. Try: export HF_HUB_OFFLINE=1 (if model is cached)")
        print("3. Try: export HF_ENDPOINT=https://hf-mirror.com")
        print("4. Switch to a different proxy node in Clash")
        return False

def main():
    print("Hugging Face Connection Diagnostic Tool")
    print("=" * 60)
    
    # Show current environment
    print("\nCurrent environment:")
    print(f"  http_proxy: {os.getenv('http_proxy', 'Not set')}")
    print(f"  https_proxy: {os.getenv('https_proxy', 'Not set')}")
    print(f"  HF_HUB_OFFLINE: {os.getenv('HF_HUB_OFFLINE', 'Not set')}")
    print(f"  HF_ENDPOINT: {os.getenv('HF_ENDPOINT', 'Not set (default: huggingface.co)')}")
    
    results = []
    
    # Test proxy
    if os.getenv("https_proxy") or os.getenv("HTTPS_PROXY"):
        results.append(("Proxy", test_proxy()))
    
    # Test HF connection
    results.append(("HF Connection", test_hf_connection()))
    
    # Test tokenizer
    results.append(("Tokenizer Load", test_tokenizer_load()))
    
    # Summary
    print("\n" + "=" * 60)
    print("Summary:")
    print("=" * 60)
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {name}: {status}")
    
    all_passed = all(result for _, result in results)
    if all_passed:
        print("\n✓ All tests passed! You should be able to run training.")
        return 0
    else:
        print("\n✗ Some tests failed. Please check the suggestions above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())

