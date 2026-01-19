#!/bin/bash

# 监控脚本：自动重启 train1.sh
# 用法: ./monitor_train1.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="${SCRIPT_DIR}/train1.sh"
LOG_FILE="${SCRIPT_DIR}/monitor_train1.log"

# 确保 train1.sh 存在
if [ ! -f "$TRAIN_SCRIPT" ]; then
    echo "错误: 找不到 $TRAIN_SCRIPT"
    exit 1
fi

# 确保 train1.sh 有执行权限
chmod +x "$TRAIN_SCRIPT"

# 日志函数
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

# 重启等待时间（秒）
RESTART_DELAY=5

# 运行计数
RUN_COUNT=0

log "=========================================="
log "监控脚本启动"
log "监控目标: $TRAIN_SCRIPT"
log "日志文件: $LOG_FILE"
log "=========================================="

# 信号处理：优雅退出
cleanup() {
    log "收到退出信号，正在停止监控..."
    if [ ! -z "$TRAIN_PID" ]; then
        log "正在终止训练进程 (PID: $TRAIN_PID)..."
        kill "$TRAIN_PID" 2>/dev/null || true
        wait "$TRAIN_PID" 2>/dev/null || true
    fi
    log "监控脚本已停止"
    exit 0
}

trap cleanup SIGINT SIGTERM

# 主循环
while true; do
    RUN_COUNT=$((RUN_COUNT + 1))
    log ""
    log "--- 第 $RUN_COUNT 次运行开始 ---"
    
    # 切换到脚本目录
    cd "$SCRIPT_DIR"
    
    # 执行 train1.sh
    log "执行: $TRAIN_SCRIPT"
    bash "$TRAIN_SCRIPT" &
    TRAIN_PID=$!
    log "训练进程 PID: $TRAIN_PID"
    
    # 等待进程结束
    # wait 会等待进程结束，无论进程是正常退出还是因错误（如 BrokenPipeError）退出
    # 当进程退出时，wait 会返回并设置 $? 为进程的退出码
    wait $TRAIN_PID
    EXIT_CODE=$?
    
    log "训练进程已结束，退出码: $EXIT_CODE"
    
    # 如果是非零退出码，记录为错误
    if [ $EXIT_CODE -ne 0 ]; then
        log "警告: 训练进程异常退出（退出码: $EXIT_CODE），将自动重启"
    fi
    
    # 检查是否应该退出（如果用户手动停止）
    if [ $EXIT_CODE -eq 130 ] || [ $EXIT_CODE -eq 143 ]; then
        log "检测到用户中断信号，停止监控"
        break
    fi
    
    # 等待一段时间后重启
    log "等待 ${RESTART_DELAY} 秒后重新启动..."
    sleep $RESTART_DELAY
    
    log "--- 第 $RUN_COUNT 次运行结束 ---"
done

log "监控脚本已退出"

