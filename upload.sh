set -e
export WANDB_API_KEY="2b87d229a2c0c47b6ef24079e822eaa5030ca437"

# 查找 wandb 命令（优先使用 ragen2 环境中的）
if [ -f "$HOME/miniconda3/envs/ragen2/bin/wandb" ]; then
    WANDB_CMD="$HOME/miniconda3/envs/ragen2/bin/wandb"
elif command -v wandb &> /dev/null; then
    WANDB_CMD="wandb"
else
    echo "错误: 找不到 wandb 命令，请确保已激活 ragen2 环境"
    exit 1
fi

# wandb 配置：entity 和 base_url
# entity 可以从环境变量读取，如果没有则使用默认值
# 如果 404，请检查 entity 是否正确，可以通过以下方式查看：
# 1. 访问 https://wandb.ai/settings 查看你的用户名
# 2. 或者查看你之前成功访问的 wandb URL 中的 entity 部分
WANDB_ENTITY="${WANDB_ENTITY:-1513723035-peking-university}"
# API 地址用于同步数据，Web 地址用于浏览器访问
WANDB_API_URL="${WANDB_API_URL:-https://api.wandb.ai}"
WANDB_WEB_URL="${WANDB_WEB_URL:-https://wandb.ai}"

echo "使用配置:"
echo "  Entity: $WANDB_ENTITY"
echo "  API URL (同步用): $WANDB_API_URL"
echo "  Web URL (访问用): $WANDB_WEB_URL"
echo "  如果 URL 404，请检查 entity 是否正确"
echo ""

# 函数：从离线运行目录获取 URL
get_run_url() {
    local run_dir="$1"
    # 使用环境变量传递参数，避免 heredoc 参数传递问题
    RUN_DIR="$run_dir" WANDB_ENTITY="$WANDB_ENTITY" WANDB_WEB_URL="$WANDB_WEB_URL" WANDB_API_URL="$WANDB_API_URL" python3 << 'PYEOF'
import os
import re
import sys

run_dir = os.environ.get('RUN_DIR', '')
run_id = None
entity = os.environ.get('WANDB_ENTITY', '1513723035-peking-university')
web_url = os.environ.get('WANDB_WEB_URL', 'https://wandb.ai')
api_url = os.environ.get('WANDB_API_URL', 'https://api.wandb.ai')

# 从目录名提取 run ID (格式: offline-run-TIMESTAMP-RUNID)
if run_dir:
    match = re.search(r'offline-run-[^-]+-([a-z0-9]+)$', run_dir)
    if match:
        run_id = match.group(1)

# 方法1: 从 wandb 日志文件中查找 URL（如果之前同步过）
if run_id:
    log_file = os.path.join("wandb", "debug-cli.panchengjun.log")
    if os.path.exists(log_file):
        try:
            with open(log_file, 'r') as f:
                # 从后往前读，找最近的匹配
                lines = f.readlines()
                for line in reversed(lines):
                    if run_id in line and "Syncing:" in line:
                        url_match = re.search(r'Syncing:\s+([^\s]+)', line)
                        if url_match:
                            old_url = url_match.group(1)
                            # 如果是内网地址，转换为公网地址
                            if "10.1.2.7:30080" in old_url:
                                # 从旧 URL 中提取项目名
                                proj_match = re.search(r'/([^/]+)/runs/', old_url)
                                if proj_match:
                                    project_name = proj_match.group(1)
                                    new_url = f"{web_url}/{entity}/{project_name}/runs/{run_id}"
                                    print(new_url)
                                    sys.exit(0)
                            else:
                                # 已经是正确的 URL，直接使用
                                print(old_url)
                                sys.exit(0)
        except:
            pass

    # 方法2: 从 config.yaml 文件中读取项目名（最可靠的方法）
    config_file = os.path.join(run_dir, "files", "config.yaml")
    if os.path.exists(config_file):
        try:
            with open(config_file, 'r') as f:
                content = f.read()
                # 查找 project_name（支持多种格式）
                proj_match = re.search(r'project_name:\s*["\']?([^"\'\s\n]+)', content)
                if proj_match:
                    project_name = proj_match.group(1).strip()
                    # 构建完整 URL（包含 entity）
                    url = f"{web_url}/{entity}/{project_name}/runs/{run_id}"
                    print(url)
                    sys.exit(0)
        except Exception as e:
            pass

    # 方法3: 使用 wandb API 查询（尝试常见项目名）
    try:
        import wandb
        os.environ['WANDB_BASE_URL'] = api_url
        api = wandb.Api()
        common_projects = [
            "ragen_nex_3b_frozen_lake",
            "ragen_nex_3b_frozen_lake_filter_ratio1", 
            "ragen_nex_3b_sokoban",
            "ragen_nex_3b_sokoban_filter_ratio1"
        ]
        for proj in common_projects:
            try:
                run = api.run(f"{entity}/{proj}/{run_id}")
                print(f"{web_url}/{entity}/{proj}/runs/{run_id}")
                sys.exit(0)
            except:
                continue
    except ImportError:
        pass
    except Exception:
        pass

    # 如果都找不到，输出 run ID 供手动查找
    if run_id:
        print(f"Run ID: {run_id}")
PYEOF
}

for run_dir in ./wandb/offline-run-20260315*; do
    if [ -d "$run_dir" ]; then
        echo "正在同步: $run_dir"
        
        # 删除 .synced 文件，强制重新同步到公网服务器
        # 因为之前可能同步到了内网服务器
        run_id=$(basename "$run_dir" | sed 's/.*-\([a-z0-9]*\)$/\1/')
        synced_file="$run_dir/run-${run_id}.wandb.synced"
        if [ -f "$synced_file" ]; then
            echo "  删除旧的同步标记，强制重新同步到公网服务器..."
            rm -f "$synced_file"
        fi
        
        # 临时设置环境变量，强制使用公网 API 地址同步
        # wandb 会优先使用环境变量 WANDB_BASE_URL，覆盖配置文件中的设置
        export WANDB_BASE_URL="$WANDB_API_URL"
        
        echo "  使用 API 地址同步: $WANDB_API_URL"
        
        # 只同步当前指定的 run_dir，不加 --sync-all 避免同步其他 run
        sync_output=$(WANDB_BASE_URL="$WANDB_API_URL" "$WANDB_CMD" sync "$run_dir" 2>&1)
        sync_exit_code=$?
        
        # 过滤掉401错误，但保留其他重要信息
        echo "$sync_output" | grep -v "ERROR Error while calling W&B API: user is not logged in" || true
        
        # 检查同步是否真的成功
        if [ $sync_exit_code -eq 0 ]; then
            # 尝试从输出中提取URL
            run_url=$(echo "$sync_output" | grep -oP 'Syncing: \K[^\s]+' | head -1)
            
            # 如果提取到的是内网地址，转换为公网地址
            if [[ "$run_url" == *"10.1.2.7:30080"* ]]; then
                # 从内网 URL 中提取项目名和 run_id
                project_name=$(echo "$run_url" | grep -oP '/([^/]+)/runs/' | grep -oP '/([^/]+)/' | tr -d '/')
                run_id=$(echo "$run_url" | grep -oP '/runs/([^/]+)' | grep -oP '/runs/(.+)' | cut -d'/' -f3)
                if [ -n "$project_name" ] && [ -n "$run_id" ]; then
                    run_url="${WANDB_WEB_URL}/${WANDB_ENTITY}/${project_name}/runs/${run_id}"
                fi
            fi
            
            # 如果输出中没有 URL，尝试从目录中提取
            if [ -z "$run_url" ]; then
                run_url=$(get_run_url "$run_dir")
            fi
            
            # 提取项目名和 run_id 用于生成所有可能的 URL
            project_name=$(python3 << PYEOF
import os, re
run_dir = "$run_dir"
config_file = os.path.join(run_dir, "files", "config.yaml")
if os.path.exists(config_file):
    with open(config_file, 'r') as f:
        content = f.read()
        proj_match = re.search(r'project_name:\s*["\']?([^"\'\s\n]+)', content)
        if proj_match:
            print(proj_match.group(1).strip())
PYEOF
)
            
            run_id=$(basename "$run_dir" | sed 's/.*-\([a-z0-9]*\)$/\1/')
            
            if [ -n "$run_url" ] && [[ "$run_url" == http* ]]; then
                echo "✓ 同步成功: $run_dir"
                echo "  访问地址: $run_url"
                echo ""
                echo "  如果上述地址无法访问，请尝试以下 URL："
                echo "  - 公网地址: ${WANDB_WEB_URL}/${WANDB_ENTITY}/${project_name}/runs/${run_id}"
                echo "  - 内网地址: http://10.1.2.7:30080/${project_name}/runs/${run_id}"
                echo "  - 项目页面: ${WANDB_WEB_URL}/${WANDB_ENTITY}/${project_name}"
            else
                echo "✓ 同步完成: $run_dir"
                if [ -n "$project_name" ] && [ -n "$run_id" ]; then
                    echo "  尝试以下 URL："
                    echo "  - ${WANDB_WEB_URL}/${WANDB_ENTITY}/${project_name}/runs/${run_id}"
                    echo "  - http://10.1.2.7:30080/${project_name}/runs/${run_id}"
                    echo "  - 项目页面: ${WANDB_WEB_URL}/${WANDB_ENTITY}/${project_name}"
                else
                    if [ -n "$run_url" ]; then
                        echo "  信息: $run_url"
                    fi
                    echo "  (提示: 如果无法访问，请检查 wandb 服务器地址和项目名称)"
                fi
            fi
        else
            echo "✗ 同步失败: $run_dir (退出码: $sync_exit_code)"
            echo "  可稍后使用以下命令重试:"
            echo "  WANDB_BASE_URL=$WANDB_API_URL $WANDB_CMD sync $run_dir --sync-all"
        fi
        echo ""
    fi
done
echo "wandb 日志上传完成！"