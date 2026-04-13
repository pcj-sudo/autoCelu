set -ex

# 等待当前 frozen_lake_analyze2_round2.log 对应的脚本跑完（检测 analyze1.sh 的 bash 进程）
echo "Waiting for current analyze1.sh to finish..."
while pgrep -f "train1_3B_frozen_lake_analyze1.sh" > /dev/null 2>&1; do
    sleep 60
    echo "$(date): still waiting for analyze1.sh to finish..."
done
echo "$(date): analyze1.sh finished, starting repeat experiments"

# 跑两轮重复实验
cd /gpfs/users/panchengjun/RAGEN2
bash /gpfs/users/panchengjun/RAGEN2/train1_3B_frozen_lake_analyze2_repeat.sh
