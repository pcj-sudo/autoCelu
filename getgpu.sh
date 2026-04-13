export GPU_NUMS=8
/gpfs/envs/miniconda3/envs/xtuner/bin/northjob \
create \
--job-name "pcj-train2" \
--job-type bash \
--nproc-per-node ${GPU_NUMS} \
--gpu-per-node ${GPU_NUMS} \
--nnodes 1 \
--k8s-priority 3 \
--k8s-no-reclaim \
--k8s-queue qiji \
--k8s-namespace qiji \
--k8s-images harbor.local.clusters/bp/weaver-trainer:v1.1.0.post1 \
--workspace /gpfs/users/panchengjun \
sleep inf