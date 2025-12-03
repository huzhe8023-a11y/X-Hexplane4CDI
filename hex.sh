#!/bin/bash
#SBATCH --nodes=1
#SBATCH --time=100:00:00
#SBATCH --partition=v100
#SBATCH --output=logs/%j-%x.txt
#SBATCH --job-name=cxdi
#SBATCH --mem-per-cpu=80G   # memory per cpu-core
echo -n "This script is running on "
hostname

module load Anaconda3
#module load GCCcore/9.2.0
source activate /home/zhehu123/.conda/envs/hexplane
cd /data/staff/tomograms/users/zhehu/Hex_3DTa

/home/zhehu123/.conda/envs/hexplane/bin/python3 main.py config=XMPI.yaml





