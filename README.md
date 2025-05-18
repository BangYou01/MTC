# MTC: Maximum Total Correlation Reinforcement Learning

This is an original PyTorch implementation of MTC from Maximum Total Correlation Reinforcement Learning.

## Install dependencies
These instructions were tested in Ubuntu with version 20.04.
```shell
conda create --name mtc python=3.8  
conda activate mtc  
conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=11.3 -c pytorch  
conda install tensorboard  
pip install mujoco==2.3.7  
pip install dm_control==1.0.9    
pip install git+https://github.com/denisyarats/dmc2gym.git   
pip install gym==0.22.0
pip install numpy==1.23.5
pip install absl_py==1.4.0  
pip install joblib==1.2.0
pip install Pillow==9.4.0
pip install termcolor
pip install experiment-launcher==1.3
pip install scikit-image==0.19.3 
pip install kornia==0.6.8 
```

## Evaluations on DMC tasks
The performance of MTC on the Walker Run task can be obtained by running `bash script.sh` from the root of this directory. The script.sh file contains the following commands, which can be modified to test MTC on different environments.
```shell
python3 train.py --domain_name walker \
                 --task_name run \
                 --results_dir ./logs \
                 --seed 0 \
                 --eval_freq 20000 \
                 --num_train_steps 1000000 \
                 --kl_constraint -7.0 \
                 --action_constraint 0.000001 \
                 --batch_size 256 \
                 --alg_name tcsac-sa3 \
                 --detach_feat True 
```

## Visualization
The policy can be saved by setting the Flag save_model to True: '--save_model True'.

The learning progress can be observed by running the following line:
```shell
tensorboard --logdir ./logs --port 6006
```
and then opening browser with 'localhost:6006'.

