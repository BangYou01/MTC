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

