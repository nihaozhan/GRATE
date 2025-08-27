import ray
import numpy as np
import os
import torch
from model import PolicyNet
# from model import PolicyNet
from runner import RLRunner
from parameter import *

NUM_TEST = 200

# if not os.path.exists(test_gifs_path):
    # os.makedirs(test_gifs_path)

def run_test():

    device = torch.device('cuda') if USE_GPU_GLOBAL_TEST else torch.device('cpu')
    global_network = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM).to(device)

    if device == 'cuda':
        checkpoint = torch.load(f'{model_path}/checkpoint.pth')
    else:
        checkpoint = torch.load(f'{model_path}/checkpoint.pth', map_location = torch.device('cpu'))

    global_network.load_state_dict(checkpoint['policy_model'])

    meta_agents = [RLRunner.remote(i, test=True) for i in range(NUM_META_AGENT)]
    weights_set = []
    weights = global_network.state_dict()
    weights_set.append(weights)
    curr_test = 0

    episode_number_list = []
    dist_history = []

    job_list = []
    for i, meta_agent in enumerate(meta_agents):
        job_list.append(meta_agent.job.remote(weights_set, curr_test))
        curr_test += 1

    try:
        while len(dist_history) < curr_test:
            done_id, job_list = ray.wait(job_list)
            done_jobs = ray.get(done_id)

            for job in done_jobs:
                _, metrics, info = job
                episode_number_list.append(info['episode_number'])
                dist_history.append(metrics['travel_dist'])
            if curr_test < NUM_TEST:
                job_list.append(meta_agents[info['id']].job.remote(weights_set, curr_test))
                curr_test += 1

        print('|#Total test:', NUM_TEST)
        print('|#Average length:', np.array(dist_history).mean())
        print('|#Length std:', np.array(dist_history).std())

    except KeyboardInterrupt:
        print("CTRL_C pressed. Killing remote workers")
        for a in meta_agents:
            ray.kill(a)


if __name__ == '__main__':
    ray.init()
    for i in range(1):
        run_test()
