"""等价性测试：WebShop 环境"每进程一个"（verl-agent 原样）与"多个环境共用一个进程和一份数据"（envs_per_worker>1）
在相同种子、相同动作序列下，reset 和每一步的观测、奖励、结束标记、info 必须完全相同。
在服务器上运行：cd ~/pg/verl-agent && python <本文件>
"""
import faulthandler
import os
import sys

import ray

sys.path.insert(0, os.getcwd())
from agent_system.environments.env_package.webshop.envs import WebshopMultiProcessEnv  # noqa: E402

D = 'agent_system/environments/env_package/webshop/webshop/data'
BASE = {'observation_mode': 'text', 'num_products': None, 'human_goals': False, 'graded_reward': True,
        'file_path': os.path.abspath(f'{D}/items_shuffle_1000.json'),
        'attr_path': os.path.abspath(f'{D}/items_ins_v2_1000.json')}


def run(per, env_num=2, group_n=4, steps=6, seed=7):
    print(f'[{per}] 建环境', flush=True)
    env = WebshopMultiProcessEnv(seed=seed, env_num=env_num, group_n=group_n, is_train=True,
                                 resources_per_worker={'num_cpus': 0.1},
                                 env_kwargs={**BASE, 'envs_per_worker': per})
    print(f'[{per}] reset', flush=True)
    obs, infos = env.reset()
    trace = [(obs, [{k: v for k, v in i.items()} for i in infos])]
    for t in range(steps):
        actions = []
        for k, i in enumerate(infos):
            avail = i.get('available_actions') or {}
            if avail.get('has_search_bar'):
                actions.append('search[' + ' '.join(obs[k].split()[-6:]) + ']')
            else:
                clickables = avail.get('clickables') or []
                actions.append(f'click[{clickables[min(1 + t + k % 3, len(clickables) - 1)]}]' if clickables
                               else 'click[back to search]')
        obs, rewards, dones, infos = env.step(actions)
        print(f'[{per}] step {t}', flush=True)
        trace.append((obs, rewards, dones, [dict(i) for i in infos]))
    env.close()
    return trace


if __name__ == '__main__':
    faulthandler.dump_traceback_later(600, repeat=True)   # 卡住时每 10 分钟打印一次各线程的调用栈
    ray.init(num_cpus=8)
    a, b = run(1), run(4)
    assert len(a) == len(b)
    for t, (x, y) in enumerate(zip(a, b)):
        assert x == y, f'第 {t} 步不同'
    n_done = sum(sum(step[2]) for step in a[1:])
    print(f'通过：{len(a) - 1} 步、8 个环境的观测/奖励/结束/info 完全相同（其中 {n_done} 次回合结束）')
