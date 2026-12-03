import os
import json
import yaml
import logging
from typing import Iterable, Tuple
import sys

import alfworld
import alfworld.agents.environment as envs
import alfworld.agents.modules.generic as generic
from alfworld.agents.environment import get_environment

from tasks.base import Task


logger = logging.getLogger("agent_frame")

PREFIXES = {
    "pick_and_place": "put",
    "pick_clean_then_place": "clean",
    "pick_heat_then_place": "heat",
    "pick_cool_then_place": "cool",
    "look_at_obj": "examine",
    "pick_two_obj": "puttwo",
}


class AlfWorldTask(Task):
    """Alfworld task instance."""

    task_name = "alfworld"

    def __init__(
        self,
        game_file: str,
        # env: envs.AlfredTWEnv,
        env,
        obs: str,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.game_file = game_file
        self.observation = obs

        self.env = env

    @classmethod
    def load_tasks(cls, split: str, part_num: int, part_idx: int = -1, batch_size: int = 1) -> Tuple[Iterable[Task], int]:
        # Method 1: Modify configuration data path to switch splits
        def set_split(config, split_name):
            # Use environment variable or fallback to default cache location
            alfworld_cache = os.environ.get('ALFWORLD_CACHE_PATH', os.path.expanduser('~/.cache/alfworld'))

            if split_name == 'train':
                config['dataset']['data_path'] = os.path.join(alfworld_cache, 'json_2.1.1/train')
            elif split_name == 'eval_in_distribution':
                config['dataset']['data_path'] = os.path.join(alfworld_cache, 'json_2.1.1/valid_seen')
            elif split_name == 'eval_out_of_distribution':
                config['dataset']['data_path'] = os.path.join(alfworld_cache, 'json_2.1.1/valid_unseen')
            return config

        # The official package keeps base_config.yaml in its source checkout
        # (usually .../alfworld/configs), while the downloaded games live in
        # ALFWORLD_DATA.  Support those as separate locations.
        if "ALFWORLD_DATA" not in os.environ:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_dir))))
            os.environ["ALFWORLD_DATA"] = os.path.join(project_root, "eval", "alfworld", "eval_agent", "data", "alfworld")
        alfworld_data_path = os.environ["ALFWORLD_DATA"]
        config_path = os.environ.get("ALFWORLD_CONFIG")
        if config_path is None:
            config_path = os.path.join(alfworld_data_path, "base_config.yaml")

        try:
            with open(config_path) as f:
                config = yaml.safe_load(f)
        except (FileNotFoundError, OSError):
            fallback_path = os.path.join(os.path.dirname(__file__), "..", "data", "alfworld", "base_config.yaml")
            with open(fallback_path) as f:
                config = yaml.safe_load(f)

        # base_config.yaml uses $ALFWORLD_DATA placeholders for logic files.
        def expand(value):
            if isinstance(value, dict):
                return {key: expand(item) for key, item in value.items()}
            if isinstance(value, list):
                return [expand(item) for item in value]
            return os.path.expandvars(value) if isinstance(value, str) else value

        config = expand(config)
        
        if split == 'train':
            split = "train"
            N_TASKS = 3321
        elif split == 'dev':
            split = "eval_in_distribution"
            N_TASKS = 140
        elif split == 'test':
            split = "eval_out_of_distribution"
            N_TASKS = 134

        env_type = config['env']['type']

        # 选择你想要的split
        desired_split = split  # 或 'train', 'valid_unseen'
        config = set_split(config, desired_split)

        env_type = config['env']['type']
        env = get_environment(env_type)(config, train_eval='train')  # 这里的train_eval参数可能不是用来指定split的
        env = env.init_env(batch_size=batch_size)

        if part_num > 1:
            assert part_idx != -1
            per_part_num = N_TASKS // part_num + 1
            skip_num = per_part_num * part_idx
            env.skip(skip_num)
            N_TASKS = min(per_part_num, N_TASKS - skip_num)
            split_index = range(skip_num, skip_num + N_TASKS)
        else:
            split_index = range(N_TASKS)

        def generator():
            for idx in split_index:
                obs, info = env.reset()
                obs = "\n".join(obs[0].split("\n\n")[1:])
                game_file = info["extra.gamefile"][0]

                task = cls(
                    task_id=idx,
                    game_file=game_file,
                    env=env,
                    obs=obs,
                )
                # Preserve the commands exposed by TextWorld so live
                # evaluators can ground/check generated actions.
                task.admissible_commands = list(info.get("admissible_commands", [[]])[0])
                yield task

        return generator(), N_TASKS
