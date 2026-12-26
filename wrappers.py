#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import gymnasium as gym

class RestrictActionsWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        # 0=noop, 1=up, 2=right, 3=left, 4=down
        self.valid_actions = [0, 1, 2, 3, 4]
        self.action_space = gym.spaces.Discrete(len(self.valid_actions))
    
    def step(self, action):
        # map restricted action to original action space
        real_action = self.valid_actions[action]
        return self.env.step(real_action)
   
    def reset(self, **kwargs):
        return self.env.reset(**kwargs)


# In[ ]:


class LifeLossWrapper(gym.Wrapper):

    def __init__(self, env, raw_tracker=None, loss = 100):
        super().__init__(env)
        self.loss = loss
   
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        ram = self.env.unwrapped.ale.getRAM()
        self._lives = ram[123]
        
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info['raw_reward'] = reward
        ram = self.env.unwrapped.ale.getRAM()
        current_lives = ram[123]
        
        if current_lives < self._lives:
            reward -= self.loss

        elif terminated or truncated:
            reward -= self.loss
        
        self._lives = current_lives
        
        return obs, reward, terminated, truncated, info


# In[ ]:


class MetricsWrapper(gym.Wrapper):
    """Wrapper that tracks RAM state and calculates metrics"""

    def __init__(self, env, agent='Vanilla', raw_tracker=None):
        super().__init__(env)
        self.agent = agent
        self._reset_trackers()

    def _reset_trackers(self):
        """Initialize all episode counters from the current RAM state"""
        ram = self.env.unwrapped.ale.getRAM()

        # Position tracking
        self.past_x = int(ram[10])
        self.past_y = int(ram[16])
        self.episode_positions = {(self.past_x, self.past_y): 1}  # initial position
        self.episode_steps = 0

        # Pellets and levels
        self.pellets_eaten = 0
        self.past_119 = 0
        self.level_started = False
        self.total_levels_completed = 0

        # Score
        self.past_120 = int(ram[120])
        self.past_121 = int(ram[121])
        self.power_pellets_eaten = 0
        self.ghosts_eaten = 0

        # Rewards
        self.game_reward = 0
        self.drive_reward = 0
        self.extrinsic_reward = 0
        self.like_reward = 0

    def reset(self, **kwargs):
        """Reset episode tracking"""
        obs, info = self.env.reset(**kwargs)
        self._reset_trackers()
        return obs, info

    def step(self, action):
        """Step environment and track metrics"""
        obs, reward, terminated, truncated, info = self.env.step(action)
        ram = self.env.unwrapped.ale.getRAM()

        # ---------------- Position (from RAM) ----------------
        x = int(ram[10])
        y = int(ram[16])

        # Tunnel wrap-around or death/respawn jump: no interpolation
        if abs(x - self.past_x) > 30 or abs(y - self.past_y) > 30:
            path = {(x, y)}
        else:
            step_x = 1 if x >= self.past_x else -1
            path = {(ix, self.past_y)
                    for ix in range(self.past_x, x + step_x, step_x)}
            step_y = 1 if y >= self.past_y else -1
            path |= {(x, iy)
                     for iy in range(self.past_y, y + step_y, step_y)}

        # The starting point was already counted in the previous step
        path.discard((self.past_x, self.past_y))

        for pos in path:
            self.episode_positions[pos] = self.episode_positions.get(pos, 0) + 1

        self.past_x = x
        self.past_y = y

        self.episode_steps += 1

        # ---------------- Pellets and levels ----------------
        current_119 = int(ram[119])
        if current_119 > 0:
            self.level_started = True

        # Level transition: byte resets to 0 AFTER pellets were seen
        if current_119 == 0 and self.level_started:
            self.total_levels_completed += 1
            self.level_started = False

        pellet_delta = max(0, current_119 - self.past_119)
        self.pellets_eaten += pellet_delta
        self.past_119 = current_119

        # ---------------- Score (approximate metrics) ----------------
        current_120 = int(ram[120])
        current_121 = int(ram[121])

        score_now = (current_121 * 160 + current_120) // 16 * 10
        score_prev = (self.past_121 * 160 + self.past_120) // 16 * 10
        delta = score_now - score_prev

        # One power pellet (possibly with a regular pellet)
        if pellet_delta >= 1 and 50 <= delta <= 70:
            self.power_pellets_eaten += 1
        # Ghost + power pellet (must be tested before delta >= 200)
        elif delta == 250:
            self.ghosts_eaten += 1
            self.power_pellets_eaten += 1
        # Ghost (or fruit)
        elif delta >= 200:
            self.ghosts_eaten += 1

        self.past_120 = current_120
        self.past_121 = current_121

        info['R*'] = pellet_delta

        # ---------------- Rewards ----------------
        if self.agent == "Vanilla":
            self.extrinsic_reward += reward  # game reward + penalty
            self.game_reward += info['raw_reward'] / 10
        else:
            self.game_reward += info['game_reward']
            self.drive_reward += info.get('drive_reward', 0.0)
            self.extrinsic_reward += info['extrinsic_reward']
            self.like_reward += info.get('like_reward', 0.0)

        if terminated or truncated:
            info['metrics'] = self.calculate_metrics()

        return obs, reward, terminated, truncated, info

    def calculate_metrics(self):
        """Calculate all metrics for the episode"""
        unique = len(self.episode_positions)
        total_visits = sum(self.episode_positions.values())
        backtrack_rate = 1 - unique / total_visits if total_visits > 0 else 0

        return {
            'lifetime': self.episode_steps,
            'backtracking_rate': backtrack_rate,
            'level_reached': self.total_levels_completed,
            'pellets_eaten': self.pellets_eaten,
            'power_pellets_eaten': self.power_pellets_eaten,
            'ghosts_eaten': self.ghosts_eaten,
            'game_reward': self.game_reward,
            'drive_reward': self.drive_reward,
            'like_reward': self.like_reward,
            'extrinsic_reward': self.extrinsic_reward,
            'dic_positions': self.episode_positions
        }


# In[ ]:


class CombineRewardWrapper(gym.Wrapper):
    def __init__(self, env, agent = 'Hull'):
        super().__init__(env)
        self.agent = agent

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)

        intrinsic_reward = 0        
        intrinsic_reward += info.get('drive_reward',0.0) 
        intrinsic_reward += info.get('like_reward',0.0) 
                
        total = reward + intrinsic_reward

        info["game_reward"] = (info['raw_reward']/10)
        info["extrinsic_reward"] = reward
        info["combined_reward"] = total
        
        return obs, total, term, trunc, info

