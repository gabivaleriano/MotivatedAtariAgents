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
    
    def __init__(self, env, agent = 'Vanilla', raw_tracker=None):
        super().__init__(env)

        ram = self.env.unwrapped.ale.getRAM()
        
        # Episode tracking
        self.episode_positions = {}
        self.past_x = int(ram[10])
        self.past_y = int(ram[16])
        self.episode_steps = 0
        self.pellets_eaten = 0
        
        # Level tracking
        self.level_started = False
        self.past_119 = 0    
        self.total_levels_completed = 0

        # Score tracking
        self.past_120 = int(ram[120])
        self.past_121 = int(ram[120])
        self.power_pellets_eaten = 0
        self.ghosts_eaten = 0
       
        self.agent = agent        
        self.game_reward = 0
        self.drive_reward = 0 
        self.extrinsic_reward = 0
        self.like_reward = 0
        
    def reset(self, **kwargs):
        """Reset episode tracking"""
        obs, info = self.env.reset(**kwargs)   
        ram = self.env.unwrapped.ale.getRAM()
        
        self.episode_positions = {}
        self.episode_steps = 0
        self.pellets_eaten = 0     
        self.past_119 = 0 
        self.current_episode_level = 0
        self.level_started = False

        self.past_x = int(ram[10])
        self.past_y = int(ram[16])
        self.past_120 = int(ram[120])
        self.past_121 = int(ram[121])
        self.power_pellets_eaten = 0
        self.ghosts_eaten = 0
        self.game_reward = 0 
        self.drive_reward = 0 
        self.like_reward = 0
        self.extrinsic_reward = 0
        self.total_levels_completed = 0
               
        return obs, info
    
    def step(self, action):
        """Step environment and track metrics"""
        obs, reward, terminated, truncated, info = self.env.step(action)
        ram = self.env.unwrapped.ale.getRAM()

        ########################################################################
        # Store position (from RAM)
        x = int(ram[10])
        y = int(ram[16])
        # Check for tunnel wrap-around or death/respawn jump (distance > 30 px)
        if abs(x - self.past_x) > 30 or abs(y - self.past_y) > 30:
            interp_positions = [(x, y)]
        else:
            interp_positions = []
            # Step in +1 or -1 direction depending on movement
            step_x = 1 if x >= self.past_x else -1
            for ix in range(self.past_x, x + step_x, step_x):
                interp_positions.append((ix, self.past_y))
                
            step_y = 1 if y >= self.past_y else -1
            for iy in range(self.past_y, y + step_y, step_y):
                interp_positions.append((x, iy))

        # Deduplicate points within the same step so visit counts stay accurate
        for pos in set(interp_positions):
            self.episode_positions[pos] = self.episode_positions.get(pos, 0) + 1
                    
        # Update past coordinates for the next step
        self.past_x = x
        self.past_y = y

        ############################################################################

        # Increase step
        self.episode_steps += 1

        # Identify current 119 - pellets counter
        current_119 = int(ram[119])
        if current_119 > 0:
            self.level_started = True           

        # level transition: byte resets to 0 AFTER pellets were seen
        if current_119 == 0 and self.level_started:
            self.total_levels_completed += 1  # just keep counting
            self.level_started = False  # wait for next level's pellets

        pellet_delta = max(0, current_119 - self.past_119)   # compute before updating past_119
        self.pellets_eaten += pellet_delta
            
        self.past_119 = current_119

        current_120 = int(ram[120])
        current_121 = int(ram[121])
        
        score_now  = (current_121 * 160 + current_120) // 16 * 10
        score_prev = (self.past_121 * 160 + self.past_120) // 16 * 10
        delta = score_now - score_prev

        # A 200-point delta could be a ghost or a strawberry
        # Metrics are approximations

        # one power pellet or one power pellet and one pellet 
        if pellet_delta >= 1 and 50 <= delta <= 70:     
            self.power_pellets_eaten += 1

        # ghosts (maybe fruits)
        elif delta >= 200:
             self.ghosts_eaten += 1

        # ghost + power pellet
        elif delta == 250:
             self.ghosts_eaten +=1
             self.power_pellets_eaten += 1        
            
        self.past_120 = current_120
        self.past_121 = current_121

        info['R*'] = pellet_delta

        # if agent == vanila info does not contain drive_reward
        if self.agent == "Vanilla":
            self.extrinsic_reward += reward # extrinsic = game reward + penalty
            self.game_reward += (info['raw_reward']/10)
                
        # else, it has passed through combine rewards        
        else:
            self.game_reward += info['game_reward']
            self.drive_reward += info.get('drive_reward',0.0)
            self.extrinsic_reward += info['extrinsic_reward']
            self.like_reward += info.get('like_reward',0.0)  
        
        # Calculate metrics at episode end
        if terminated or truncated:            
            metrics = self.calculate_metrics()  
            info['metrics'] = metrics
        
        return obs, reward, terminated, truncated, info       


    def calculate_metrics(self):
        """Calculate all metrics for the episode"""
       
        # 4. Backtracking Rate        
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

