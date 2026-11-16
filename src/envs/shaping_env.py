import random


class MultiplayerPigEnvWithShaping:
    def __init__(self, target_score=100, reward_stop=5):
        self.target_score = target_score
        self.reward_stop = reward_stop  # Die Zwischenbelohnung (Reward Shaping)
        self.reset()

    def reset(self):
        self.agent_score = 0
        self.opp_score = 0
        self.round_points = 0
        self.done = False
        return (self.agent_score, self.opp_score, self.round_points)

    def step(self, action):
        reward = 0
        if action == "ROLL":
            dice = random.randint(1, 6)
            if dice == 1:
                self.round_points = 0
                # Nach einer 1 ist der Zug zu Ende -> Gegner ist am Zug
                opp_won, self.done = self._opp_turn()
                if opp_won:
                    reward = -1.0
            else:
                self.round_points += dice
        elif action == "HOLD":
            self.agent_score += self.round_points
            self.round_points = 0

            if self.agent_score >= self.target_score:
                reward = 1.0  # Sieg
                self.done = True
            else:
                # REWARD SHAPING: Agent bekommt sofort einen kleinen Bonus fürs Sichern
                reward = self.reward_stop / 100.0

                # Danach zieht der Gegner
                opp_won, self.done = self._opp_turn()
                if opp_won:
                    reward = -1.0

        return (self.agent_score, self.opp_score, self.round_points), reward, self.done

    def _opp_turn(self):
        # Simulierter Standard Hold-at-20 Gegner
        opp_turn = 0
        while opp_turn < 20 and self.opp_score + opp_turn < self.target_score:
            dice = random.randint(1, 6)
            if dice == 1:
                opp_turn = 0
                break
            opp_turn += dice
        self.opp_score += opp_turn

        if self.opp_score >= self.target_score:
            return True, True  # Gegner hat gewonnen
        return False, False