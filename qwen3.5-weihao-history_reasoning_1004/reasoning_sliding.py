"""History/current-frame layout used by the history reasoning SFT formatter."""
import copy
import re


class ReasoningSlidingHistory:
    """Keep sparse thought rounds and a separate continuous execution segment.

    A distinct nonempty thought ends the segment, including its own frame. Only
    that frame's user/assistant pair joins history; intervening action frames do
    not. Reaching the current-frame limit ends a segment without losing thoughts.
    """

    def __init__(self, history_rounds: int = 15, continuous_limit: int | None = None):
        if history_rounds < 0:
            raise ValueError("history_rounds must be >= 0")
        if continuous_limit is not None and continuous_limit < 1:
            raise ValueError("continuous_limit must be >= 1")
        self.history_rounds = history_rounds
        self.continuous_limit = continuous_limit
        self.reasoning: list[list[dict]] = []
        self.continuous: list[dict] = []
        self.last_reasoning = ""

    @property
    def messages(self) -> list[dict]:
        return [message for pair in self.reasoning for message in pair] + self.continuous

    def clear_continuous(self) -> None:
        self.continuous = []

    def append_turn(self, user_message: dict, reply: str) -> str | None:
        content = reply.removesuffix("<|im_end|>")
        pair = [copy.deepcopy(user_message), {"role": "assistant", "content": content}]
        match = re.search(r"<\|thought_start\|>(.*?)<\|thought_end\|>", content, re.DOTALL)
        thought = " ".join(match.group(1).split()) if match else ""
        self.continuous.extend(pair)
        if thought and thought != self.last_reasoning:
            if self.history_rounds:
                self.reasoning.append(pair)
                self.reasoning = self.reasoning[-self.history_rounds:]
            self.last_reasoning = thought
            self.clear_continuous()
            return "reasoning_new_thought"
        if (self.continuous_limit is not None
                and len(self.continuous) // 2 >= self.continuous_limit):
            self.clear_continuous()
            return "reasoning_cycle"
        return None
