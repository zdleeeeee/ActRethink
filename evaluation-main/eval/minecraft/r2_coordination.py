"""R2-only periodic review; future event-driven variants need not inherit this policy."""
from eval.minecraft.event_coordination import EventCoordinator


class R2Coordinator(EventCoordinator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_sent_monotonic = None

    def request_sent(self, stamp):
        self.last_sent_monotonic = stamp

    def review_due(self):
        return (self.config['mode'] == 'event' and self.last_sent_monotonic is not None
                and self.clock() - self.last_sent_monotonic >= self.config['periodic_check_seconds'])

    def cooling_down(self, tick):
        return not self.review_due() and super().cooling_down(tick)

    def request_key(self, candidate):
        key = super().request_key(candidate)
        return key + (candidate.get('event_id'),) if candidate['source'] == 'periodic_check' else key

    def advance(self, tick, thought):
        self.current_tick = tick
        self.poll()
        if self.review_due() and not self.pending:
            if self.candidate is None:
                self.candidate = {'source':'periodic_check', 'question':'核查当前执行是否仍朝向最终任务推进；必要时修正当前目标或解决执行困难。'}
            self.next_gate_tick = tick
        super().advance(tick, thought)
