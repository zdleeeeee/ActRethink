"""Episode execution clocks. A missing mode preserves existing realtime runs."""
def validate_timing(config):
    mode = config.get('time_mode', 'realtime')
    if mode not in ('realtime', 'pause'):
        raise ValueError('time_mode must be realtime or pause')
    if mode == 'realtime' and config['task'].get('wall_seconds') is None:
        raise ValueError('realtime requires an explicit wall_seconds budget')
    return mode
