"""Decode old island settings only; obsolete algorithms live in test fixtures.

This is not a cache-compatibility bypass. Source, method, input and file checks
still run before saved decisions or numerical calculations can be reused.
"""


def island_settings(record):
    """Strip retired no-op knobs; reject settings that selected another algorithm."""
    settings = dict(record)
    fixed = {
        'packet_mode': 'islands',
        'peak_rule': 'local',
        'fragment_episodes': True,
        'require_spectral_dominance': True,
    }
    for name, required in fixed.items():
        value = settings.pop(name, required)
        if value != required or type(value) is not type(required):
            raise ValueError(f'Unsupported historical detector setting: {name}={value!r}')
    # Retired knobs are not acceptance conditions in the current detector.
    # A historical decision method still fails the separate method/source checks.
    for name in ('contrast_threshold', 'min_packet_cycles',
                 'min_persistent_cycles', 'min_packet_occupancy', 'island_min_localized_fraction'):
        settings.pop(name, None)
    return settings
