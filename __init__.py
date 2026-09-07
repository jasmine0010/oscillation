"""Generate Huang-style PSP spectrum, trajectory, and plasma figures."""
from .api import FigureResult, generate_figure

__all__=['generate_figure','FigureResult','generate_video','VideoResult',
         'generate_encounter_videos','EncounterBatchResult']


def __getattr__(name):
    if name in ('generate_encounter_videos','EncounterBatchResult'):
        from .encounters import generate_encounter_videos, EncounterBatchResult
        return {'generate_encounter_videos':generate_encounter_videos,
                'EncounterBatchResult':EncounterBatchResult}[name]
    # Lazy import keeps `python -m oscillation.video` free of runpy warnings.
    if name in ('generate_video','VideoResult'):
        from .video import generate_video, VideoResult
        return {'generate_video':generate_video,'VideoResult':VideoResult}[name]
    raise AttributeError(name)
