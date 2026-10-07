"""Generate Huang-style PSP spectrum, trajectory, and plasma figures."""

__all__=['generate_figure','FigureResult','generate_video','VideoResult',
         'generate_encounter_videos','EncounterBatchResult',
         'identify_two_minute_intervals','DetectionConfig','DetectionResult','finalize_saved']
__all__ += ['render_saved_figure']
__all__ += ['generate_figure5','render_figure5','Figure5Interval','Figure5Settings',
            'Figure5IntervalStatus','Figure5Result','Figure5Config']
__all__ += ['generate_gaussianity','render_gaussianity','GaussianitySettings','GaussianityResult']


def __getattr__(name):
    if name in ('generate_gaussianity','render_gaussianity','GaussianitySettings','GaussianityResult'):
        from .gaussianity import generate_gaussianity, render_gaussianity, GaussianitySettings, GaussianityResult
        return {'generate_gaussianity':generate_gaussianity,'GaussianitySettings':GaussianitySettings,
                'GaussianityResult':GaussianityResult,'render_gaussianity':render_gaussianity}[name]
    if name in ('generate_figure','render_saved_figure','FigureResult'):
        from .synopsis_api import FigureResult, generate_figure, render_saved_figure
        return {'generate_figure':generate_figure,'render_saved_figure':render_saved_figure,'FigureResult':FigureResult}[name]
    if name in ('generate_figure5','render_figure5'):
        from .regression_api import generate_figure5, render_figure5
        return {'generate_figure5':generate_figure5,'render_figure5':render_figure5}[name]
    if name=='Figure5Config':
        from .regression_plotting import Figure5Config
        return Figure5Config
    if name in ('Figure5Interval','Figure5Settings','Figure5IntervalStatus','Figure5Result'):
        from .regression_types import Figure5Interval,Figure5Settings,Figure5IntervalStatus,Figure5Result
        return {'Figure5Interval':Figure5Interval,'Figure5Settings':Figure5Settings,
                'Figure5IntervalStatus':Figure5IntervalStatus,'Figure5Result':Figure5Result}[name]
    if name=='finalize_saved':
        from .detection import finalize_saved
        return finalize_saved
    if name in ('identify_two_minute_intervals','DetectionConfig','DetectionResult'):
        from .detection import identify_two_minute_intervals,DetectionConfig,DetectionResult
        return {'identify_two_minute_intervals':identify_two_minute_intervals,
                'DetectionConfig':DetectionConfig,'DetectionResult':DetectionResult}[name]
    if name in ('generate_encounter_videos','EncounterBatchResult'):
        from .encounters import generate_encounter_videos, EncounterBatchResult
        return {'generate_encounter_videos':generate_encounter_videos,
                'EncounterBatchResult':EncounterBatchResult}[name]
    # Lazy import keeps `python -m oscillation.video` free of runpy warnings.
    if name in ('generate_video','VideoResult'):
        from .video import generate_video, VideoResult
        return {'generate_video':generate_video,'VideoResult':VideoResult}[name]
    raise AttributeError(name)
