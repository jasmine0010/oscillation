"""Validated UTC interval and output configuration."""
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

PROJECT = Path(__file__).resolve().parent.parent


def utc(value):
    """Accept ISO strings, datetime, or numpy.datetime64; naive times mean UTC."""
    if isinstance(value, np.datetime64):
        result = value.astype('datetime64[ns]')
    else:
        if isinstance(value, str):
            value = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
        if not isinstance(value, datetime):
            raise TypeError('Times must be ISO strings, datetime, or numpy.datetime64.')
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        result = np.datetime64(value, 'ns')
    if np.isnat(result):
        raise ValueError('Times cannot be NaT.')
    return result


@dataclass(frozen=True)
class Config:
    start: np.datetime64
    end: np.datetime64
    output_dir: Path
    data_dir: Path
    context_padding_seconds: int
    trajectory_padding_seconds: int
    formats: tuple
    offline: bool
    beta_convention: str
    paper_limits: bool
    label: str
    trajectory_start_override: object = None
    trajectory_end_override: object = None
    reference_override: object = None
    magnetic_product: str = 'full'

    @property
    def duration_seconds(self):
        return float((self.end-self.start)/np.timedelta64(1, 's'))

    @property
    def context_start(self):
        return self.start-np.timedelta64(self.context_padding_seconds,'s')

    @property
    def context_end(self):
        return self.end+np.timedelta64(self.context_padding_seconds,'s')

    @property
    def trajectory_start(self):
        if self.trajectory_start_override is not None:
            return self.trajectory_start_override
        return self.start-np.timedelta64(self.trajectory_padding_seconds,'s')

    @property
    def trajectory_end(self):
        if self.trajectory_end_override is not None:
            return self.trajectory_end_override
        return self.end+np.timedelta64(self.trajectory_padding_seconds,'s')

    @property
    def reference(self):
        if self.reference_override is not None:
            return self.reference_override
        day=self.start.astype('datetime64[D]').astype('datetime64[ns]')
        index=int(np.ceil((self.trajectory_start-day)/np.timedelta64(8,'h')))
        candidate=day+np.timedelta64(index*8,'h')
        return candidate if candidate<self.trajectory_end else self.start

    @property
    def day(self):
        return self.context_start.astype('datetime64[D]').astype('datetime64[ns]')

    def hours(self, t):
        return (t-self.day)/np.timedelta64(1,'h')


def make_config(start, end, output_dir=None, data_dir=None, context_padding_hours=None,
                trajectory_padding_hours=20, formats=('png','pdf','svg'), offline=False,
                beta_convention='author', paper_limits=None, label=None, magnetic_product='full'):
    start,end=utc(start),utc(end)
    if magnetic_product == 'reduced':
        raise ValueError('Reduced MAG cannot support anti-aliased 8 Hz spectra; use full or auto.')
    if magnetic_product not in ('auto','reduced','full'):
        raise ValueError("magnetic_product must be 'auto', 'reduced', or 'full'.")
    duration=float((end-start)/np.timedelta64(1,'s'))
    if duration < 300:
        raise ValueError('The end must be at least five minutes after the start.')
    # Five-second UTC boundaries also align 0.5 s spectra and 2 s display blocks
    # when the total context duration is rounded below (no silently truncated bins).
    if any(int(t.astype('int64')) % 5_000_000_000 for t in (start,end)):
        raise ValueError('Start and end must lie on five-second UTC boundaries.')
    padding=duration/2 if context_padding_hours is None else float(context_padding_hours)*3600
    if not np.isfinite(padding) or padding<0:
        raise ValueError('Context padding must be finite and nonnegative.')
    padding=int(np.ceil(padding/10)*10)
    trajectory_padding=float(trajectory_padding_hours)*3600
    if padding<0 or not np.isfinite(trajectory_padding) or trajectory_padding<0:
        raise ValueError('Context padding and trajectory padding must be nonnegative.')
    trajectory_padding=int(np.ceil(trajectory_padding/60)*60)
    if (duration+2*padding)%2:
        raise ValueError('Interval length must be an even number of seconds for the 2 s scalogram.')
    formats=(formats,) if isinstance(formats,str) else tuple(formats)
    if not formats or any(f not in ('png','pdf','svg') for f in formats):
        raise ValueError('formats must contain png, pdf, and/or svg.')
    if beta_convention not in ('author','cdf'):
        raise ValueError("beta_convention must be 'author' or 'cdf'.")
    paper=start==utc('2023-09-27T14:45') and end==utc('2023-09-27T18:45')
    slug=str(start.astype('datetime64[s]')).replace(':','').replace('-','')+'_'+str(end.astype('datetime64[s]')).replace(':','').replace('-','')
    return Config(start,end,Path(output_dir).resolve() if output_dir else PROJECT/'output'/slug,
                  Path(data_dir).resolve() if data_dir else PROJECT/'data',padding,
                  trajectory_padding,formats,bool(offline),beta_convention,
                  bool(paper) if paper_limits is None else bool(paper_limits),
                  ('E17' if paper else 'PSP') if label is None else str(label),magnetic_product=magnetic_product)
