"""Untuned comparisons against saved manual intervals; no boundary optimization."""
import numpy as np
from ..config import utc


def compare_manual(references,label,times,assessed,packets,accepted,spectrum):
    rows=[]
    for reference in references:
        if reference['encounter']!=label:continue
        s,e=utc(reference['start_utc']),utc(reference['end_utc_exclusive'])
        row=dict(row=reference['row'],start_utc=str(s),end_utc_exclusive=str(e))
        full_start=times[0]-np.timedelta64(1,'s');full_end=times[-1]+np.timedelta64(1,'s')
        if s<full_start or e>full_end:
            rows.append(dict(row,status='outside_search',note='Full manual interval not covered; no partial score.'));continue
        use=(times>=s)&(times<e)
        denominator=int(use.sum())
        packet_mask=np.zeros(len(times),bool)
        for p in packets:packet_mask[p['first']:p['stop']]=True
        interval_mask=np.zeros(len(times),bool)
        for r in accepted:interval_mask |= (times>=utc(r['start_utc']))&(times<utc(r['end_utc_exclusive']))
        row.update(status='compared',assessed_fraction=float(assessed[use].mean()),
            packet_overlap_fraction=float((packet_mask&use).sum()/denominator),
            accepted_interval_overlap_fraction=float((interval_mask&use).sum()/denominator))
        if assessed[use].all():
            stats=spectrum(s,e)
            row.update(midpoint_period_s=stats['midpoint_period_s'],peak_period_s=stats['peak_period_s'],
                target_band_reliable=stats['target_band_reliable'])
        else:row['note']='Unassessed samples block an exact-boundary spectrum; overlap still reported.'
        rows.append(row)
    return rows
