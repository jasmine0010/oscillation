"""PyCWT-identical CWT with one input FFT and bounded reusable filter plans."""
from functools import lru_cache
from threading import RLock
import numpy as np
import pycwt
from pycwt.helpers import fft,fft_kwargs

_PLAN_LOCK=RLock()

@lru_cache(maxsize=2)
def _plan(n0,dt,dj,batch_size):
    mother=pycwt.Morlet(6)
    s0=2*dt/mother.flambda()
    count=int(np.round(np.log2(n0*dt/s0)/dj))+1
    scales=s0*2**(np.arange(count)*dj)
    frequencies=1/(mother.flambda()*scales)
    # Match the old explicit-frequencies call, including its scale round trip.
    scales=1/(mother.flambda()*frequencies)
    n=(fft_kwargs(np.empty(n0)) or {}).get('n',n0)
    angular=2*np.pi*fft.fftfreq(n,dt)
    coi=n0/2-np.abs(np.arange(0,n0)-(n0-1)/2)
    coi=mother.flambda()*mother.coi()*dt*coi
    banks=[]
    for start in range(0,count,batch_size):
        sj=scales[start:start+batch_size,None]
        weights=(sj*angular[1]*n)**.5*np.conjugate(mother.psi_ft(sj*angular))
        weights.flags.writeable=False
        scale_view=scales[start:start+batch_size];frequency_view=frequencies[start:start+batch_size]
        scale_view.flags.writeable=False;frequency_view.flags.writeable=False
        banks.append((weights,scale_view,frequency_view))
    scales.flags.writeable=False;frequencies.flags.writeable=False;coi.flags.writeable=False
    return n,coi,tuple(banks)

def cwt_batches(component,dt,dj=1/12,batch_size=8):
    # A small shared plan cache holds typical four/eight-hour transforms.
    # The lock prevents duplicate large plan construction in concurrent windows.
    with _PLAN_LOCK:n,coi,banks=_plan(len(component),dt,dj,batch_size)
    signal_ft=fft.fft(component,**fft_kwargs(component))
    if len(signal_ft)!=n:raise RuntimeError('PyCWT FFT padding changed during a calculation.')
    for weights,scales,frequencies in banks:
        w=fft.ifft(signal_ft*weights,axis=1,**fft_kwargs(signal_ft,overwrite_x=True))
        selected=~np.isnan(w).all(axis=1)
        if np.any(selected) and not np.all(selected):
            yield w[selected,:len(component)],scales[selected],frequencies[selected],coi
        else:yield w[:,:len(component)],scales,frequencies,coi
