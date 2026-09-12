"""Lossless standard NPZ output with lower deflate effort, unchanged array bytes."""
import zipfile
import numpy as np

def save_arrays(path,arrays):
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as archive:
        for name,value in arrays.items():
            with archive.open(name+'.npy','w',force_zip64=True) as stream:
                np.lib.format.write_array(stream,np.asanyarray(value),allow_pickle=False)
