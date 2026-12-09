"""Physical-coordinate alignment. No sample-derived axis, extrapolation or latent cache."""
import numpy as np


def axis_values(spec):
    if spec.get('unit') != 'cm^-1' or spec.get('quantity') != 'absorption':
        raise ValueError('IR requires explicit cm^-1 absorption coordinates')
    n=spec['points']; low, high=spec['range']
    if n<2 or not low<high:
        raise ValueError('IR axis must be increasing and contain at least two points')
    return np.linspace(low,high,n,dtype=np.float64)


def validate_alignment(spec):
    axis_values(spec)
    if spec.get('interpolation') != 'linear' or spec.get('extrapolation') != 'error':
        raise ValueError('Only deterministic linear interpolation without extrapolation is supported')


def align_ir(values, source, target):
    validate_alignment(target)
    x,y=axis_values(source),axis_values(target)
    values=np.asarray(values,dtype=np.float32)
    if values.shape!=(1,len(x)) or not np.isfinite(values).all():
        raise ValueError('IR input shape/finiteness does not match source axis')
    if y[0]<x[0]-1e-8 or y[-1]>x[-1]+1e-8:
        raise ValueError('IR alignment would extrapolate outside source coverage')
    if len(x)==len(y) and np.allclose(x,y,rtol=0,atol=1e-10):
        return values.copy()
    return np.interp(y,x,values[0]).astype(np.float32)[None]
