import numpy as np
def civil(nday=24, lat=51.0, doy0=344):
    out=[]
    for d in range(nday):
        n=doy0+d+0.5
        g=2*np.pi/365*(n-1)
        eot=229.18*(0.000075+0.001868*np.cos(g)-0.032077*np.sin(g)-0.014615*np.cos(2*g)-0.040849*np.sin(2*g))
        dec=0.006918-0.399912*np.cos(g)+0.070257*np.sin(g)-0.006758*np.cos(2*g)+0.000907*np.sin(2*g)-0.002697*np.cos(3*g)+0.00148*np.sin(3*g)
        phi=np.radians(lat)
        ch=(np.sin(np.radians(-6))-np.sin(phi)*np.sin(dec))/(np.cos(phi)*np.cos(dec))
        H=np.degrees(np.arccos(ch))
        noon=720-eot
        out.append((d*86400+(noon-4*H)*60, d*86400+(noon+4*H)*60))
    return np.array(out)
