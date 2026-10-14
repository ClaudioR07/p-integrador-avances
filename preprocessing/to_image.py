"""Rasterización PNG determinista sin textos ni paquetes externos."""
from pathlib import Path
import struct
import zlib


def fit_y_bounds(signals):
    if not signals or any(len(y) != 2001 for y in signals):
        raise ValueError("Se necesitan señales train de 2001 puntos")
    upper = max(max(y) for y in signals)
    if upper <= 0 or any(min(y) < 0 for y in signals):
        raise ValueError("Esta variante lineal requiere señales no negativas y máximo positivo")
    return [0.0, upper]


def render_png(signal, y_bounds, config):
    if len(signal) != 2001:
        raise ValueError("Señal de dimensión distinta de 2001")
    width, height, margin = config["width"], config["height"], config["margin"]
    if config["line_width"] != 1 or config["scale"] != "linear" or config["x_nm"] != [1450.,1650.]:
        raise ValueError("Representación no implementada")
    lower, upper = y_bounds
    if upper <= lower or min(width,height) <= 2*margin+1:
        raise ValueError("Límites o dimensiones inválidas")
    pixels = bytearray(bytes(config["background_rgb"])*width*height)
    ink = bytes(config["curve_rgb"])
    def point(x, y):
        offset = 3*(y*width+x)
        pixels[offset:offset+3] = ink
    def line(x0,y0,x1,y1):
        dx,dy = abs(x1-x0),-abs(y1-y0)
        sx,sy = (1 if x0<x1 else -1),(1 if y0<y1 else -1)
        error = dx+dy
        while True:
            point(x0,y0)
            if (x0,y0)==(x1,y1):
                break
            twice = 2*error
            if twice >= dy:
                error += dy
                x0 += sx
            if twice <= dx:
                error += dx
                y0 += sy
    previous = None
    for i,value in enumerate(signal):
        x = round(margin+i/2000*(width-1-2*margin))
        proportion = max(0.,min(1.,(value-lower)/(upper-lower)))
        y = round(height-1-margin-proportion*(height-1-2*margin))
        if previous:
            line(*previous,x,y)
        else:
            point(x,y)
        previous = (x,y)
    def chunk(name,payload):
        return struct.pack(">I",len(payload))+name+payload+struct.pack(">I",zlib.crc32(name+payload)&0xffffffff)
    rows = b"".join(b"\x00"+pixels[3*width*r:3*width*(r+1)] for r in range(height))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR",struct.pack(">IIBBBBB",width,height,8,2,0,0,0)) + chunk(b"IDAT",zlib.compress(rows,9)) + chunk(b"IEND",b"")


def write_png(path, signal, y_bounds, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(render_png(signal,y_bounds,config))
