"""Draw the reconstructed PARI serves alongside the source pixel tracks."""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .physics import _advance
from .serve_fit import project

INK = '#142D41'
MUTED = '#4F6877'
FLIGHT = '#007F75'
NET = '#C34338'
LAND = '#B26600'
GRID = '#CEDDE2'
WHITE = '#FFFFFF'
WIDTH, HEADER, ROW = 1570, 232, 224
SCALE = 2


@lru_cache(maxsize=None)
def _font(size, bold):
    names = ['Arial Bold.ttf' if bold else 'Arial.ttf',
             'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf']
    for name in names:
        for folder in ('/System/Library/Fonts/Supplemental', '/usr/share/fonts/truetype/dejavu', ''):
            try:
                return ImageFont.truetype(str(Path(folder)/name), size*SCALE)
            except OSError:
                continue
    raise OSError('Install a Cyrillic font (Arial or DejaVu Sans)')


def _time(t):
    seconds, tenths = divmod(round(t*10), 10)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f'{hours}:{minutes:02}:{seconds:02},{tenths}'


def _xyz(flight, time):
    return _advance(flight['position'], flight['velocity'],
                    time-flight['start'], flight['drag'])[0]


def _scale(point):
    return tuple(round(v*SCALE) for v in point)


def chart(report):
    flights = sorted(report['flights'], key=lambda f: f['start'])
    if not flights:
        raise ValueError('No service flights in report')
    trajectories = [[_xyz(f, t) for t in np.linspace(f['start'], f['end'], 100)]
                    for f in flights]
    ceiling = max(2, math.ceil(max(z for track in trajectories for x, y, z in track)))
    footer = HEADER+len(flights)*ROW
    height = footer+112
    im = Image.new('RGB', (WIDTH*SCALE, height*SCALE), WHITE)
    draw = ImageDraw.Draw(im)

    def label(x, y, text, size=20, color=INK, bold=False, anchor='lm'):
        draw.text(_scale((x, y)), text, fill=color, font=_font(size, bold), anchor=anchor)

    def line(points, color=GRID, width=1):
        draw.line([_scale(p) for p in points], fill=color, width=round(SCALE*width), joint='curve')

    def rect(x, y, w, h, fill, outline=None):
        draw.rectangle(_scale((x, y, x+w, y+h)), fill=fill, outline=outline, width=SCALE)

    def mark(point, radius, fill, outline=None, width=1):
        x, y = point
        draw.ellipse(_scale((x-radius, y-radius, x+radius, y+radius)),
                     fill=fill, outline=outline, width=round(SCALE*width))

    def diamond(point):
        x, y = point
        draw.polygon([_scale(p) for p in ((x, y-8), (x+8, y), (x, y+8), (x-8, y))],
                     fill=LAND, outline=WHITE, width=SCALE)

    def arrow(a, b):
        x, y = b
        angle = math.atan2(y-a[1], x-a[0])
        dx, dy = math.cos(angle), math.sin(angle)
        vertices = [(x+8*dx, y+8*dy), (x-7*dx+7*dy, y-7*dy-7*dx),
                    (x-7*dx-7*dy, y-7*dy+7*dx)]
        draw.polygon([_scale(p) for p in vertices], fill=FLIGHT)

    label(44, 43, 'SWOOSH   /   PARI PADEL', 21, FLIGHT, True)
    label(44, 96, 'Восстановленные траектории подач', 46, INK, True)
    label(1525, 96, 'По одной камере трансляции', 24, MUTED, anchor='rm')
    line([(46, 155), (84, 155)], FLIGHT, 5)
    arrow((46, 155), (68, 155))
    label(96, 155, 'Модель полёта', 22)
    diamond((353, 155))
    label(374, 155, 'Прогноз отскока', 22)
    line([(620, 155), (658, 155)], NET, 5)
    label(671, 155, 'Падение у сетки', 22)
    for x in (963, 977, 991):
        mark((x, 155), 4, INK)
    label(1005, 155, 'Наблюдения на кадрах трансляции', 22)
    rect(0, 190, WIDTH, 42, INK)
    for x, title in ((44, 'Попытка  /  Время'), (334, 'Сверху  ·  Корт 20 × 10 м'),
                     (810, 'Высота мяча, м'), (1230, 'Кадр 960 × 540')):
        label(x, 210, title, 20, WHITE, True)

    for i, (f, arc) in enumerate(zip(flights, trajectories), 1):
        top = HEADER+(i-1)*ROW
        if i % 2 == 0:
            rect(0, top, WIDTH, ROW, '#F5F9FA')
        line([(44, top), (1526, top)])
        drops = [xyz for t, xyz in f.get('net_drop', [])]
        crossing = f.get('crossing_t')
        bounce = f.get('bounce_t')
        label(44, top+35, f'{i:02}', 33, INK, True)
        label(108, top+35, _time(f['start']), 25, INK)
        side = 'С ближней стороны' if arc[0][1] < 10 else 'С дальней стороны'
        label(44, top+77, side, 23, INK, True)
        if drops:
            label(44, top+108, 'У сетки', 21, NET)
        elif crossing is not None:
            label(44, top+108, 'Через сетку', 21, FLIGHT)
        else:
            label(44, top+108, 'Трек прервался', 21, MUTED)
        label(44, top+155, f"Точек в модели   {f['inliers']} / {len(f['pixels'])}", 19, MUTED)
        error = f"{f['rmse']:.2f}".replace('.', ',')
        label(44, top+184, f'Ошибка   {error} пикс.', 19, MUTED)

        # Both views share the same longitudinal scale. The near end is left.
        x0, y0, x1 = 334, top+17, 810
        def plan(p):
            return x0+p[1]*19, y0+p[0]*19

        def profile(p):
            return x1+p[1]*19, top+174-p[2]*144/ceiling

        rect(x0, y0, 380, 190, '#DFEFEE', '#8AAEAE')
        for d in (3.05, 16.95):
            line([plan((0, d)), plan((10, d))], '#94B8B8', 1.5)
        line([plan((5, 3.05)), plan((5, 16.95))], '#94B8B8', 1.5)
        line([plan((0, 10)), plan((10, 10))], MUTED, 3)

        for z in range(ceiling+1):
            a, b = profile((0, 0, z)), profile((0, 20, z))
            line([a, b], GRID, 1.5)
            label(x1-13, a[1], str(z), 17, MUTED, anchor='rm')
        for y in (0, 5, 10, 15, 20):
            a, b = profile((0, y, 0)), profile((0, y, ceiling))
            line([a, b], GRID)
            label(a[0], a[1]+24, f'{y} м' if y == 20 else str(y), 17, MUTED, anchor='mm')
        line([profile((0, 10, 0)), profile((0, 10, .88))], MUTED, 5)

        for view in (plan, profile):
            line([view(p) for p in arc], FLIGHT, 4)
            mark(view(arc[0]), 5, FLIGHT, WHITE)
            arrow(view(arc[32]), view(arc[34]))
            if drops:
                line([view(p) for p in drops], NET, 5)
                mark(view(drops[0]), 5, NET, WHITE)
            elif bounce is not None:
                # The model tail past the last observation is a forecast.
                a, b = view(arc[-1]), view(_xyz(f, bounce))
                line([a, b], LAND, 2)
                diamond(b)

        # Plot the input pixels directly. No metric coordinates are measured.
        left, upper, scale = 1230, top+30, .30
        rect(left, upper, 960*scale, 540*scale, WHITE, GRID)
        def camera(uv):
            return left+uv[0]*scale, upper+uv[1]*scale

        line([camera(p) for p in project(arc)], FLIGHT, 2.5)
        for t, u, v in f['pixels']:
            mark(camera((u, v)), 3.2, INK, WHITE, .7)

    rect(0, footer, WIDTH, 112, '#EAF1F4')
    label(44, footer+34, 'Ближняя к камере сторона корта слева, дальняя справа. Кружок отмечает начало траектории, стрелка — направление полёта.', 21)
    label(44, footer+73, 'Положение в метрах и высота рассчитаны по видео. Ошибка показывает среднеквадратичное отклонение модели на кадре.', 20, MUTED)
    return im.resize((WIDTH, height), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recovery', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    chart(json.loads(args.recovery.read_text(encoding='utf-8'))).save(args.output)


if __name__ == '__main__':
    main()
