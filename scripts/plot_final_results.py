"""Render reproducible SVG figures from aggregate experiment results."""
from pathlib import Path
import pandas as pd

OUT = Path('docs/results')
COLORS = {'raw':'#427FB9','sigmoid':'#0C8F8A',
          'risk_only':'#427FB9','value_aware':'#D36564'}


def chart(filename, title, xlabel, ylabel, series, xmax, ymax, diagonal=False):
    w, h = 760, 510
    left, top, pw, ph = 78, 70, 635, 335
    x = lambda v: left + float(v) * pw / xmax
    y = lambda v: top + ph - float(v) * ph / ymax
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
             '<rect width="100%" height="100%" fill="#F3F6FA" rx="12"/>',
             f'<text x="24" y="35" font-size="22" font-weight="bold" fill="#142D4E" font-family="Arial">{title}</text>',
             '<g font-family="Arial" font-size="12" fill="#496079">']
    for i in range(6):
        xv, yv = xmax*i/5, ymax*i/5
        parts += [f'<line x1="{x(xv)}" x2="{x(xv)}" y1="{top}" y2="{top+ph}" stroke="#D8E0EA"/>',
                  f'<line x1="{left}" x2="{left+pw}" y1="{y(yv)}" y2="{y(yv)}" stroke="#D8E0EA"/>',
                  f'<text x="{x(xv)}" y="{top+ph+20}" text-anchor="middle">{xv:g}</text>',
                  f'<text x="{left-12}" y="{y(yv)+4}" text-anchor="end">{yv:g}</text>']
    if diagonal:
        parts.append(f'<line x1="{x(0)}" y1="{y(0)}" x2="{x(xmax)}" y2="{y(ymax)}" stroke="#94A3B8" stroke-dasharray="6 5"/>')
    for j,(name, points) in enumerate(series.items()):
        c = COLORS[name]
        coords = ' '.join(f'{x(a):.2f},{y(b):.2f}' for a,b,*_ in points)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{c}" stroke-width="3"/>')
        for a,b,*label in points:
            parts.append(f'<circle cx="{x(a):.2f}" cy="{y(b):.2f}" r="4.5" fill="{c}" stroke="white"/>')
            if label:
                parts.append(f'<text x="{x(a)-6}" y="{y(b)-9}" text-anchor="end" fill="{c}">{label[0]}</text>')
        parts += [f'<rect x="{left+j*230}" y="{h-32}" width="14" height="14" rx="3" fill="{c}"/>',
                  f'<text x="{left+20+j*230}" y="{h-21}">{name.replace("_"," ").title()}</text>']
    parts += [f'<text x="{left+pw/2}" y="{top+ph+43}" text-anchor="middle">{xlabel}</text>',
              f'<text transform="translate(24 {top+ph/2}) rotate(-90)" text-anchor="middle">{ylabel}</text>', '</g></svg>']
    (OUT/filename).write_text('\n'.join(parts), encoding='utf-8')

curve = pd.read_csv(OUT/'reliability_curve.csv')
series = {name:list(zip(g.mean_predicted,g.observed_rate)) for name,g in curve.groupby('model')}
chart('reliability_diagram.svg','Reliability diagram | held-out test',
      'Mean predicted probability','Observed churn rate',series,1,1,True)
policy = pd.read_csv(OUT/'retention_policy_comparison.csv')
series = {name:list(zip(g.capture_rate*100,g.captured_value_proxy,[f'{b:.0%}' for b in g.budget])) for name,g in policy.groupby('policy')}
chart('retention_tradeoffs.svg','Risk capture vs. customer value | fixed quotas',
      'Observed churn captured (%)','Captured relative-value proxy',series,100,50)
print('Two SVG figures saved to docs/results.')
