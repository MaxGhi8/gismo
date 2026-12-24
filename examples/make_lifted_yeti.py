#!/usr/bin/env python3
"""Extrude the planar Yeti multipatch (domain2d/yeti_mp2.xml) into a 3D slab.

Each TensorBSpline2 patch x(u,v) becomes the TensorBSpline3 patch
(x(u,v), w*H), w in [0,1], with a direction w of the same degree and knot
vector (degree 2, one interior knot) as the native in-plane directions; the
linear map in w is reproduced exactly with coefficients at the Greville
abscissae 0, 1/4, 3/4, 1. Interfaces are not
written: ieti_nn_example recomputes the topology when none is registered.
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = ROOT / 'filedata/domain2d/yeti_mp2.xml'
height = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
out = ROOT / 'filedata/ieti_geom/yeti_lifted3d.xml'

tree = ET.parse(src)
patches = [g for g in tree.getroot() if g.tag == 'Geometry' and g.get('type') == 'TensorBSpline2']
lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<xml>']
wcoords = [0.0, 0.25, 0.75, 1.0]
for gid, g in enumerate(patches):
    kvs = [b.find('KnotVector') for b in g.find('Basis').findall('Basis')]
    coefs = [list(map(float, row.split())) for row in g.find('coefs').text.strip().splitlines()]
    lines.append(f' <Geometry type="TensorBSpline3" id="{gid}">')
    lines.append('  <Basis type="TensorBSplineBasis3">')
    for i, kv in enumerate(kvs):
        lines.append(f'   <Basis type="BSplineBasis" index="{i}">')
        lines.append(f'    <KnotVector degree="{kv.get("degree")}">{kv.text.strip()} </KnotVector>')
        lines.append('   </Basis>')
    lines.append('   <Basis type="BSplineBasis" index="2">')
    lines.append('    <KnotVector degree="2">0 0 0 0.5 1 1 1 </KnotVector>')
    lines.append('   </Basis>')
    lines.append('  </Basis>')
    lines.append('  <coefs geoDim="3">')
    for w in wcoords:
        for x, y in coefs:
            lines.append(f'{x:.12g} {y:.12g} {w * height:.12g} ')
    lines.append('</coefs>')
    lines.append(' </Geometry>')
lines.append(f' <MultiPatch parDim="3" id="{len(patches)}">')
lines.append(f'  <patches type="id_range">0 {len(patches) - 1}</patches>')
lines.append(' </MultiPatch>')
lines.append('</xml>')
out.write_text('\n'.join(lines) + '\n')
print(out, len(patches), 'patches')
