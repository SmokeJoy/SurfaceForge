"""Independent two-material curved calibration coupon; not a slicer project."""
from pathlib import Path
import json, zipfile, xml.etree.ElementTree as ET
import numpy as np
import trimesh

OUT = Path(__file__).resolve().parent
# 8 bands, 6 mm each; short ramps at boundaries avoid degenerate interfaces.
X = np.linspace(0, 48, 121)
Y = np.linspace(0, 20, 51)
x,y = np.meshgrid(X,Y,indexing='ij')
outer = 3.2 + 0.8*np.sin(2*np.pi*x/48)
steps = np.arange(1,9)*0.12
thick = np.interp(x, np.ravel(np.column_stack((np.arange(8)*6+0.4,np.arange(1,9)*6-0.4))), np.repeat(steps,2))
interface = outer - thick

def solid(lo,hi):
    n,m=x.shape; count=n*m
    verts=np.concatenate([np.column_stack((x.ravel(),y.ravel(),a.ravel())) for a in (lo,hi)])
    faces=[]
    for i in range(n-1):
        for j in range(m-1):
            a=i*m+j;b=(i+1)*m+j;c=b+1;d=a+1
            faces.extend([(a,c,b),(a,d,c),(a+count,b+count,c+count),(a+count,c+count,d+count)])
    # perimeter CCW in XY; outward side normals
    ring=[i*m for i in range(n)]+[(n-1)*m+j for j in range(1,m)]+[i*m+m-1 for i in range(n-2,-1,-1)]+[j for j in range(m-2,0,-1)]
    for a,b in zip(ring,ring[1:]+ring[:1]):
        faces.extend([(a,b,b+count),(a,b+count,a+count)])
    return trimesh.Trimesh(verts,faces,process=False)

meshes=[solid(np.zeros_like(outer),interface),solid(interface,outer)]
whole=solid(np.zeros_like(outer),outer)
assert all(m.is_watertight and m.is_winding_consistent and m.volume>0 for m in meshes+[whole])
assert np.all(thick>0) and np.all(interface>0)
assert np.allclose(meshes[0].vertices[len(x.ravel()):],meshes[1].vertices[:len(x.ravel())])
assert abs(sum(m.volume for m in meshes)-whole.volume)<1e-8
for name,m in zip(['black_base','white_skin'],meshes):
    m.export(OUT/(name+'.stl'))
# Standard Core 3MF: single assembly, two closed material meshes, common coordinates.
ns='http://schemas.microsoft.com/3dmanufacturing/core/2015/02'
ET.register_namespace('',ns)
def el(parent,tag,**attrs): return ET.SubElement(parent,'{'+ns+'}'+tag,{k:str(v) for k,v in attrs.items()})
model=ET.Element('{'+ns+'}model',{'unit':'millimeter','{http://www.w3.org/XML/1998/namespace}lang':'en-US'})
res=el(model,'resources'); base=el(res,'basematerials',id=1)
el(base,'base',name='Black base',displaycolor='#101010');el(base,'base',name='White skin',displaycolor='#F5F5F5')
for i,(name,m) in enumerate(zip(['Black base','White skin'],meshes)):
    ob=el(res,'object',id=i+2,type='model',name=name,pid=1,pindex=i);mesh=el(ob,'mesh'); vv=el(mesh,'vertices');tt=el(mesh,'triangles')
    for a,b,c in m.vertices: el(vv,'vertex',x=f'{a:.8f}',y=f'{b:.8f}',z=f'{c:.8f}')
    for a,b,c in m.faces: el(tt,'triangle',v1=a,v2=b,v3=c)
ob=el(res,'object',id=4,type='model',name='SurfaceForge curved coupon'); comps=el(ob,'components')
for i in [2,3]:el(comps,'component',objectid=i)
build=el(model,'build');el(build,'item',objectid=4)
with zipfile.ZipFile(OUT/'curved_coupon.3mf','w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('[Content_Types].xml','<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
    z.writestr('_rels/.rels','<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    z.writestr('3D/3dmodel.model',ET.tostring(model,encoding='utf-8',xml_declaration=True))
with zipfile.ZipFile(OUT/'curved_coupon.3mf') as z:
    assert z.testzip() is None
    root=ET.fromstring(z.read('3D/3dmodel.model'))
    assert len(root.findall('.//{'+ns+'}mesh'))==2
report={'dimensions_mm':whole.extents.tolist(),'white_vertical_thickness_mm':steps.round(3).tolist(),'black_min_vertical_thickness_mm':float(interface.min()),'mesh_watertight':[bool(m.is_watertight) for m in meshes],'winding_consistent':[bool(m.is_winding_consistent) for m in meshes],'volumes_mm3':[float(m.volume) for m in meshes],'whole_volume_mm3':float(whole.volume),'volume_residual_mm3':float(sum(m.volume for m in meshes)-whole.volume),'matching_interface_vertices':int(x.size),'zip_xml':'PASS basic integrity; not schema validated','slicer':'NOT RUN','physical_print':'NOT RUN','optical_calibration':'NOT RUN'}
(OUT/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
