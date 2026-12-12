"""Blender 5.3 / Cycles. Standalone explanatory render. Dimensions in metres."""
import bpy, sys, math, numpy as np
from mathutils import Vector
from pathlib import Path
from math import pi, sin,cos
A=Path(__file__).resolve().parent
preview='--preview' in sys.argv
bpy.ops.wm.read_factory_settings(use_empty=True)
S=bpy.context.scene
S.render.engine='CYCLES';S.cycles.samples=6 if preview else 24;S.cycles.max_bounces=3
S.cycles.seed=62573211;S.cycles.use_denoising=False
S.render.resolution_x=2600;S.render.resolution_y=1050;S.render.resolution_percentage=42 if preview else 100
S.render.image_settings.file_format='PNG';S.render.image_settings.color_mode='RGB'
S.render.threads_mode='FIXED';S.render.threads=7
S.world=bpy.data.worlds.new('Vacuum');S.world.color=(.001,.0015,.003)
S.world.use_nodes=True
S.world.node_tree.nodes.get('Background').inputs[0].default_value=(.00001,.00001,.00001,1)
S.view_settings.view_transform='AgX';S.view_settings.exposure=.25
def mat(n,c,m=.1,r=.5,noise=None):
 a=bpy.data.materials.new(n);a.use_nodes=True
 nodes=a.node_tree.nodes;links=a.node_tree.links
 p=nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*c,1);p.inputs['Metallic'].default_value=m;p.inputs['Roughness'].default_value=r
 if noise:
    tex=nodes.new('ShaderNodeTexCoord');N=nodes.new('ShaderNodeTexNoise');N.inputs['Scale'].default_value=noise[0];N.inputs['Detail'].default_value=6;N.inputs['Roughness'].default_value=.7
    links.new(tex.outputs['Object'],N.inputs['Vector'])
    bump=nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=noise[1];bump.inputs['Distance'].default_value=noise[2]
    links.new(N.outputs['Fac'],bump.inputs['Height']);links.new(bump.outputs['Normal'],p.inputs['Normal'])
    ramp=nodes.new('ShaderNodeValToRGB')
    for idx,val in enumerate([.4,1.45]):
        ramp.color_ramp.elements[idx].position=(.25,.75)[idx];ramp.color_ramp.elements[idx].color=(*[min(1,v*val) for v in c],1)
    links.new(N.outputs['Fac'],ramp.inputs['Fac']);links.new(ramp.outputs[0],p.inputs['Base Color'])
 return a
soil=mat('Regolith',(.142,.14,.137),0,.96,(.68,.34,.48))
foil=mat('Thermal blanket',(.87,.42,.083),.73,.36,(12,.62,.035))
silver=mat('Aluminium',(.62,.64,.65),.67,.28)
warm=mat('Thermal white',(.79,.79,.75),.06,.44,(25,.21,.004))
black=mat('Carbon',(.019,.022,.025),.27,.44)
glass=mat('Optical glass',(.018,.065,.105),.68,.115)
solar=mat('Blue cells',(.027,.055,.115),.50,.29)
bronze=mat('Honeycomb',(.48,.235,.05),.63,.37)
root=bpy.data.objects.new('Illustrative robotic lander',None);S.collection.objects.link(root)
def finish(m,b=0):
 o=bpy.context.object;o.data.materials.append(m);o.parent=root
 if b:
    e=o.modifiers.new('Edge','BEVEL');e.width=b;e.segments=2
 return o
def cube(loc,size,m,b=.01):
 bpy.ops.mesh.primitive_cube_add(size=1,location=loc)
 o=finish(m,b);o.dimensions=size
 return o
def disk(loc,r,dep,m,n=40,r2=None):
 bpy.ops.mesh.primitive_cone_add(vertices=n,radius1=r,radius2=r if r2 is None else r2,depth=dep,location=loc)
 return finish(m,.004)
def rod(a,b,r,m,n=14):
 a,b=Vector(a),Vector(b);d=b-a
 o=disk((a+b)/2,r,d.length,m,n);o.rotation_euler=d.to_track_quat('Z','Y').to_euler()
 return o
def ball(p,r,m):
 bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=12,radius=r,location=p)
 o=finish(m)
 for po in o.data.polygons:po.use_smooth=True
 return o
def polar(th,r,z):return Vector((cos(th)*r,sin(th)*r,z))
for z in [-.52,.54]:disk((0,0,z),1.29,.09,silver,8)
disk((0,0,0),1.255,1.03,foil,8)
for j in range(8):
 t=j*pi/4
 rod(polar(t,1.25,-.51),polar(t,1.25,.54),.026,black)
 for z in (-.45,.44):rod(polar(t,1.25,z),polar(t+pi/4,1.25,z),.012,bronze)
 if j%2==0:
    o=cube(polar(t+pi/8,1.185,.04),(.64,.084,.61),warm);o.rotation_euler.z=t+pi/8-pi/2
    for z in np.arange(-.19,.32,.075):
        rod(polar(t+pi/8-.212,1.265,z),polar(t+pi/8+.212,1.265,z),.012,silver)
for j in range(4):
 t=j*pi/2+pi/4
 end=polar(t,2.26,-1.69)
 for off in [-.34,.34]:
    rod(polar(t+off,1.14,-.46),polar(t,1.93,-1.2),.036,silver)
 rod(polar(t,1.18,.30),end,.062,silver)
 rod(polar(t,1.23,.195),polar(t,1.62,-.53),.087,foil)
 rod(polar(t,1.65,-.575),polar(t,1.87,-.97),.075,black)
 disk(end,.282,.083,bronze,32,.17)
 ball(end+Vector((0,0,.046)),.078,silver)
 disk(polar(t,.79,-.73),.212,.39,black,32,.103)
 disk(polar(t,.79,-.913),.219,.025,silver,32)
 disk(polar(t,.79,-.931),.201,.021,black,32)
 ball(polar(t,.68,.54),.304,foil)
for x in (-1,1):
 rod((x*.86,0,.31),(x*1.67,0,.31),.063,silver)
 for y in [-.53,.53]:
    rod((x*1.55,y,.31),(x*3.22,y,.31),.024,silver)
 cube((x*2.38,0,.31),(1.67,1.16,.042),silver)
 for j in range(10):
    for k in range(6):
        cube((x*(1.65+j*.162),-.46+.184*k,.34),(.154,.174,.012),solar,.004)
 for xx in [1.56,2.38,3.20]:rod((x*xx,-.57,.352),(x*xx,.57,.352),.012,warm)
cube((0,0,.69),(1.28,1.06,.24),warm)
cube((.13,-1.21,-.14),(.52,.25,.40),black)
for x in (0,.25):
 rod((x,-1.33,-.17),(x,-1.46,-.17),.102,silver,32);rod((x,-1.46,-.17),(x,-1.48,-.17),.085,glass,32)
for x in [-.51,.48]:
 rod((x,.1,.8),(x,.1,1.81),.016,silver)
 ball((x,.1,1.83),.034,warm)
rod((0,0,.7),(0,0,1.07),.09,black)
for r in range(12):
 rr=.48*(r+1)/12
 disk((0,0,1.075+.55*rr**2),rr,.015,warm,48)
for a in [0,2*pi/3,4*pi/3]:rod(polar(a,.46,1.20),(0,0,1.49),.008,black)
disk((0,0,1.49),.046,.10,silver,20)
root.location=(-3.15,0,186);root.rotation_euler=(.115,-.19,.24)
f=np.load(A/'surface.npz')
step=2 if preview else 1
xx,yy=np.meshgrid(f['x'][::step],f['y'][::step]);zz=f['z'][::step,::step]
mask=(np.abs(xx)<(yy*.85+100))&(yy>-55)
iy,ix=np.where(mask[:-1,:-1])
ids=np.arange(xx.size,dtype=np.int32).reshape(xx.shape)
ixs=ids[iy,ix]
quad=np.stack([ixs,ixs+1,ixs+1+xx.shape[1],ixs+xx.shape[1]],1).astype('i4')
verts=np.stack([xx,yy,zz],-1).reshape(-1,3).astype('f4')
me=bpy.data.meshes.new('Analytic crater field');me.vertices.add(len(verts));me.vertices.foreach_set('co',verts.ravel())
me.loops.add(quad.size);me.loops.foreach_set('vertex_index',quad.ravel());me.polygons.add(len(quad));me.polygons.foreach_set('loop_start',np.arange(0,quad.size,4,dtype='i4'));me.polygons.foreach_set('use_smooth',np.ones(len(quad),dtype=bool));me.update()
ob=bpy.data.objects.new('Model surface',me);S.collection.objects.link(ob);me.materials.append(soil)
def light(name,pos,power,deg):
 bpy.ops.object.light_add(type='SUN',location=(0,0,195))
 o=bpy.context.object;o.name=name;o.data.energy=power;o.data.angle=math.radians(deg)
 o.rotation_euler=Vector(pos).to_track_quat('Z','Y').to_euler()
light('Low elevation Sun',(-.85,-.31,.205),8.5,.53)
light('Approximate surface fill',(.13,-.4,-1),.37,100)
bpy.ops.object.camera_add(location=(0,-19,189.2))
cam=bpy.context.object;cam.data.lens=37;cam.data.clip_end=50000;cam.data.clip_start=.08
cam.rotation_euler=Vector((0,1,-.157)).to_track_quat('-Z','Y').to_euler()
S.camera=cam;S.render.filepath=str(A/('draft.png' if preview else 'descent.png'))
bpy.ops.render.render(write_still=True)
