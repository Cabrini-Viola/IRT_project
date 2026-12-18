"""Generate the 'hand above a table in a factory' scene.

Object: a cube (locked to yaw, or free with friction) or a hexagonal bolt head
(built in, or imported from an STL; the hex is always locked to yaw).
Writes demo/assets/hand/manipulate_block_touch_sensors_<tag>.xml
"""
import argparse, os, re, sys
import mujoco
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cube_utils import cube_model_path, ASSETS

ENV = "HandManipulateBlockRotateXYZ_ContinuousTouchSensors-v1"
STOCK_MOUNT = '<body name="robot0:hand mount" pos="1 1.25 0.15" euler="1.5708 0 3.14159">'
STOCK_OBJ = '<body name="object" pos="1 0.87 0.2">'
STOCK_TGT = '<body name="target" pos="1 0.87 0.2">'
CX, CY = 1.0, 0.87  # object and table centre in the world frame

p = argparse.ArgumentParser()
p.add_argument("--cube-size", type=float, default=2.5, help="cube: 2.5 = stock block")
p.add_argument("--shape", choices=["cube", "hex"], default="cube")
p.add_argument("--hex-across", type=float, default=4.0, help="built-in hex: width across flats, cm")
p.add_argument("--hex-height", type=float, default=2.5, help="built-in hex: height, cm")
p.add_argument("--mesh", default=None, help="STL of the head (bolt axis = Z); implies --shape hex")
p.add_argument("--mesh-scale", type=float, default=0.001, help="0.001 if the STL is in mm")
p.add_argument("--mount-pos", default="1 0.87 0.55", help="x y z of the forearm mount")
p.add_argument("--mount-euler", default="3.14159 0 0", help="3.14159 0 0 = fingers pointing down")
p.add_argument("--palm-height", type=float, default=None, help="cm from the table to the palm body")
p.add_argument("--table-height", type=float, default=75.0, help="cm from the factory floor to the table top")
p.add_argument("--plain", action="store_true", help="no table or factory (floor at the table height)")
p.add_argument("--free-cube", action="store_true", help="cube is a free body resting on the table (with friction)")
p.add_argument("--damping", type=float, default=0.01, help="hinge damping (locked object only)")
p.add_argument("--frictionloss", type=float, default=0.0, help="hinge friction loss (locked object only)")
p.add_argument("--mu-table", type=float, default=0.5, help="sliding friction, table <-> free cube")
p.add_argument("--mu-cube", type=float, default=1.0, help="sliding friction on the free cube's faces (hand <-> cube)")
p.add_argument("--mass", type=float, default=None, help="hex head: mass in grams (default: density 567 kg/m3)")
p.add_argument("--torsional", type=float, default=0.005, help="torsional friction coefficient (length units)")
p.add_argument("--rolling", type=float, default=0.0001, help="rolling friction coefficient")
p.add_argument("--tag", default="ws", help="name suffix of the generated files")
args = p.parse_args()
if args.mesh:
    args.shape = "hex"


def stl_bounds(path, scale):
    """Corners (min, max) of an STL file, in metres. Reads binary and ASCII STL."""
    raw = open(path, "rb").read()
    n = int(np.frombuffer(raw[80:84], dtype="<u4")[0])
    if 84 + 50 * n == len(raw):  # binary STL
        dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        pts = np.frombuffer(raw[84:], dtype=dt, count=n)["v"].reshape(-1, 3).astype(float)
    else:  # ASCII STL
        pts = np.array([[float(x) for x in l.split()[1:4]]
                        for l in raw.decode().splitlines() if l.strip().startswith("vertex")])
    pts = pts * scale
    return pts.min(0), pts.max(0)


hand_dir = os.path.join(ASSETS, "hand")
half = args.cube_size / 100.0          # cube: half side; hex: half height
_off, _lo, _hi = (0.0, 0.0, 0.0), None, None
if args.shape == "hex":
    half = args.hex_height / 200.0
    if args.mesh:
        args.mesh = os.path.abspath(args.mesh)
        _lo, _hi = stl_bounds(args.mesh, args.mesh_scale)
        _off = tuple(float(v) for v in -(_lo + _hi) / 2)   # move the mesh centre to the hinge axis
        half = float((_hi[2] - _lo[2]) / 2)
        print(f"imported head: {[round(1000 * float(v), 1) for v in (_hi - _lo)]} mm (x, y, z), "
              f"shifted by {[round(1000 * v, 1) for v in _off]} mm to centre it")

scene_stock = open(cube_model_path(ENV, args.cube_size)).read()
robot_stock = open(os.path.join(hand_dir, "robot_touch_sensors_92.xml")).read()
assert "robot_touch_sensors_92.xml" in scene_stock and STOCK_MOUNT in robot_stock

SKY = ('<texture name="ws:sky" type="skybox" builtin="gradient" rgb1="0.30 0.32 0.36" '
       'rgb2="0.08 0.09 0.11" width="512" height="512"></texture>')
ASSET = ('<texture name="ws:floor_tex" type="2d" builtin="checker" rgb1="0.33 0.35 0.38" '
         'rgb2="0.27 0.29 0.32" width="256" height="256" mark="edge" markrgb="0.2 0.22 0.25"></texture>\n'
         '<material name="ws:floor_mat" texture="ws:floor_tex" texrepeat="12 12" reflectance="0.15"></material>\n')


def geom(name, kind, pos, size, rgba, collide=False, euler=None, friction=None):
    extra = "" if collide else ' contype="0" conaffinity="0"'
    if euler:
        extra += f' euler="{euler}"'
    if friction:
        extra += f' friction="{friction}"'
    return (f'<geom name="{name}" type="{kind}" pos="{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}" '
            f'size="{size}" rgba="{rgba}"{extra}></geom>\n')


def factory_xml(th):
    fz = -th  # factory floor height; the table top is at z = 0
    R, H = 2.2, 3.0  # half-width of the room, wall height
    g = []
    g.append(geom("table_top", "box", (CX, CY, -0.02), "0.45 0.35 0.02", "0.62 0.64 0.67 1", collide=True,
                  friction=f"{args.mu_table} {args.torsional} {args.rolling}"))
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        g.append(geom(f"table_leg{i}", "box", (CX + sx * 0.41, CY + sy * 0.31, (fz - 0.04) / 2),
                      f"0.03 0.03 {(th - 0.04) / 2:.3f}", "0.18 0.19 0.21 1"))
    g.append(f'<geom name="factory_floor" type="plane" pos="{CX} {CY} {fz}" size="{R} {R} 0.1" '
             f'material="ws:floor_mat" condim="3"></geom>\n')
    wall, mid = "0.46 0.48 0.52 1", fz + H / 2
    g.append(geom("wall_back", "box", (CX, CY - R, mid), f"{R} 0.05 {H / 2}", wall))
    g.append(geom("wall_front", "box", (CX, CY + R, mid), f"{R} 0.05 {H / 2}", wall))
    g.append(geom("wall_left", "box", (CX - R, CY, mid), f"0.05 {R} {H / 2}", wall))
    g.append(geom("wall_right", "box", (CX + R, CY, mid), f"0.05 {R} {H / 2}", wall))
    yel = "0.95 0.75 0.05 1"
    g.append(geom("stripe_back", "box", (CX, CY - R + 0.06, fz + 0.15), f"{R} 0.01 0.12", yel))
    g.append(geom("stripe_front", "box", (CX, CY + R - 0.06, fz + 0.15), f"{R} 0.01 0.12", yel))
    g.append(geom("stripe_left", "box", (CX - R + 0.06, CY, fz + 0.15), f"0.01 {R} 0.12", yel))
    g.append(geom("stripe_right", "box", (CX + R - 0.06, CY, fz + 0.15), f"0.01 {R} 0.12", yel))
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        g.append(geom(f"column{i}", "cylinder", (CX + sx * (R - 0.25), CY + sy * (R - 0.25), mid),
                      f"0.15 {H / 2}", "0.25 0.30 0.40 1"))
    yb = CY - R + 0.55
    g.append(geom("machine1", "box", (CX - 1.2, yb, fz + 0.7), "0.5 0.5 0.7", "0.20 0.38 0.62 1"))
    g.append(geom("panel1", "box", (CX - 1.2, yb + 0.51, fz + 1.0), "0.25 0.01 0.18", "0.05 0.06 0.07 1"))
    g.append(geom("light1g", "cylinder", (CX - 1.35, yb, fz + 1.45), "0.04 0.04", "0.1 0.9 0.2 1"))
    g.append(geom("light1r", "cylinder", (CX - 1.05, yb, fz + 1.45), "0.04 0.04", "0.9 0.1 0.1 1"))
    g.append(geom("machine2", "box", (CX + 1.2, yb, fz + 0.6), "0.6 0.5 0.6", "0.85 0.35 0.10 1"))
    g.append(geom("panel2", "box", (CX + 1.2, yb + 0.51, fz + 0.9), "0.3 0.01 0.15", "0.05 0.06 0.07 1"))
    g.append(geom("pipe0", "cylinder", (CX, CY - R + 0.25, fz + 2.4), f"0.06 {R}", "0.6 0.62 0.65 1",
                  euler="0 1.5708 0"))
    cx = CX + R - 0.6
    g.append(geom("conv_base", "box", (cx, CY, fz + 0.2), "0.25 1.3 0.2", "0.20 0.21 0.24 1"))
    g.append(geom("conv_belt", "box", (cx, CY, fz + 0.45), "0.3 1.4 0.05", "0.08 0.08 0.09 1"))
    g.append(geom("conv_rail0", "box", (cx - 0.32, CY, fz + 0.55), "0.02 1.4 0.1", yel))
    g.append(geom("conv_rail1", "box", (cx + 0.32, CY, fz + 0.55), "0.02 1.4 0.1", yel))
    for i, k in enumerate((-0.8, 0.0, 0.7)):
        g.append(geom(f"crate{i}", "box", (cx, CY + k, fz + 0.60), "0.1 0.1 0.1", "0.70 0.55 0.35 1"))
    for i, (px, py, sx, sy) in enumerate(((0, 0.7, 0.75, 0.015), (0, -0.7, 0.75, 0.015),
                                          (0.75, 0, 0.015, 0.7), (-0.75, 0, 0.015, 0.7))):
        g.append(geom(f"floor_line{i}", "box", (CX + px, CY + py, fz + 0.003), f"{sx} {sy} 0.003", yel))
    return "".join(g)


def add_factory(scene):
    th = args.table_height / 100.0
    for fname in ("shared.xml", "shared_asset.xml"):  # dark skybox, in our own copies only
        text = open(os.path.join(hand_dir, fname)).read()
        new, n = re.subn(r'<texture[^>]*type="skybox"[^>]*>(\s*</texture>)?', SKY, text)
        if n:
            ws = fname.replace(".xml", "_ws.xml")
            open(os.path.join(hand_dir, ws), "w").write(new)
            assert f'file="{fname}"' in scene
            scene = scene.replace(f'file="{fname}"', f'file="{ws}"')
            print(f"skybox replaced (found in {fname})")
    scene, n = re.subn(r'(<include file="shared_asset[^"]*"></include>)',
                       lambda m: m.group(1) + "\n" + ASSET, scene, count=1)
    assert n == 1, "asset include not found"
    assert re.search(r'<geom name="floor0"[^>]*></geom>', scene), "floor0 geom not found"
    scene = re.sub(r'<geom name="floor0"[^>]*></geom>', "@@FACTORY@@", scene)
    return scene.replace("@@FACTORY@@", factory_xml(th))


def hexify(scene):
    """Replace the cube by a hexagonal head (and its target ghost)."""
    import math
    if args.mesh:
        s = args.mesh_scale
        mesh = f'<mesh name="ws:hex" file="{args.mesh}" scale="{s} {s} {s}"></mesh>'
        R, h = float((_hi[0] - _lo[0]) / 2), half
    else:
        R = args.hex_across / 100.0 / math.sqrt(3)   # corner radius
        h = args.hex_height / 200.0                   # half height
        pts = [(R * math.cos(math.radians(60 * k)), R * math.sin(math.radians(60 * k))) for k in range(6)]
        verts = " ".join(f"{x:.5f} {y:.5f} {z:.5f}" for z in (-h, h) for x, y in pts)
        mesh = f'<mesh name="ws:hex" vertex="{verts}"></mesh>'
    scene, n = re.subn(r'(<include file="shared_asset[^"]*"></include>)',
                       lambda m: m.group(1) + "\n" + mesh, scene, count=1)
    assert n == 1, "asset include not found"
    pos = f'pos="{_off[0]:.5f} {_off[1]:.5f} {_off[2]:.5f}"'
    mark = (f'<geom name="hex_mark" type="box" pos="{R / 2:.4f} 0 {h + 0.0005:.4f}" '
            f'size="{R / 2:.4f} 0.002 0.0005" rgba="0.9 0.1 0.1 1" contype="0" conaffinity="0" mass="0"></geom>')
    dens = f'mass="{args.mass / 1000:.5f}"' if args.mass else 'density="567"'
    fric = f' friction="{args.mu_cube} {args.torsional} {args.rolling}"' if args.free_cube else ""
    obj = (f'<geom name="object" type="mesh" mesh="ws:hex" {pos} rgba="0.72 0.74 0.78 1" '
           f'condim="4" {dens}{fric}></geom>' + mark)
    scene, n = re.subn(r'<geom name="object" type="box"[^>]*></geom>', lambda m: obj, scene)
    assert n == 1, "object geom not found"
    scene, n = re.subn(r'<geom name="object_hidden"[^>]*></geom>', "", scene)
    assert n == 1, "object_hidden geom not found"
    scene, n = re.subn(r'<geom name="target" type="box"[^>]*></geom>',
                       f'<geom name="target" type="mesh" mesh="ws:hex" {pos} rgba="0.2 0.9 0.2 0.25" '
                       'group="2" contype="0" conaffinity="0"></geom>', scene)
    assert n == 1, "target geom not found"
    return scene


scene_base = scene_stock.replace("robot_touch_sensors_92.xml", f"robot_touch_sensors_92_{args.tag}.xml")
for stock, name in ((STOCK_OBJ, "object"), (STOCK_TGT, "target")):
    assert stock in scene_base, f"{name} body not found"
    scene_base = scene_base.replace(stock, f'<body name="{name}" pos="1 0.87 {half:.4f}">')

if args.shape == "hex":
    scene_base = hexify(scene_base)

if args.free_cube:
    # free body: the cube's own faces carry the hand<->cube friction, the table pair is set below
    if args.shape == "cube":
        scene_base, n = re.subn(r'<geom name="object" type="box"',
                                f'<geom name="object" friction="{args.mu_cube} {args.torsional} {args.rolling}" type="box"',
                                scene_base)
        assert n == 1, "cube geom not found"
    old = f'<body name="object" pos="1 0.87 {half:.4f}">'
    scene_base = scene_base.replace(old, f'<body name="object" pos="1 0.87 {half + 0.0005:.4f}">')
else:
    joint = (f'<joint name="object:yaw" type="hinge" axis="0 0 1" '
             f'damping="{args.damping}" frictionloss="{args.frictionloss}"></joint>')
    scene_base, n = re.subn(r'<joint name="object:joint"[^>]*>(\s*</joint>)?', joint, scene_base)
    assert n == 1, "object:joint not found in the scene XML"
    old = f'<body name="object" pos="1 0.87 {half:.4f}">'
    assert old in scene_base
    scene_base = scene_base.replace(old, f'<body name="object" pos="1 0.87 {half + 0.001:.4f}">')

if not args.plain:
    scene_base = add_factory(scene_base)
    if args.free_cube:  # explicit table<->cube contact so its friction is independent of the hand's
        pair = (f'<contact><pair geom1="table_top" geom2="object" condim="4" '
                f'friction="{args.mu_table} {args.mu_table} {args.torsional} {args.rolling} {args.rolling}">'
                f'</pair></contact>\n')
        i = scene_base.rindex("</mujoco>")
        scene_base = scene_base[:i] + pair + scene_base[i:]


def write(mount_pos):
    out = os.path.join(hand_dir, f"manipulate_block_touch_sensors_{args.tag}.xml")
    open(out, "w").write(scene_base)
    new = f'<body name="robot0:hand mount" pos="{mount_pos}" euler="{args.mount_euler}">'
    open(os.path.join(hand_dir, f"robot_touch_sensors_92_{args.tag}.xml"), "w").write(
        robot_stock.replace(STOCK_MOUNT, new))
    return out


mp = [float(v) for v in args.mount_pos.split()]
out_scene = write(" ".join(f"{v:.4f}" for v in mp))
if args.palm_height is not None:
    m = mujoco.MjModel.from_xml_path(out_scene)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    pid = next((i for i in range(m.nbody)
                if "palm" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "")), None)
    assert pid is not None, "no body with 'palm' in its name"
    mp[2] += args.palm_height / 100.0 - d.xpos[pid][2]
    out_scene = write(" ".join(f"{v:.4f}" for v in mp))
    print(f"palm body placed {args.palm_height} cm above the table (mount z = {mp[2]:.4f})")
if args.shape == "hex":
    what = "hex head from STL" if args.mesh else f"hex head {args.hex_across} x {args.hex_height} cm"
    if args.free_cube:
        mode = (f"{what}, FREE body, mass {args.mass or 'density 567'} g, mu table {args.mu_table}, "
                f"mu head/hand {args.mu_cube}")
    else:
        mode = f"{what}, locked to yaw (damping {args.damping}, frictionloss {args.frictionloss})"
elif args.free_cube:
    mode = (f"FREE cube, mu table {args.mu_table}, mu cube/hand {args.mu_cube}, "
            f"torsional {args.torsional}, rolling {args.rolling}")
else:
    mode = f"cube locked to yaw (damping {args.damping}, frictionloss {args.frictionloss})"
print(mode)
print("wrote", out_scene)