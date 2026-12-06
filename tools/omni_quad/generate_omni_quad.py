#!/usr/bin/env python3
"""
Generate Gazebo Harmonic SDF models of the omnidirectional quadrotor with
dual-axes gimballed rotors (J. Cristobal, MASc thesis, TMU 2025):

  omni_dat : dual-axes tilt (DAT), 4 motors + 8 servos (eta and beta per rotor)
  omni_sat : the SAME DAT hardware run in single-axis mode: the lateral (beta)
             axis is locked at 0 and only the 4 eta servos are driven.

Geometry, visuals and mass properties of the gimbal come from the DAT CAD
parts (models/omni_dat/meshes/*.stl, millimetres):
  clamp_square_3_v22.stl  base clamp (Fig 3.2.1)        -> fixed to the arm
  first_dof_2_v8.stl      rotating platform ring (3.2.2) -> eta joint
  second_dof_v16.stl      rotating platform sphere (3.2.3) -> beta joint
Each part's volume, centroid and inertia are integrated from its mesh, then
scaled with one effective print density so the gimbal totals the thesis BOM
mass (160 g, table 3.2).

All other numbers are in P with their source. "ESTIMATE" marks values that are
not in the thesis or the CAD. Edit P, then re-run:
    python3 tools/omni_quad/generate_omni_quad.py

Conventions (thesis Ch. 4, eq. 4.6 and 4.8):
  * Model frame is FLU (x forward, y left, z up).
  * Rotor frame R_i = Rz(psi_i), x_R along the arm (outward), y_R lateral.
    psi = 315, 135, 45, 225 deg for thesis rotors 1..4 = PX4 motors 1..4
    (front-right, rear-left, front-left, rear-right).
  * Thrust in R_i: f = T [-sin(beta), cos(beta) sin(eta), cos(beta) cos(eta)].
    eta: ring about the arm axis, beta: sphere about the lateral axis.
    Joint axes are -x_R (eta) and -y_R (beta) so that a positive command gives
    the thesis' positive angle.
  * Servo topics (PX4 gz_bridge, /model/<name>/servo_k):
      servo_0..3 -> eta_1..4 (SIM_GZ_SV_FUNC1..4, thesis "servos 1-4")
      servo_4..7 -> beta_1..4 (SIM_GZ_SV_FUNC5..8, thesis "servos 5-8", DAT only)
  * CAD part frame: x lateral, y along the arm (outward), z up. The clamp's arm
    bore axis is x=0, z=-60 mm, the bore ends at y=-45 mm, and the gimbal
    centre (where both tilt axes meet) is (0, 65, 0) mm.
"""

import math
import os
import re
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.normpath(os.path.join(HERE, '..', '..', 'models'))
MESHES = os.path.join(MODELS, 'omni_dat', 'meshes')

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
P = dict(
    # --- Frame: Holybro X500 V2 (thesis sec. 3.1) ---------------------------
    arm_z=0.024,              # m, arm tube centreline above base_link origin (x500_base model)
    # Holybro X500 V2 frame CAD (Holybro STEP, converted by x500_step_to_mesh.py into
    # meshes/x500v2_frame.stl + x500v2_frame_parts.json; mesh origin = bottom-plate underside centre)
    frame_tube_axis_z=0.016,  # m, arm tube axis above the mesh origin (CAD)
    arm_end_radius=0.22915,   # m, end of the 162 mm carbon arm tube from the frame centre (CAD)
    m_frame=0.610,            # kg, structural frame (table 3.2). CAD parts without the motor mounts,
                              #    weighted by the material densities below, scaled to this mass.
    frame_density={           # g/cm^3, relative weights for the CAD parts (by part-name prefix)
        'carbon': 1.55, 'nylon': 1.30, 'foam': 0.12, 'steel': 7.85, 'alu': 2.70, 'pcb': 1.90,
    },
    # Electronics and battery (table 3.2), placed on the frame parts that carry them (ESTIMATE positions)
    payload=[  # name, kg, centre (x, y, z above mesh origin) m, box size m
        ('battery 4S',        0.500, (0.000, 0.0, -0.0660), (0.140, 0.045, 0.035)),  # under battery pad
        ('flight computer',   0.175, (-0.099, 0.0, -0.0430), (0.090, 0.060, 0.030)), # rear platform plate
        ('flight controller', 0.040, (0.000, 0.0, 0.0395), (0.045, 0.045, 0.015)),   # top plate
        ('communications',    0.030, (-0.050, 0.0, 0.0400), (0.040, 0.030, 0.015)),  # top plate
        ('misc (ESCs, wiring, PM)', 0.170, (0.000, 0.0, 0.0160), (0.120, 0.120, 0.025)),  # between plates
    ],

    # --- Propulsion: 2216-920KV + 1045 prop, 75 g per rotor (table 3.2) -----
    m_motor=0.062, m_prop=0.013, prop_diam=0.254,
    motor_r=0.014, motor_h=0.026,
    # Thesis Fig. 6.8, experimental: 8.5 N and 0.123 N m at 8750 rpm
    kT=1.02e-5,               # N/(rad/s)^2
    kQ_over_kT=0.0145,        # m
    max_rot_vel=1100.0,       # rad/s (~12.3 N per rotor; thesis: 13 N static at 100 %)
    tau_up=0.0125, tau_down=0.025,

    # --- Servo: SAVOX SV-1232MG (thesis sec. 3.3) ----------------------------
    m_servo=0.023, servo_box=(0.012, 0.023, 0.0273),
    servo_torque=0.49,        # N m (5.0 kg cm at 7.4 V)
    servo_speed=20.94,        # rad/s
    servo_kp=1.0,             # N m/rad, sim servo loop (~90 rad/s bandwidth on ~1.2e-4 kg m^2)
    servo_kd=0.023,           # N m s/rad, = stall torque / no-load speed
    servo_ki=2.0,             # N m/(rad s)
    servo_imax=0.2,           # N m, integrator clamp

    # --- DAT gimbal ----------------------------------------------------------
    m_gimbal=0.160,           # kg per gimbal incl. both servos (table 3.2)
    m_hardware=0.016,         # kg, ESTIMATE 2x 606ZZ bearing + 2x horn adaptor (Fig 3.2.9/10)
    platform_volume=5.0e-6,   # m^3, ESTIMATE rotor platform (Fig 3.2.4, no CAD supplied)
    platform_h=0.004,         # m, ESTIMATE rotor platform thickness
    limit_deg=45.0,           # deg, +/-45 on both axes (thesis sec. 3.2.2 / 6.2.2.1)
    # CAD reference points (mm, clamp part frame)
    cad_gimbal_centre=(0.0, 65.0, 0.0),
    cad_bore_axis_z=-60.0,
    cad_bore_end_y=-45.0,
    cad_servo1_centre=(0.0, 17.0, -5.0),   # servo pocket in the clamp (y 4..30 mm)
    cad_ring_centre=(0.0, 29.81, 0.0),     # ring part frame, fitted to its outer circle
    cad_sphere_centre=(17.5, 0.0, 0.0),    # sphere part frame, fitted (radius 21 mm)
    cad_sphere_top=15.0,                   # mm, flat motor seat on top of the sphere
)

PSI_DEG = [315.0, 135.0, 45.0, 225.0]      # thesis eq. 4.6, PX4 motor order
SPIN = ['ccw', 'ccw', 'cw', 'cw']          # thesis: Omega_1,2 > 0, Omega_3,4 < 0

# ---------------------------------------------------------------------------
# Mesh mass properties
# ---------------------------------------------------------------------------


def load_stl(path):
    d = open(path, 'rb').read()
    n = struct.unpack('<I', d[80:84])[0]
    a = np.frombuffer(d[84:84 + 50 * n], dtype=np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')]), count=n)
    return a['v'].reshape(-1, 3, 3).astype(float) * 1e-3   # mm -> m


def mesh_props(T):
    """Volume, centroid and inertia/density about the centroid (signed tetrahedra)."""
    v0, v1, v2 = T[:, 0], T[:, 1], T[:, 2]
    dv = np.einsum('ij,ij->i', v0, np.cross(v1, v2)) / 6
    V = dv.sum()
    c = (dv[:, None] * (v0 + v1 + v2) / 4).sum(0) / V
    S = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            S[i, j] = (dv * (2 * (v0[:, i] * v0[:, j] + v1[:, i] * v1[:, j] + v2[:, i] * v2[:, j])
                             + v0[:, i] * v1[:, j] + v1[:, i] * v0[:, j] + v0[:, i] * v2[:, j]
                             + v2[:, i] * v0[:, j] + v1[:, i] * v2[:, j] + v2[:, i] * v1[:, j])).sum() / 20
    S -= V * np.outer(c, c)
    return V, c, np.trace(S) * np.eye(3) - S


PARTS = {k: mesh_props(load_stl(os.path.join(MESHES, f))) for k, f in
         (('clamp', 'clamp_square_3_v22.stl'), ('ring', 'first_dof_2_v8.stl'), ('sphere', 'second_dof_v16.stl'))}
PRINTED_VOLUME = sum(p[0] for p in PARTS.values()) + P['platform_volume']
PRINTED_MASS = P['m_gimbal'] - 2 * P['m_servo'] - P['m_hardware']
RHO = PRINTED_MASS / PRINTED_VOLUME     # effective density of the printed PAHT-CF parts


FRAME_MATERIAL = [   # part-name prefix -> material (X500 STEP part names)
    (('TOP-PLATE', 'BOTTOM-PLATE', 'HMX5V-GUAN', 'GUAN-CHENG', 'CARBON-FIBER', 'PLATFORM-PLAT',
      'BATTERY-MOUNTING'), 'carbon'),
    (('JIAO-EVA', 'BATTERY-PAD'), 'foam'),
    (('GB70', 'M3-', 'M25-', 'LM-M3'), 'steel'),
    (('ZSLM',), 'alu'),
    (('PCB', 'BM06'), 'pcb'),
]


def frame_props():
    """Mass, CoM (model frame) and inertia of the X500 frame CAD, scaled to m_frame."""
    import json
    data = json.load(open(os.path.join(MESHES, 'x500v2_frame_parts.json')))
    off = np.array([0, 0, P['arm_z'] - P['frame_tube_axis_z']])
    parts, raw = [], 0.0
    for nm, d in data.items():
        mat = next((m for pre, m in FRAME_MATERIAL if nm.startswith(pre)), 'nylon')
        rho = P['frame_density'][mat] * 1e3                     # kg/m^3
        V = d['volume_mm3'] * 1e-9
        parts.append((rho * V, np.array(d['centroid_mm']) * 1e-3 + off, rho * np.array(d['inertia_per_density_mm5']) * 1e-15))
        raw += rho * V
    k = P['m_frame'] / raw
    return [(m * k, c, I * k) for m, c, I in parts], raw


def part(name, cad_ref_mm, R, g):
    """Mass, model-frame CoM and model-axes inertia of a CAD part placed so that
    cad_ref_mm (its pivot, part frame) lands on model point g with rotation R."""
    V, c, Ir = PARTS[name]
    m = RHO * V
    return m, g + R @ (c - np.asarray(cad_ref_mm) * 1e-3), R @ (RHO * Ir) @ R.T

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def I_box(m, sx, sy, sz):
    return np.diag([m * (sy**2 + sz**2) / 12, m * (sx**2 + sz**2) / 12, m * (sx**2 + sy**2) / 12])


def I_cyl_z(m, r, h):
    return np.diag([m * (3 * r**2 + h**2) / 12, m * (3 * r**2 + h**2) / 12, m * r**2 / 2])


def I_sphere(m, r):
    return np.eye(3) * 0.4 * m * r**2


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def composite(parts, origin):
    m = sum(p[0] for p in parts)
    com = sum(p[0] * np.asarray(p[1]) for p in parts) / m
    I = np.zeros((3, 3))
    for mi, pi, Ii in parts:
        d = np.asarray(pi) - com
        I += Ii + mi * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return m, com - np.asarray(origin), I


def f(x):
    return f'{x:.6g}'


def vec(v):
    return ' '.join(f(x) for x in v)


def pose(xyz, rpy=(0, 0, 0)):
    return f'<pose>{vec(xyz)} {vec(rpy)}</pose>'


def inertial_xml(m, com, I, ind='      '):
    return (f'{ind}<inertial>\n{ind}  {pose(com)}\n{ind}  <mass>{f(m)}</mass>\n{ind}  <inertia>\n'
            f'{ind}    <ixx>{f(I[0,0])}</ixx><ixy>{f(I[0,1])}</ixy><ixz>{f(I[0,2])}</ixz>\n'
            f'{ind}    <iyy>{f(I[1,1])}</iyy><iyz>{f(I[1,2])}</iyz><izz>{f(I[2,2])}</izz>\n'
            f'{ind}  </inertia>\n{ind}</inertial>\n')


COLORS = {
    'paht': '0.23 0.17 0.32 1',     # dark purple PAHT-CF prints (thesis Fig. 6.11)
    'servo': '0.15 0.15 0.15 1',
    'motor': '0.05 0.05 0.05 1',
    'prop_ccw': '0.1 0.1 0.6 1',
    'prop_cw': '0.1 0.1 0.1 1',
}


def material(color):
    c = COLORS[color]
    return f'<material><ambient>{c}</ambient><diffuse>{c}</diffuse><specular>0.2 0.2 0.2 1</specular></material>'


def visual(name, xyz, rpy, geom, color, ind='      '):
    return f'{ind}<visual name="{name}">{pose(xyz, rpy)}<geometry>{geom}</geometry>{material(color)}</visual>\n'


def g_mesh(fname):
    return f'<mesh><uri>model://omni_dat/meshes/{fname}</uri><scale>0.001 0.001 0.001</scale></mesh>'


def g_box(s):
    return f'<box><size>{vec(s)}</size></box>'


def g_cyl(r, h):
    return f'<cylinder><radius>{f(r)}</radius><length>{f(h)}</length></cylinder>'


def x500_text():
    with open(os.path.join(MODELS, 'x500_base', 'model.sdf')) as fh:
        return fh.read()


def sensors_from_x500():
    txt = x500_text()
    start = txt.index('<sensor name="air_pressure_sensor"')
    end = txt.index('</sensor>', txt.index('<sensor name="navsat_sensor"')) + len('</sensor>')
    return '      ' + txt[start:end] + '\n'


def frame_collisions(fz):
    """Simple collision shapes from the X500 CAD: plate stack and the two landing skids (incl. foam feet)."""
    surf = '<surface><contact><ode><min_depth>0.001</min_depth><max_vel>0</max_vel></ode></contact><friction><ode/></friction></surface>'
    c = f'      <collision name="body_collision">{pose((0, 0, fz + 0.016))}<geometry>{g_box((0.144, 0.144, 0.032))}</geometry>{surf}</collision>\n'
    for k, y in enumerate((-0.120, 0.120)):
        c += (f'      <collision name="skid_collision_{k}">{pose((0, y, fz - 0.2058))}'
              f'<geometry>{g_box((0.254, 0.022, 0.019))}</geometry>{surf}</collision>\n')
    return c


def gimbal_centre(u):
    """Model-frame gimbal centre for an arm pointing along unit vector u."""
    gc = np.asarray(P['cad_gimbal_centre'])
    along = (gc[1] - P['cad_bore_end_y']) * 1e-3
    rise = (gc[2] - P['cad_bore_axis_z']) * 1e-3
    return (P['arm_end_radius'] + along) * u + np.array([0, 0, P['arm_z'] + rise])


def rotor_radius():
    return P['arm_end_radius'] + (P['cad_gimbal_centre'][1] - P['cad_bore_end_y']) * 1e-3

# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------


def build(kind):
    assert kind in ('sat', 'dat')
    name = f'omni_{kind}'
    za = P['arm_z']
    links, joints, plugins, base_parts = [], [], [], []
    fz = P['arm_z'] - P['frame_tube_axis_z']
    base_vis = (f'      <visual name="frame_visual">{pose((0, 0, fz))}<geometry>{g_mesh("x500v2_frame.stl")}</geometry>'
                '<material><ambient>0.12 0.12 0.12 1</ambient><diffuse>0.15 0.15 0.15 1</diffuse>'
                '<specular>0.3 0.3 0.3 1</specular></material></visual>\n')
    fparts, _ = frame_props()
    base_parts += fparts
    for nm, m, c, size in P['payload']:
        cm = np.array(c) + [0, 0, fz]
        base_parts.append((m, cm, I_box(m, *size)))
        base_vis += visual('payload_' + re.sub(r'\W+', '_', nm.split(' (')[0]), cm, (0, 0, 0), g_box(size), 'servo')
    base_col = frame_collisions(fz)

    eta_joints, beta_joints = [], []
    m_plat = RHO * P['platform_volume']
    for i, psi_d in enumerate(PSI_DEG):
        psi = math.radians(psi_d)
        Rz = rotz(psi)
        u, v, ez = Rz @ [1, 0, 0], Rz @ [0, 1, 0], np.array([0, 0, 1.0])
        Rc = rotz(psi - math.pi / 2)        # CAD part frame -> model frame (CAD y = arm outward)
        rpy = (0, 0, psi - math.pi / 2)
        g = gimbal_centre(u)

        def mesh_pose(cad_ref_mm):
            return g - Rc @ (np.asarray(cad_ref_mm) * 1e-3)

        # ---- base clamp + servo 1 (fixed to the arm, part of base_link) ----
        base_parts.append(part('clamp', P['cad_gimbal_centre'], Rc, g))
        s1 = g + Rc @ ((np.asarray(P['cad_servo1_centre']) - P['cad_gimbal_centre']) * 1e-3)
        base_parts.append((P['m_servo'], s1, Rc @ I_box(P['m_servo'], *P['servo_box']) @ Rc.T))
        base_vis += visual(f'clamp_{i}', mesh_pose(P['cad_gimbal_centre']), rpy, g_mesh('clamp_square_3_v22.stl'), 'paht')
        base_vis += visual(f'servo_eta_{i}', s1, rpy, g_box(P['servo_box']), 'servo')

        # ---- ring (eta): ring + bearings/horn adaptors ----
        parts = [part('ring', P['cad_ring_centre'], Rc, g),
                 (P['m_hardware'], g, I_sphere(P['m_hardware'], 0.022))]
        m, com, I = composite(parts, g)
        rl = f'ring_{i}'
        vis = visual(f'{rl}_visual', mesh_pose(P['cad_ring_centre']) - g, rpy, g_mesh('first_dof_2_v8.stl'), 'paht')
        links.append(f'    <link name="{rl}">\n      {pose(g)}\n' + inertial_xml(m, com, I) + vis + '    </link>\n')
        jn = f'ring_{i}_eta_joint'
        joints.append(joint_xml(jn, 'base_link', rl, -u))
        eta_joints.append(jn)

        # ---- sphere (beta): sphere + servo 2 (inside) + rotor platform + motor ----
        top = P['cad_sphere_top'] * 1e-3
        plat_c = g + (top + P['platform_h'] / 2) * ez
        mc = g + (top + P['platform_h'] + P['motor_h'] / 2) * ez
        parts = [part('sphere', P['cad_sphere_centre'], Rc, g),
                 (P['m_servo'], g, Rc @ I_box(P['m_servo'], *P['servo_box']) @ Rc.T),
                 (m_plat, plat_c, I_cyl_z(m_plat, 0.02, P['platform_h'])),
                 (P['m_motor'], mc, I_cyl_z(P['m_motor'], P['motor_r'], P['motor_h']))]
        m, com, I = composite(parts, g)
        sl = f'sphere_{i}'
        vis = visual(f'{sl}_visual', mesh_pose(P['cad_sphere_centre']) - g, rpy, g_mesh('second_dof_v16.stl'), 'paht')
        vis += visual(f'{sl}_platform', plat_c - g, (0, 0, 0), g_cyl(0.02, P['platform_h']), 'paht')
        vis += visual(f'{sl}_motor', mc - g, (0, 0, 0), g_cyl(P['motor_r'], P['motor_h']), 'motor')
        links.append(f'    <link name="{sl}">\n      {pose(g)}\n' + inertial_xml(m, com, I) + vis + '    </link>\n')
        jn = f'sphere_{i}_beta_joint'
        if kind == 'dat':
            joints.append(joint_xml(jn, rl, sl, -v))
            beta_joints.append(jn)
        else:   # single-axis mode: lateral axis locked at 0
            joints.append(f'    <joint name="{jn}" type="fixed"><parent>{rl}</parent><child>{sl}</child></joint>\n')

        # ---- propeller ----
        Lp, prop_m = P['prop_diam'], P['m_prop']
        Ip = np.diag([prop_m * Lp**2 / 24, prop_m * Lp**2 / 24, prop_m * Lp**2 / 12])   # spin-averaged
        rot = f'rotor_{i}'
        rotor_pos = g + (top + P['platform_h'] + P['motor_h'] + 0.006) * ez
        sc = Lp / 0.3302   # 1345 (13 in) mesh scaled to 10 in
        mesh = '1345_prop_ccw.stl' if SPIN[i] == 'ccw' else '1345_prop_cw.stl'
        vis = (f'      <visual name="{rot}_visual">{pose((-0.026 * sc, -0.17299 * sc, -0.0189 * sc))}<geometry><mesh>'
               f'<scale>{f(sc)} {f(sc)} {f(sc)}</scale><uri>model://x500_base/meshes/{mesh}</uri></mesh></geometry>'
               f'{material("prop_" + SPIN[i])}</visual>\n')
        col = (f'      <collision name="{rot}_collision"><geometry>{g_box((Lp, 0.016, 0.001))}</geometry>'
               '<surface><contact><ode><min_depth>0.001</min_depth><max_vel>0</max_vel></ode></contact></surface></collision>\n')
        links.append(f'    <link name="{rot}">\n      {pose(rotor_pos)}\n' + inertial_xml(prop_m, (0, 0, 0), Ip) + vis + col + '    </link>\n')
        joints.append(f'    <joint name="{rot}_joint" type="revolute">\n'
                      f'      <parent>{sl}</parent><child>{rot}</child>\n'
                      '      <axis><xyz>0 0 1</xyz><limit><lower>-1e+16</lower><upper>1e+16</upper></limit>'
                      '<dynamics><spring_reference>0</spring_reference><spring_stiffness>0</spring_stiffness></dynamics></axis>\n'
                      '    </joint>\n')
        plugins.append(motor_plugin(i))

    for k, jn in enumerate(eta_joints + beta_joints):
        plugins.append(servo_plugin(jn, k))
    plugins.append('    <plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher">\n'
                   + ''.join(f'      <joint_name>{j}</joint_name>\n' for j in eta_joints + beta_joints) + '    </plugin>\n')
    plugins.append('    <plugin filename="MotorFailurePlugin" name="gz::sim::systems::MotorFailureSystem"/>\n')

    m_b, com_b, I_b = composite(base_parts, (0, 0, 0))
    base = ('    <link name="base_link">\n' + inertial_xml(m_b, com_b, I_b) + '      <gravity>true</gravity>\n'
            + base_vis + base_col + sensors_from_x500() + '    </link>\n')

    title = ('dual-axes tilt (DAT)' if kind == 'dat' else
             'single-axis mode of the DAT hardware (lateral axis locked)')
    sdf = ('<?xml version="1.0" encoding="UTF-8"?>\n'
           '<!-- GENERATED by tools/omni_quad/generate_omni_quad.py - edit the script, not this file. -->\n'
           f'<!-- Omnidirectional quadrotor with gimballed rotors, {title}. -->\n'
           f'<!-- rotor_radius={f(rotor_radius())} m -->\n'
           '<sdf version="1.9">\n'
           f'  <model name="{name}">\n'
           '    <pose>0 0 .24 0 0 0</pose>\n    <self_collide>false</self_collide>\n    <static>false</static>\n'
           + base + ''.join(links) + ''.join(joints) + ''.join(plugins) + '  </model>\n</sdf>\n')
    return name, title, sdf


def joint_xml(name, parent, child, axis):
    lim = math.radians(P['limit_deg'])
    return (f'    <joint name="{name}" type="revolute">\n'
            f'      <parent>{parent}</parent><child>{child}</child>\n'
            f'      <axis>\n        <xyz expressed_in="__model__">{vec(axis)}</xyz>\n'
            f'        <limit><lower>{f(-lim)}</lower><upper>{f(lim)}</upper>'
            f'<effort>{f(P["servo_torque"])}</effort><velocity>{f(P["servo_speed"])}</velocity></limit>\n'
            '        <dynamics><damping>0.0005</damping><spring_reference>0</spring_reference><spring_stiffness>0</spring_stiffness></dynamics>\n'
            '      </axis>\n    </joint>\n')


def servo_plugin(joint, k):
    # Torque-limited PD(+I) position servo. The force limit is the servo stall torque;
    # with that limit the damping term caps the slew rate near the servo's no-load
    # speed (0.49 N m / 0.023 N m s/rad = 21 rad/s). The integrator removes the
    # steady error from gravity and motor reaction torque.
    # (Velocity-command mode was dropped: joints could overshoot to a limit and stick there.)
    return ('    <plugin filename="gz-sim-joint-position-controller-system" name="gz::sim::systems::JointPositionController">\n'
            f'      <joint_name>{joint}</joint_name>\n      <sub_topic>servo_{k}</sub_topic>\n'
            f'      <p_gain>{f(P["servo_kp"])}</p_gain><i_gain>{f(P["servo_ki"])}</i_gain><d_gain>{f(P["servo_kd"])}</d_gain>\n'
            f'      <i_max>{f(P["servo_imax"])}</i_max><i_min>{f(-P["servo_imax"])}</i_min>\n'
            f'      <cmd_max>{f(P["servo_torque"])}</cmd_max><cmd_min>{f(-P["servo_torque"])}</cmd_min>\n'
            '    </plugin>\n')


def motor_plugin(i):
    return ('    <plugin filename="gz-sim-multicopter-motor-model-system" name="gz::sim::systems::MulticopterMotorModel">\n'
            f'      <jointName>rotor_{i}_joint</jointName>\n      <linkName>rotor_{i}</linkName>\n'
            f'      <turningDirection>{SPIN[i]}</turningDirection>\n'
            f'      <timeConstantUp>{f(P["tau_up"])}</timeConstantUp>\n'
            f'      <timeConstantDown>{f(P["tau_down"])}</timeConstantDown>\n'
            f'      <maxRotVelocity>{f(P["max_rot_vel"])}</maxRotVelocity>\n'
            f'      <motorConstant>{f(P["kT"])}</motorConstant>\n'
            f'      <momentConstant>{f(P["kQ_over_kT"])}</momentConstant>\n'
            '      <commandSubTopic>command/motor_speed</commandSubTopic>\n'
            f'      <motorNumber>{i}</motorNumber>\n'
            '      <rotorDragCoefficient>8.06428e-05</rotorDragCoefficient>\n'
            '      <rollingMomentCoefficient>1e-06</rollingMomentCoefficient>\n'
            '      <rotorVelocitySlowdownSim>10</rotorVelocitySlowdownSim>\n'
            '      <motorType>velocity</motorType>\n    </plugin>\n')


CONFIG = '''<?xml version="1.0"?>
<model>
  <name>{name}</name>
  <version>2.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <author>
    <name>Jann Cristobal</name>
  </author>
  <description>Omnidirectional quadrotor with gimballed rotors, {title}, based on a Holybro X500 V2.
Generated by tools/omni_quad/generate_omni_quad.py from the DAT CAD parts and the MASc thesis
"Design, Modeling, and Control of an Omnidirectional Quadrotor with Gimballed Rotors" (TMU, 2025).</description>
</model>
'''


if __name__ == '__main__':
    print(f'printed parts: {PRINTED_VOLUME*1e6:.1f} cm^3, effective density {RHO*1e-3:.3f} g/cm^3')
    for k, (V, c, _) in PARTS.items():
        print(f'  {k:6s} {V*1e6:7.2f} cm^3  {RHO*V*1e3:6.1f} g')
    print(f'rotor radius (frame centre to gimbal centre): {rotor_radius():.4f} m '
          f'-> CA_ROTOR*_PX/PY = {rotor_radius()/math.sqrt(2):.3f}')
    for kind in ('sat', 'dat'):
        name, title, sdf = build(kind)
        out = os.path.join(MODELS, name)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, 'model.sdf'), 'w') as fh:
            fh.write(sdf)
        with open(os.path.join(out, 'model.config'), 'w') as fh:
            fh.write(CONFIG.format(name=name, title=title))
        total = sum(float(x) for x in re.findall(r'<mass>([^<]+)</mass>', sdf))
        print(f'{name}: total mass {total:.4f} kg')
