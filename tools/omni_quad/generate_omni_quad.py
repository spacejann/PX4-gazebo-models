#!/usr/bin/env python3
"""
Generate Gazebo Harmonic SDF models of the omnidirectional quadrotor with
gimballed rotors (J. Cristobal, MASc thesis, TMU 2025):

  omni_sat : single-axis tilt (SAT), 4 motors + 4 servos
  omni_dat : dual-axes tilt (DAT),   4 motors + 8 servos

Every number used below is collected in PARAMS with its source. Values marked
"ESTIMATE" are not given in the thesis (it has no dimensioned drawings) and
should be replaced with CAD values when available. Re-run this script after
editing:  python3 tools/omni_quad/generate_omni_quad.py

Conventions (match thesis Ch. 4, eq. 4.6 and 4.8):
  * Model frame is FLU (x forward, y left, z up), as in every Gazebo model.
  * Rotor i frame R_i = Rz(psi_i) with x_R along the arm (outward), y_R lateral.
    psi = 315, 135, 45, 225 deg for thesis rotors 1..4 = PX4 motors 1..4
    (front-right, rear-left, front-left, rear-right).
  * Rotor thrust in R_i:  f = T [-sin(phi), cos(phi) sin(eta), cos(phi) cos(eta)]
    eta = tilt about the longitudinal (arm) axis, phi = tilt about the lateral axis.
    Positive joint angles therefore rotate about -x_R (eta) and -y_R (phi), so a
    positive servo command produces the thesis' positive angle.
  * Gazebo servo topics (PX4 gz_bridge, /model/<name>/servo_k):
      servo_0..3 -> eta_1..4  (SIM_GZ_SV_FUNC1..4, "servos 1-4" in the thesis)
      servo_4..7 -> phi_1..4  (DAT only, SIM_GZ_SV_FUNC5..8, "servos 5-8")
"""

import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.normpath(os.path.join(HERE, '..', '..', 'models'))

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
P = dict(
    # --- Frame: Holybro X500 V2 (thesis sec. 3.1) ---------------------------
    wheelbase=0.500,          # m, X500 V2 motor-to-motor diagonal (Holybro spec)
    arm_z=0.024,              # m, arm tube centreline above base_link origin (x500_base model)
    m_hub=1.205,              # kg, frame plates + power + FC + computer + comms + misc
                              #     (thesis tables 3.1/3.2: 610+500+40+175+30+170 = 1525 g
                              #      minus arms and landing gear below)
    hub_box=(0.15, 0.15, 0.07),   # m, ESTIMATE lumped hub/battery envelope
    m_arm=0.050,              # kg each, ESTIMATE carbon arm (part of the 610 g frame)
    m_gear=0.060,             # kg each skid, ESTIMATE (part of the 610 g frame)

    # --- Propulsion: 2216-920KV + 1045 prop, 75 g per rotor (tables 3.1/3.2) -
    m_motor=0.062,            # kg, 2216-920KV motor
    m_prop=0.013,             # kg, 10x4.5 prop
    prop_diam=0.254,          # m
    motor_r=0.014, motor_h=0.026,  # m, 2216 motor can
    # Thrust/torque from thesis Fig. 6.8 (experimental wind-tunnel data):
    #   8.5 N and 0.123 N m at 8750 rpm  ->  kT = 1.02e-5 N/(rad/s)^2, kQ/kT = 0.0145 m
    kT=1.02e-5,
    kQ_over_kT=0.0145,
    max_rot_vel=1100.0,       # rad/s, ~12.3 N per rotor (thesis: 13 N static at 100 %)
    tau_up=0.0125, tau_down=0.025,

    # --- Servo: SAVOX SV-1232MG (thesis sec. 3.3) ----------------------------
    m_servo=0.023,            # kg
    servo_box=(0.023, 0.012, 0.0273),
    servo_torque=0.49,        # N m (5.0 kg cm at 7.4 V)
    servo_speed=20.94,        # rad/s

    # --- SAT gimbal (thesis sec. 3.2.1, Fig. 3.1, table 3.1) ----------------
    sat_m_gimbal=0.055,       # kg per gimbal, table 3.1 (includes the servo)
    sat_m_platform=0.016,     # kg, ESTIMATE share of the 55 g that tilts (rotating platform)
    sat_width=0.045,          # m, gimbal width (thesis: 45 mm)
    sat_limit_deg=40.0,       # deg, mechanical range +/-40 (thesis sec. 3.2.1)
    sat_radius=None,          # m, tilt axis radius; None = wheelbase/2 (gimbal replaces
                              #     the original motor platform at the arm tip)
    sat_motor_base_z=0.0225,  # m, ESTIMATE motor mount above tilt axis (half the 45 mm width)

    # --- DAT gimbal (thesis sec. 3.2.2, Fig. 3.2, table 3.2) ----------------
    dat_m_gimbal=0.160,       # kg per gimbal, table 3.2 (includes both servos)
    dat_m_ring=0.025,         # kg, ESTIMATE rotating platform ring (Fig 3.2.2), w/o servo
    dat_m_bearings=0.010,     # kg, ESTIMATE 2x bearing + 2x horn adaptor (Fig 3.2.9/10)
    dat_m_sphere=0.029,       # kg, ESTIMATE rotating sphere + rotor platform (Fig 3.2.3/4)
    dat_limit_deg=45.0,       # deg, +/-45 on both axes (thesis sec. 3.2.2 / 6.2.2.1)
    dat_radial_ext=0.040,     # m, ESTIMATE gimbal centre beyond the original motor position
                              #     (curved base clamp, Fig. 3.2.1)
    dat_rise=0.030,           # m, ESTIMATE gimbal centre above arm centreline
    dat_ring_r=0.028,         # m, ESTIMATE ring mean radius
    dat_sphere_r=0.020,       # m, ESTIMATE sphere radius
)

PSI_DEG = [315.0, 135.0, 45.0, 225.0]      # thesis eq. 4.6, PX4 motor order
SPIN = ['ccw', 'ccw', 'cw', 'cw']          # thesis: Omega_1,2 > 0, Omega_3,4 < 0 (x500 order)

# ---------------------------------------------------------------------------
# Inertia helpers (all tensors in model axes, about the part's own CoM)
# ---------------------------------------------------------------------------


def I_box(m, sx, sy, sz):
    return np.diag([m * (sy**2 + sz**2) / 12, m * (sx**2 + sz**2) / 12, m * (sx**2 + sy**2) / 12])


def I_cyl_z(m, r, h):
    return np.diag([m * (3 * r**2 + h**2) / 12, m * (3 * r**2 + h**2) / 12, m * r**2 / 2])


def I_sphere(m, r):
    return np.eye(3) * 0.4 * m * r**2


def I_ring_z(m, r):
    return np.diag([m * r**2 / 2, m * r**2 / 2, m * r**2])


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotated(I, R):
    return R @ I @ R.T


def composite(parts, origin):
    """parts: list of (mass, position[3], I_about_com[3x3]); returns m, com (rel. origin), I about com."""
    m = sum(p[0] for p in parts)
    com = sum(p[0] * np.asarray(p[1]) for p in parts) / m
    I = np.zeros((3, 3))
    for mi, pi, Ii in parts:
        d = np.asarray(pi) - com
        I += Ii + mi * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return m, com - np.asarray(origin), I


# ---------------------------------------------------------------------------
# SDF snippets
# ---------------------------------------------------------------------------


def f(x):
    return f'{x:.6g}'


def vec(v):
    return ' '.join(f(x) for x in v)


def pose(xyz, rpy=(0, 0, 0)):
    return f'<pose>{vec(xyz)} {vec(rpy)}</pose>'


def inertial_xml(m, com, I, ind='      '):
    return (f'{ind}<inertial>\n'
            f'{ind}  {pose(com)}\n'
            f'{ind}  <mass>{f(m)}</mass>\n'
            f'{ind}  <inertia>\n'
            f'{ind}    <ixx>{f(I[0,0])}</ixx><ixy>{f(I[0,1])}</ixy><ixz>{f(I[0,2])}</ixz>\n'
            f'{ind}    <iyy>{f(I[1,1])}</iyy><iyz>{f(I[1,2])}</iyz><izz>{f(I[2,2])}</izz>\n'
            f'{ind}  </inertia>\n'
            f'{ind}</inertial>\n')


COLORS = {
    'paht': '0.23 0.17 0.32 1',     # dark purple PAHT-CF prints (thesis Fig. 6.11)
    'servo': '0.15 0.15 0.15 1',
    'motor': '0.05 0.05 0.05 1',
    'prop_ccw': '0.1 0.1 0.6 1',
    'prop_cw': '0.1 0.1 0.1 1',
    'arm': '0.12 0.12 0.12 1',
}


def material(color):
    c = COLORS[color]
    return f'<material><ambient>{c}</ambient><diffuse>{c}</diffuse><specular>0.2 0.2 0.2 1</specular></material>'


def visual(name, xyz, rpy, geom, color, ind='      '):
    return (f'{ind}<visual name="{name}">{pose(xyz, rpy)}'
            f'<geometry>{geom}</geometry>{material(color)}</visual>\n')


def g_box(s):
    return f'<box><size>{vec(s)}</size></box>'


def g_cyl(r, h):
    return f'<cylinder><radius>{f(r)}</radius><length>{f(h)}</length></cylinder>'


def g_sphere(r):
    return f'<sphere><radius>{f(r)}</radius></sphere>'


def rpy_from_R(R):
    """ZYX roll-pitch-yaw from rotation matrix."""
    pitch = math.asin(-max(-1.0, min(1.0, R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return (roll, pitch, yaw)


def sensors_from_x500():
    """Reuse PX4's x500 IMU / mag / baro / navsat definitions verbatim."""
    with open(os.path.join(MODELS, 'x500_base', 'model.sdf')) as fh:
        txt = fh.read()
    start = txt.index('<sensor name="air_pressure_sensor"')
    end = txt.index('</sensor>', txt.index('<sensor name="navsat_sensor"')) + len('</sensor>')
    return '      ' + txt[start:end] + '\n'


def x500_collisions():
    with open(os.path.join(MODELS, 'x500_base', 'model.sdf')) as fh:
        txt = fh.read()
    blocks = re.findall(r'<collision name="base_link_collision_\d+">.*?</collision>', txt, re.S)
    return ''.join('      ' + b + '\n' for b in blocks)


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------


def build(kind):
    assert kind in ('sat', 'dat')
    name = f'omni_{kind}'
    za = P['arm_z']
    R_tip = P['wheelbase'] / 2
    links, joints, plugins = [], [], []
    base_parts = []
    base_vis = ''

    # Frame hub, arms, landing gear
    base_parts.append((P['m_hub'], (0, 0, 0.01), I_box(P['m_hub'], *P['hub_box'])))
    for i, psi_d in enumerate(PSI_DEG):
        psi = math.radians(psi_d)
        u = np.array([math.cos(psi), math.sin(psi), 0])
        L = R_tip - 0.03
        c = u * (0.03 + L / 2) + np.array([0, 0, za])
        base_parts.append((P['m_arm'], c, rotated(np.diag([0, P['m_arm'] * L**2 / 12, P['m_arm'] * L**2 / 12]), rotz(psi))))
    for y in (-0.132, 0.132):
        base_parts.append((P['m_gear'], (0, y, -0.2195), I_box(P['m_gear'], 0.25, 0.015, 0.015)))
    base_vis += ('      <visual name="frame_visual"><pose>0 0 .025 0 0 3.141592654</pose><geometry><mesh>'
                 '<uri>model://x500_base/meshes/NXP-HGD-CF.dae</uri></mesh></geometry></visual>\n')

    motor_m, prop_m = P['m_motor'], P['m_prop']
    servo_idx = 0
    eta_joints, phi_joints = [], []

    for i, psi_d in enumerate(PSI_DEG):
        psi = math.radians(psi_d)
        Rz = rotz(psi)
        u = Rz @ np.array([1, 0, 0])   # x_R (longitudinal, along arm)
        v = Rz @ np.array([0, 1, 0])   # y_R (lateral)
        ez = np.array([0, 0, 1.0])

        if kind == 'sat':
            r = P['sat_radius'] or R_tip
            pj = r * u + za * ez                      # tilt axis point
            m_fixed = P['sat_m_gimbal'] - P['sat_m_platform']
            clamp_c = pj - 0.012 * u
            base_parts.append((m_fixed, clamp_c, rotated(I_box(m_fixed, 0.06, P['sat_width'], 0.03), Rz)))
            yaw = (0, 0, psi)
            # base clamp (half-cylinder cradle + arm clamp) and servo
            base_vis += visual(f'clamp_{i}', pj - 0.03 * u, yaw, g_box((0.05, 0.03, 0.022)), 'paht')
            base_vis += visual(f'cradle_{i}', pj, rpy_from_R(Rz @ roty(math.pi / 2)),
                               g_cyl(P['sat_width'] / 2 + 0.002, 0.032), 'paht')
            base_vis += visual(f'servo_{i}', pj - 0.03 * u + 0.016 * ez, yaw, g_box(P['servo_box']), 'servo')

            # tilting link: rotating platform + motor
            hb = P['sat_motor_base_z']
            mc = pj + (hb + P['motor_h'] / 2) * ez
            parts = [(P['sat_m_platform'], pj, rotated(rotated(I_cyl_z(P['sat_m_platform'], P['sat_width'] / 2, 0.03), roty(math.pi / 2)), Rz)),
                     (motor_m, mc, I_cyl_z(motor_m, P['motor_r'], P['motor_h']))]
            m, com, I = composite(parts, pj)
            tl = f'tilt_{i}'
            vis = visual(f'{tl}_platform', (0, 0, 0), rpy_from_R(Rz @ roty(math.pi / 2)),
                         g_cyl(P['sat_width'] / 2 - 0.001, 0.03), 'paht')
            vis += visual(f'{tl}_motor', mc - pj, (0, 0, 0), g_cyl(P['motor_r'], P['motor_h']), 'motor')
            links.append(f'    <link name="{tl}">\n      {pose(pj)}\n' + inertial_xml(m, com, I) + vis + '    </link>\n')
            jn = f'tilt_{i}_eta_joint'
            joints.append(joint_xml(jn, 'base_link', tl, -u, P['sat_limit_deg']))
            eta_joints.append(jn)
            rotor_parent = tl
            rotor_pos = pj + (hb + P['motor_h'] + 0.006) * ez

        else:
            r = R_tip + P['dat_radial_ext']
            g = r * u + (za + P['dat_rise']) * ez     # gimbal centre (both axes intersect)
            m_fixed = P['dat_m_gimbal'] - P['dat_m_ring'] - P['m_servo'] - P['dat_m_bearings'] - P['dat_m_sphere']
            # m_fixed = base clamp + servo 1
            clamp_c = g - 0.035 * u - 0.015 * ez
            base_parts.append((m_fixed, clamp_c, rotated(I_box(m_fixed, 0.08, 0.05, 0.04), Rz)))
            yaw = (0, 0, psi)
            # base clamp: arm sleeve, curved neck, housing walls around the ring
            sleeve_c = R_tip * u + za * ez - 0.03 * u
            base_vis += visual(f'clamp_sleeve_{i}', sleeve_c, rpy_from_R(Rz @ roty(math.pi / 2)), g_cyl(0.012, 0.06), 'paht')
            neck_c = (sleeve_c + g) / 2 - 0.02 * u
            d = (g - 0.045 * u) - sleeve_c
            neck_pitch = -math.atan2(d[2], np.linalg.norm(d[:2]))
            base_vis += visual(f'clamp_neck_{i}', neck_c, (0, neck_pitch, psi), g_box((np.linalg.norm(d) + 0.01, 0.03, 0.012)), 'paht')
            for s in (-1, 1):
                base_vis += visual(f'clamp_wall_{i}_{"lr"[s > 0]}', g + s * (P['dat_ring_r'] + 0.012) * v - 0.008 * ez,
                                   yaw, g_box((0.05, 0.006, 0.03)), 'paht')
            base_vis += visual(f'clamp_back_{i}', g - (P['dat_ring_r'] + 0.012) * u - 0.008 * ez, yaw,
                               g_box((0.006, 2 * P['dat_ring_r'] + 0.03, 0.03)), 'paht')
            base_vis += visual(f'servo_eta_{i}', g - (P['dat_ring_r'] + 0.03) * u, (0, 0, psi), g_box(P['servo_box']), 'servo')

            # ring link (eta, about longitudinal axis): ring + servo 2 + bearings
            rr = P['dat_ring_r']
            servo2_c = g + (rr + 0.006) * v
            bear_c = g - (rr + 0.004) * v
            parts = [(P['dat_m_ring'], g, I_ring_z(P['dat_m_ring'], rr)),
                     (P['m_servo'], servo2_c, rotated(I_box(P['m_servo'], *P['servo_box']), Rz)),
                     (P['dat_m_bearings'], bear_c, I_sphere(P['dat_m_bearings'], 0.008))]
            m, com, I = composite(parts, g)
            rl = f'ring_{i}'
            vis = ''
            nseg = 12
            for k in range(nseg):
                a = 2 * math.pi * k / nseg
                c = rr * np.array([math.cos(a), math.sin(a), 0])
                vis += visual(f'{rl}_seg{k}', c, (0, 0, a), g_box((0.006, 2 * rr * math.sin(math.pi / nseg) + 0.002, 0.012)), 'paht')
            vis += visual(f'{rl}_servo', servo2_c - g, yaw, g_box(P['servo_box']), 'servo')
            links.append(f'    <link name="{rl}">\n      {pose(g)}\n' + inertial_xml(m, com, I) + vis + '    </link>\n')
            jn = f'ring_{i}_eta_joint'
            joints.append(joint_xml(jn, 'base_link', rl, -u, P['dat_limit_deg']))
            eta_joints.append(jn)

            # sphere link (phi, about lateral axis): sphere + rotor platform + motor
            sr = P['dat_sphere_r']
            mc = g + (sr + 0.002 + P['motor_h'] / 2) * ez
            parts = [(P['dat_m_sphere'], g, I_sphere(P['dat_m_sphere'], sr)),
                     (motor_m, mc, I_cyl_z(motor_m, P['motor_r'], P['motor_h']))]
            m, com, I = composite(parts, g)
            sl = f'sphere_{i}'
            vis = visual(f'{sl}_sphere', (0, 0, 0), (0, 0, 0), g_sphere(sr), 'paht')
            vis += visual(f'{sl}_platform', (0, 0, sr), (0, 0, 0), g_cyl(0.02, 0.004), 'paht')
            vis += visual(f'{sl}_motor', mc - g, (0, 0, 0), g_cyl(P['motor_r'], P['motor_h']), 'motor')
            links.append(f'    <link name="{sl}">\n      {pose(g)}\n' + inertial_xml(m, com, I) + vis + '    </link>\n')
            jn = f'sphere_{i}_phi_joint'
            joints.append(joint_xml(jn, rl, sl, -v, P['dat_limit_deg']))
            phi_joints.append(jn)
            rotor_parent = sl
            rotor_pos = g + (sr + 0.002 + P['motor_h'] + 0.006) * ez

        # rotor (propeller) link
        Lp = P['prop_diam']
        Ip = np.diag([prop_m * Lp**2 / 24, prop_m * Lp**2 / 24, prop_m * Lp**2 / 12])  # spin-averaged
        rot = f'rotor_{i}'
        sc = Lp / 0.3302   # 1345 mesh (13 in) scaled to 10 in
        mesh = '1345_prop_ccw.stl' if SPIN[i] == 'ccw' else '1345_prop_cw.stl'
        vis = (f'      <visual name="{rot}_visual">{pose((-0.026 * sc, -0.17299 * sc, -0.0189 * sc))}<geometry><mesh>'
               f'<scale>{f(sc)} {f(sc)} {f(sc)}</scale><uri>model://x500_base/meshes/{mesh}</uri></mesh></geometry>'
               f'{material("prop_" + SPIN[i])}</visual>\n')
        col = (f'      <collision name="{rot}_collision"><geometry>{g_box((Lp, 0.016, 0.001))}</geometry>'
               '<surface><contact><ode><min_depth>0.001</min_depth><max_vel>0</max_vel></ode></contact></surface></collision>\n')
        links.append(f'    <link name="{rot}">\n      {pose(rotor_pos)}\n' + inertial_xml(prop_m, (0, 0, 0), Ip) + vis + col + '    </link>\n')
        joints.append(f'    <joint name="{rot}_joint" type="revolute">\n'
                      f'      <parent>{rotor_parent}</parent><child>{rot}</child>\n'
                      '      <axis><xyz>0 0 1</xyz><limit><lower>-1e+16</lower><upper>1e+16</upper></limit>'
                      '<dynamics><spring_reference>0</spring_reference><spring_stiffness>0</spring_stiffness></dynamics></axis>\n'
                      '    </joint>\n')
        plugins.append(motor_plugin(i))

    for k, jn in enumerate(eta_joints + phi_joints):
        plugins.append(servo_plugin(jn, k))
    plugins.append('    <plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher">\n'
                   + ''.join(f'      <joint_name>{j}</joint_name>\n' for j in eta_joints + phi_joints)
                   + '    </plugin>\n')
    plugins.append('    <plugin filename="MotorFailurePlugin" name="gz::sim::systems::MotorFailureSystem"/>\n')

    m_b, com_b, I_b = composite(base_parts, (0, 0, 0))
    base = ('    <link name="base_link">\n' + inertial_xml(m_b, com_b, I_b) + '      <gravity>true</gravity>\n'
            + base_vis + x500_collisions() + sensors_from_x500() + '    </link>\n')

    title = 'single-axis tilt (SAT)' if kind == 'sat' else 'dual-axes tilt (DAT)'
    sdf = ('<?xml version="1.0" encoding="UTF-8"?>\n'
           f'<!-- GENERATED by tools/omni_quad/generate_omni_quad.py - edit the script, not this file. -->\n'
           f'<!-- Omnidirectional quadrotor with gimballed rotors, {title}. -->\n'
           '<sdf version="1.9">\n'
           f'  <model name="{name}">\n'
           '    <pose>0 0 .24 0 0 0</pose>\n    <self_collide>false</self_collide>\n    <static>false</static>\n'
           + base + ''.join(links) + ''.join(joints) + ''.join(plugins) +
           '  </model>\n</sdf>\n')

    return name, title, sdf


def joint_xml(name, parent, child, axis, limit_deg):
    lim = math.radians(limit_deg)
    return (f'    <joint name="{name}" type="revolute">\n'
            f'      <parent>{parent}</parent><child>{child}</child>\n'
            f'      <axis>\n        <xyz expressed_in="__model__">{vec(axis)}</xyz>\n'
            f'        <limit><lower>{f(-lim)}</lower><upper>{f(lim)}</upper>'
            f'<effort>{f(P["servo_torque"])}</effort><velocity>{f(P["servo_speed"])}</velocity></limit>\n'
            '        <dynamics><damping>0.0005</damping><spring_reference>0</spring_reference><spring_stiffness>0</spring_stiffness></dynamics>\n'
            '      </axis>\n    </joint>\n')


def servo_plugin(joint, k):
    # Velocity-command mode: the joint slews toward the target at up to the servo's
    # no-load speed, which is a good first-order model of a hobby servo.
    return ('    <plugin filename="gz-sim-joint-position-controller-system" name="gz::sim::systems::JointPositionController">\n'
            f'      <joint_name>{joint}</joint_name>\n'
            f'      <sub_topic>servo_{k}</sub_topic>\n'
            '      <use_velocity_commands>true</use_velocity_commands>\n'
            f'      <p_gain>40</p_gain><i_gain>0</i_gain><d_gain>0</d_gain>\n'
            f'      <cmd_max>{f(P["servo_speed"])}</cmd_max><cmd_min>{f(-P["servo_speed"])}</cmd_min>\n'
            '    </plugin>\n')


def motor_plugin(i):
    return ('    <plugin filename="gz-sim-multicopter-motor-model-system" name="gz::sim::systems::MulticopterMotorModel">\n'
            f'      <jointName>rotor_{i}_joint</jointName>\n'
            f'      <linkName>rotor_{i}</linkName>\n'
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
            '      <motorType>velocity</motorType>\n'
            '    </plugin>\n')


CONFIG = '''<?xml version="1.0"?>
<model>
  <name>{name}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <author>
    <name>Jann Cristobal</name>
  </author>
  <description>Omnidirectional quadrotor with gimballed rotors, {title}, based on a Holybro X500 V2.
Generated by tools/omni_quad/generate_omni_quad.py from the MASc thesis "Design, Modeling, and Control of an
Omnidirectional Quadrotor with Gimballed Rotors" (TMU, 2025).</description>
</model>
'''


def summary(sdf):
    masses = [float(x) for x in re.findall(r'<mass>([^<]+)</mass>', sdf)]
    return sum(masses)


if __name__ == '__main__':
    for kind in ('sat', 'dat'):
        name, title, sdf = build(kind)
        out = os.path.join(MODELS, name)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, 'model.sdf'), 'w') as fh:
            fh.write(sdf)
        with open(os.path.join(out, 'model.config'), 'w') as fh:
            fh.write(CONFIG.format(name=name, title=title))
        print(f'{name}: total mass {summary(sdf):.4f} kg -> {out}')
