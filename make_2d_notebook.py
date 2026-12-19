"""Write notebooks/jack_in_the_box_2d_corrected.ipynb from the cells below.

The notebook is the original 2D notebook with touch-ups only.
Every change is marked `# CORRECTION:`. The original file is never modified.
Run with: .venv/bin/python make_2d_notebook.py
"""
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "notebooks" / "jack_in_the_box_2d_corrected.ipynb"

INTRO = """\
# ME 314 Final: Jack in the Box (2D), corrected

This is my original notebook with corrections so the jack can never leave the box. Every change
is marked `# CORRECTION:` in the code. The parameters are typed in the **Parameters** cell below.
Change them there and run every cell again (Runtime > Run all in Colab).
"""

IMPORTS = '''\
import sympy as sym
import numpy as np
from sympy import tan,sin,cos,Matrix
from sympy.abc import t
from math import pi
import matplotlib.pyplot as plt

# CORRECTION: the custom printer only works in Google Colab. Fall back to SymPy's own
# printer in Jupyter, so the notebook runs in both.
try:
    from google.colab.output._publish import javascript
    def custom_latex_printer(exp,**options):
        url = "https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.1.1/latest.js?config=TeX-AMS_HTML"
        javascript(url=url)
        return sym.printing.latex(exp,**options)
    sym.init_printing(use_latex="mathjax",latex_printer=custom_latex_printer)
except ImportError:
    sym.init_printing()
'''

PARAMETERS_MD = """\
## Parameters

Change these numbers, then run every cell again. Each one has been tested across the range
given beside it, changing one value at a time from the others' defaults: the jack stayed inside
the box at every saved step.
"""

PARAMETERS = '''\
# Constants and Parameters of the Jack and Box
m_box = 150      # kg, each of the box's 4 wall masses.      Tested 20 to 300
m_jack = 2       # kg, each of the jack's 4 masses.          Tested 0.5 to 50
L_box = 8        # m, half-width of the box.                 Tested 3 to 12
L_j = 1          # m, length of each jack arm.               Keep L_j < L_box
amp_F = 25000    # N*m, amplitude of the shaking torque
g = 9.8          # m/s^2, gravity

# Simulation settings
tspan = [0, 10]  # s
dt = 0.0025      # s. CORRECTION: was 0.01. A smaller step resolves fast bounces.
max_repeats = 50 # retries allowed inside one time step before stopping with an error
s0 = np.array([0, 0, 0, 0, 0, 0, 0, 0, -1.5, 0, 0, 0])  # start at rest, box spinning at -1.5 rad/s
'''

FUNCTIONS = '''\
# Functions

def integrate(f, xt, dt, tt):
    """
    One RK4 step from x(t) to x(t+dt).

    CORRECTION: each stage now uses its own time (t, t+dt/2, t+dt/2, t+dt), so the
    shaking torque is followed correctly inside the step. Before, all four stages used tt.
    """
    k1 = dt * f(xt, tt)
    k2 = dt * f(xt+k1/2., tt+dt/2.)
    k3 = dt * f(xt+k2/2., tt+dt/2.)
    k4 = dt * f(xt+k3, tt+dt)
    new_xt = xt + (1/6.) * (k1+2.0*k2+2.0*k3+k4)

    return new_xt


def simulate(f, x0, tspan, dt, integrate):
    """
    Simulate from x0 over tspan, never letting the jack leave the box.

    CORRECTION: the old version applied an impact whenever |phi| < 0.1, which could fire
    early, fire twice, or miss a wall completely. Now every step is a trial:
      1. Take a trial step.
      2. If every phi is still positive, keep it.
      3. Otherwise return to the last valid state, apply the impact there, and try again.
      4. If no violated wall is being approached yet, retry with half the step.
    Returns the time array, the trajectory and a list of (time, constraint) impacts.
    """
    N = int(round((max(tspan)-min(tspan))/dt))
    tvec = min(tspan) + dt*np.arange(N+1)   # CORRECTION: built from dt, not linspace
    x = np.array(x0, dtype=float)
    xtraj = np.zeros((len(x0), N+1))
    xtraj[:, 0] = x
    impacts = []
    for i in range(N):
        done, h, repeats = 0.0, dt, 0
        while done < dt:
            tt = tvec[i] + done
            trial = integrate(f, x, h, tt)
            (impact, impact_num) = impact_condition(x, trial)
            if impact is False:
                x = trial
                done = dt if h >= dt-done else done+h
                h = dt-done
                continue
            repeats += 1
            if repeats > max_repeats:
                raise RuntimeError(f"impact not resolved after {max_repeats} tries at t = {tt:.4f} s")
            if impact_num is None:
                h = h/2
            else:
                x = impact_update(x, impact_num)
                impacts.append((tt, impact_num))
        xtraj[:, i+1] = x
    return tvec, xtraj, impacts

def dyn(s,t):
  s_dot = np.array([s[6],s[7],s[8],s[9],s[10],s[11],
                    xdd_box_func(*s,t),
                    ydd_box_func(*s,t),
                    thetadd_box_func(*s,t),
                    xdd_j_func(*s,t),
                    ydd_j_func(*s,t),
                    thetadd_j_func(*s,t)])
  return s_dot

bot = sym.Matrix([[0,0,0,1]]) # Is always the bottom row of the Rigid Body Transformation

def g_matrix(theta,x,y):
  P = sym.Matrix([x,y,0])
  return rotation(theta).row_join(P).col_join(bot)

# The rotation of theta for the Rigid Body Transformation
def rotation(theta):
  return sym.Matrix([[sym.cos(theta),-sym.sin(theta),0],[sym.sin(theta),sym.cos(theta),0],[0,0,1]])


# Describes the transformation from a body's center frame to its numbered wall or mass frame
# CORRECTION: the body is named explicitly. The old test `L == L_box` picked the jack's
# table for the box whenever the two lengths were equal. Wall 1 was also offset by L in
# both x and y; it is the right-hand wall, offset in x only.
def side(body,L,i):
  if body == "box":
    if i == 1:
      return sym.Matrix([[1, 0, 0, L], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    if i == 2:
      return sym.Matrix([[1, 0, 0, 0], [0, 1, 0, -L], [0, 0, 1, 0], [0, 0, 0, 1]])
    if i == 3:
      return sym.Matrix([[1, 0, 0, -L], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    if i == 4:
      return sym.Matrix([[1, 0, 0, 0], [0, 1, 0, L], [0, 0, 1, 0], [0, 0, 0, 1]])

  else: # the jack's masses
    if i == 1:
      return sym.Matrix([[1, 0, 0, L], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    if i == 2:
      return sym.Matrix([[1, 0, 0, 0], [0, 1, 0, -L], [0, 0, 1, 0], [0, 0, 0, 1]])
    if i == 3:
      return sym.Matrix([[1, 0, 0, -L], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    if i == 4:
      return sym.Matrix([[1, 0, 0, 0], [0, 1, 0, L], [0, 0, 1, 0], [0, 0, 0, 1]])


# Function used to 'Unhat' a matrix
def unhat_m(m):
  vc = sym.Matrix([m[0,3],m[1,3],m[2,3],m[2,1],m[0,2],m[1,0]])
  return vc

def inverse_m(m):
  rot = m[0:3,0:3].T
  P = m[0:3,3]
  rot_P = -rot*P
  return rot.row_join(rot_P).col_join(bot)

def g_matrix_np(x,y,theta):
  return np.array([[np.cos(theta),-np.sin(theta),0,x],[np.sin(theta),np.cos(theta),0,y],[0,0,1,0],[0,0,0,1]])
'''

SYMBOLS = '''\
# Symbols
lambd,m,phi,x,y,theta = sym.symbols(r'lambda,m,phi,x,y,theta')


# Defined Function
theta_box = sym.Function(r'theta_box')(t)
x_box = sym.Function(r'x_box')(t)
y_box = sym.Function(r'y_box')(t)
theta_j = sym.Function(r'theta_j')(t)
x_j = sym.Function(r'x_j')(t)
y_j = sym.Function(r'y_j')(t)

# Configuration q
q = sym.Matrix([x_box,y_box,theta_box,x_j,y_j,theta_j])
q_d = q.diff(t)
q_dd = q_d.diff(t)

# Moment of Inertia: 4 point masses, each a distance L from the center, I = 4*m*L^2
# CORRECTION (comment only): the box's masses sit at the centers of its walls, not its corners.
I_bod_j = 4*m_jack*L_j**2
I_bod_box = 4*m_box*L_box**2

theta_box_motion = cos(2*pi*t/3) # motion of the force applied
f_mat = sym.Matrix([0,4*m_box*g,amp_F*(theta_box_motion),0,0,0])

# Total Mass of Box and Jack (Seperately)
tot_m_box = 4*m_box
tot_m_jack = 4*m_jack

# Body Inertia
box_inert = sym.diag(tot_m_box,tot_m_box,tot_m_box,0,0,I_bod_box)
j_inert = sym.diag(tot_m_jack,tot_m_jack,tot_m_jack,0,0,I_bod_j)
'''

TRANSFORMS = '''\
# Homogenious Rigid Body Transformation

# Transformation from the World Frame to Box & Jack Frame
g_Wj = g_matrix(theta_j,x_j,y_j)
g_Wbox = g_matrix(theta_box,x_box,y_box)

# Transformation from the World Frame to Each of the Jacks Mass Frame
# CORRECTION: side() now takes the body's name
g_Wj_1 = g_Wj*side("jack",L_j,1)
g_Wj_2 = g_Wj*side("jack",L_j,2)
g_Wj_3 = g_Wj*side("jack",L_j,3)
g_Wj_4 = g_Wj*side("jack",L_j,4)

# Transformation from the World Frame to Each Wall's Frame
g_Wbox_1 = g_Wbox*side("box",L_box,1)
g_Wbox_2 = g_Wbox*side("box",L_box,2)
g_Wbox_3 = g_Wbox*side("box",L_box,3)
g_Wbox_4 = g_Wbox*side("box",L_box,4)

# Transformation between the Mass Frame of Wall i and each of the Jack's Mass Frames j
g_box1_j1 = inverse_m(g_Wbox_1) * g_Wj_1
g_box1_j2 = inverse_m(g_Wbox_1) * g_Wj_2
g_box1_j3 = inverse_m(g_Wbox_1) * g_Wj_3
g_box1_j4 = inverse_m(g_Wbox_1) * g_Wj_4

g_box2_j1 = inverse_m(g_Wbox_2) * g_Wj_1
g_box2_j2 = inverse_m(g_Wbox_2) * g_Wj_2
g_box2_j3 = inverse_m(g_Wbox_2) * g_Wj_3
g_box2_j4 = inverse_m(g_Wbox_2) * g_Wj_4

g_box3_j1 = inverse_m(g_Wbox_3) * g_Wj_1
g_box3_j2 = inverse_m(g_Wbox_3) * g_Wj_2
g_box3_j3 = inverse_m(g_Wbox_3) * g_Wj_3
g_box3_j4 = inverse_m(g_Wbox_3) * g_Wj_4

g_box4_j1 = inverse_m(g_Wbox_4) * g_Wj_1
g_box4_j2 = inverse_m(g_Wbox_4) * g_Wj_2
g_box4_j3 = inverse_m(g_Wbox_4) * g_Wj_3
g_box4_j4 = inverse_m(g_Wbox_4) * g_Wj_4


# Body Velocities for box and jack
V_b = unhat_m(inverse_m(g_Wbox)*g_Wbox.diff(t))
V_j = unhat_m(inverse_m(g_Wj) * g_Wj.diff(t))
'''

LAGRANGE = '''\
# Kinetic and Potential Energy
# CORRECTION: exact 1/2 instead of 0.5, so SymPy keeps exact fractions
KE = sym.simplify(sym.Rational(1,2)*(V_j.T)*j_inert*V_j + sym.Rational(1,2)*(V_b.T)*box_inert*V_b)[0]
V = g*tot_m_box*y_box + g*tot_m_jack*y_j

# Lagrangian
L = sym.simplify(KE - V)
L_mat = sym.Matrix([L])

# Euler-Lagrange Eqs
dL_dq = (L_mat.jacobian(q)).T
dLdq_d = (L_mat.jacobian(q_d)).T
dLdq_ddt = dLdq_d.diff(t)

lhs = dLdq_ddt - dL_dq
rhs = f_mat
eu_la = sym.Eq(lhs,rhs)

# Hamiltonian
ham = (dLdq_d.T*q_d)[0] - L

# Solving Euler-Lagrange Equations:
el_sol = sym.solve(eu_la,q_dd,dict = True)
eu_la
'''

LAMBDIFY = '''\
# Lammbdify
args = [q[0],q[1],q[2],q[3],q[4],q[5],q_d[0],q_d[1],q_d[2],q_d[3],q_d[4],q_d[5],t]
xdd_box_func = sym.lambdify(args,el_sol[0][q_dd[0]])
ydd_box_func = sym.lambdify(args,el_sol[0][q_dd[1]])
thetadd_box_func = sym.lambdify(args,el_sol[0][q_dd[2]])
xdd_j_func = sym.lambdify(args,el_sol[0][q_dd[3]])
ydd_j_func = sym.lambdify(args,el_sol[0][q_dd[4]])
thetadd_j_func = sym.lambdify(args,el_sol[0][q_dd[5]])
'''

DUMMIES = '''\
# Dummy Symbols
x_box_dum,y_box_dum,theta_box_dum,x_j_dum,y_j_dum,theta_j_dum,x_box_d_dum,y_box_d_dum,theta_box_d_dum,x_j_d_dum,y_j_d_dum,theta_j_d_dum = sym.symbols(r'{x}_{box},{y}_{box},{\\theta}_{box},{x}_{jack},{y}_{jack},{\\theta}_{jack},\\dot{x}_{box},\\dot{y}_{box},\\dot{\\theta}_{box},\\dot{x}_{jack},\\dot{y}_{jack},\\dot{\\theta}_{jack}')
dum_q = [x_box_dum,y_box_dum,theta_box_dum,x_j_dum,y_j_dum,theta_j_dum]
dum_list = sym.Matrix([x_box_d_dum,y_box_d_dum,theta_box_d_dum,x_j_d_dum,y_j_d_dum,theta_j_d_dum])
dum_tot = [x_box_dum,y_box_dum,theta_box_dum,x_j_dum,y_j_dum,theta_j_dum,x_box_d_dum,y_box_d_dum,theta_box_d_dum,x_j_d_dum,y_j_d_dum,theta_j_d_dum]

# dummy plus symbols
x_box_d_plus,y_box_d_plus,theta_box_d_plus,x_j_d_plus,y_j_d_plus,theta_j_d_plus = sym.symbols(r'\\dot{x}_{box}^{+},\\dot{y}_{box}^{+},\\dot{\\theta}_{box}^{+},\\dot{x}_{jack}^{+},\\dot{y}_{jack}^{+},\\dot{\\theta}_{jack}^{+}')
plus_list = [x_box_d_plus,y_box_d_plus,theta_box_d_plus,x_j_d_plus,y_j_d_plus,theta_j_d_plus]

# CORRECTION: velocities are replaced before positions, because q(t) also appears inside
# its own derivative. Replacing q first would turn d/dt x_box(t) into d/dt of a constant.
dum_vars = [(q_d[0],x_box_d_dum),(q_d[1],y_box_d_dum),(q_d[2],theta_box_d_dum),
            (q_d[3],x_j_d_dum),(q_d[4],y_j_d_dum),(q_d[5],theta_j_d_dum),
            (q[0],x_box_dum),(q[1],y_box_dum),(q[2],theta_box_dum),
            (q[3],x_j_dum),(q[4],y_j_dum),(q[5],theta_j_dum)]

dum2plus_vars = {x_box_d_dum:x_box_d_plus,y_box_d_dum:y_box_d_plus,theta_box_d_dum:theta_box_d_plus,x_j_d_dum:x_j_d_plus,y_j_d_dum:y_j_d_plus,theta_j_d_dum:theta_j_d_plus}
'''

SUBS = '''\
# Substituting in dummy variables and plus variables
ham_dum = ham.subs(dum_vars)
ham_plus = ham_dum.subs(dum2plus_vars)

dLdq_d_dum = dLdq_d.subs(dum_vars)
dLdq_d_plus = dLdq_d.subs(dum_vars).subs(dum2plus_vars)
'''

PHI = '''\
# Impacts For Each Wall:
# Function of Phi: the distance from each of the jack's masses to each wall
# CORRECTION: every phi is now positive inside the box, zero at contact and negative outside.
# Entry [3] of a transformation is its x offset and entry [7] its y offset. Walls 1 (right)
# and 4 (top) are approached from inside with a negative offset, so their sign is flipped.
phi = sym.Matrix([
    [-(g_box1_j1[3])],[-(g_box1_j2[3])],[-(g_box1_j3[3])],[-(g_box1_j4[3])], # wall 1 (right): x
    [(g_box2_j1[7])],[(g_box2_j2[7])],[(g_box2_j3[7])],[(g_box2_j4[7])],     # wall 2 (bottom): y
    [(g_box3_j1[3])],[(g_box3_j2[3])],[(g_box3_j3[3])],[(g_box3_j4[3])],     # wall 3 (left): x
    [-(g_box4_j1[7])],[-(g_box4_j2[7])],[-(g_box4_j3[7])],[-(g_box4_j4[7])]]).subs(dum_vars) # wall 4 (top): y
phi = sym.simplify(phi)
dphi_dq = phi.jacobian(dum_q)
'''

IMPACT_EQS = '''\
# Impact Equations
imp_list = []
lhs = sym.Matrix([dLdq_d_plus[0]-dLdq_d_dum[0],dLdq_d_plus[1]-dLdq_d_dum[1],dLdq_d_plus[2]-dLdq_d_dum[2],dLdq_d_plus[3]-dLdq_d_dum[3],dLdq_d_plus[4]-dLdq_d_dum[4],dLdq_d_plus[5]-dLdq_d_dum[5],ham_plus-ham_dum])

# Impact Equation and Impact Eqs List
for i in range(phi.shape[0]):
  rhs = sym.Matrix([lambd*dphi_dq[i,0],lambd*dphi_dq[i,1],lambd*dphi_dq[i,2],lambd*dphi_dq[i,3],lambd*dphi_dq[i,4],lambd*dphi_dq[i,5],0])
  imp_eqs = sym.Eq(lhs,rhs)
  imp_list.append(imp_eqs)


phi_func = sym.lambdify([x_box_dum,y_box_dum,theta_box_dum,x_j_dum,y_j_dum,theta_j_dum,x_box_d_dum,y_box_d_dum,theta_box_d_dum,x_j_d_dum,y_j_d_dum,theta_j_d_dum],phi)

# CORRECTION: solve the impact equations once, with letters, instead of at every impact.
# The momentum rows give qdot(+) = qdot(-) + lambda * M^-1 * Dphi^T. Putting that into
# H(+) = H(-) leaves (1/2) a lambda^2 + b lambda = 0, with a = Dphi M^-1 Dphi^T and
# b = Dphi qdot(-). The roots are 0 (nothing happened) and the impact, lambda = -2b/a.
a_imp, b_imp = sym.symbols('a b', real=True)
lambda_sol = [r for r in sym.solve(a_imp*lambd**2/2 + b_imp*lambd, lambd) if r != 0][0]
print('lambda =', lambda_sol)
lambda_func = sym.lambdify([a_imp, b_imp], lambda_sol)
dphi_func = sym.lambdify(dum_q, dphi_dq)
mass_matrix = np.array(dLdq_d.jacobian(q_d), dtype=float)  # the masses and inertias
'''

IMPACT_FUNCS = '''\
def impact_condition(s, s_trial):
    """ This function checks a trial step for impact.
    CORRECTION: it no longer uses a threshold. It returns
      (False, None)  if every phi is still positive after the trial step,
      (True, i)      if constraint i is violated and the jack is moving into that wall
                     (the deepest one if several are),
      (True, None)   if a wall is crossed but not being approached yet, so the step should be halved.
    """
    val_phi = np.array(phi_func(*s_trial), dtype=float).ravel()
    if not np.all(np.isfinite(val_phi)):
      raise FloatingPointError("the trial step produced a non-finite state")
    violated = np.flatnonzero(val_phi <= 0)
    if violated.size == 0:
      return (False, None)
    rate = np.array(dphi_func(*s[:6]), dtype=float) @ s[6:]   # d(phi)/dt for each wall
    approaching = violated[rate[violated] < 0]
    if approaching.size == 0:
      return (True, None)
    return (True, int(approaching[np.argmin(val_phi[approaching])]))

def impact_update(s, impact_num):
    """ This function updates the system after impact.
    It returns the updated s array after impact.
    CORRECTION: it uses the solved formula for lambda, so it never returns None, and it
    checks that the wall pushes (lambda > 0) rather than pulls.
    """
    D = np.array(dphi_func(*s[:6]), dtype=float)[impact_num]
    Minv_D = np.linalg.solve(mass_matrix, D)
    lamb_sol = float(lambda_func(D @ Minv_D, D @ s[6:]))
    if not lamb_sol > 0:
      raise RuntimeError(f"no pushing impact found for constraint {impact_num}")
    return np.concatenate([s[:6], s[6:] + lamb_sol*Minv_D])
'''

RUN = '''\
# Simulate the motion:
tvec, traj, impacts = simulate(dyn, s0, tspan, dt, integrate)

closest = min(np.array(phi_func(*s), dtype=float).min() for s in traj.T)
print(f"{len(impacts)} impacts. Smallest distance from any jack mass to a wall: {closest:.4f} m (positive = inside)")
assert closest > 0, "the jack left the box"

# CORRECTION: the plot labels now match the rows of traj:
# 0-2 box position, 3-5 jack position, 6-8 box velocity, 9-11 jack velocity
names = ['x', 'y', 'theta']
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
for ax, (title, rows, unit) in zip(axes.ravel(), [
    ('Box Motion', [0, 1, 2], 'm, rad'), ('Jack Motion', [3, 4, 5], 'm, rad'),
    ('Box Velocity', [6, 7, 8], 'm/s, rad/s'), ('Jack Velocity', [9, 10, 11], 'm/s, rad/s')]):
    for name, r in zip(names, rows):
        ax.plot(tvec, traj[r], label=name + ('_dot' if r >= 6 else ''))
    ax.set_title(title)
    ax.set_ylabel(unit)
    ax.legend(loc='upper left')
for ax in axes[1]:
    ax.set_xlabel('time (s)')
plt.tight_layout()
plt.show()
'''

ANIMATE = '''\
def animate(traj,T = 10):

    ################################
    # Imports required for animation.
    from plotly.offline import init_notebook_mode, iplot
    import plotly.graph_objects as go

    init_notebook_mode(connected=False)

    xbox, ybox, thetabox = traj[0], traj[1], traj[2]
    xj, yj, thetaj = traj[3], traj[4], traj[5]

    # CORRECTION: about 30 frames per second of motion, instead of one per time step
    every = max(1, round(1/(30*dt)))
    frames_k = range(0, traj.shape[1], every)

    # CORRECTION: the view fits the whole run. The box sinks over time, because the
    # support carries its own weight but not the jack's.
    reach = np.sqrt(2)*L_box + 1
    xm, xM = xbox.min() - reach, xbox.max() + reach
    ym, yM = ybox.min() - reach, ybox.max() + reach

    def draw(k):
        g_Wj_array = g_matrix_np(xj[k], yj[k],thetaj[k])
        g_Wbox_array = g_matrix_np(xbox[k], ybox[k],thetabox[k])
        box = [g_Wbox_array.dot(np.array([px, py, 0, 1])) for px, py in
               [(L_box, L_box), (L_box, -L_box), (-L_box, -L_box), (-L_box, L_box), (L_box, L_box)]]
        jack = [g_Wj_array.dot(np.array([px, py, 0, 1])) for px, py in
                [(L_j, 0), (-L_j, 0), (np.nan, np.nan), (0, -L_j), (0, L_j)]]
        return [dict(x=[b[0] for b in box], y=[b[1] for b in box], mode='lines',
                     line=dict(color='red', width=3), name='Box'),
                dict(x=[j[0] for j in jack], y=[j[1] for j in jack], mode='lines+markers',
                     line=dict(color='green', width=3), marker=dict(color='purple', size=7), name='Jack')]

    layout=dict(xaxis=dict(range=[xm, xM], autorange=False, zeroline=False, title='x (m)'),
                yaxis=dict(range=[ym, yM], autorange=False, zeroline=False, scaleanchor = "x", title='y (m)'),
                title='Box with Jack Final Simulation', height=700,
                hovermode='closest',
                updatemenus= [{'type': 'buttons',
                               'buttons': [{'label': 'Play','method': 'animate',
                                            'args': [None, {'frame': {'duration': 1000*every*dt, 'redraw': False}, 'fromcurrent': True}]},
                                           {'args': [[None], {'frame': {'duration': 0, 'redraw': False}, 'mode': 'immediate',
                                            'transition': {'duration': 0}}],'label': 'Pause','method': 'animate'}
                                          ]
                              }]
               )
    figure1=dict(data=draw(0), layout=layout, frames=[dict(data=draw(k)) for k in frames_k])
    iplot(figure1)
'''

CELLS = [
    ("markdown", INTRO), ("code", IMPORTS), ("markdown", PARAMETERS_MD), ("code", PARAMETERS),
    ("code", FUNCTIONS), ("code", SYMBOLS), ("code", "box_inert"), ("code", TRANSFORMS),
    ("code", LAGRANGE), ("code", LAMBDIFY), ("code", DUMMIES), ("code", SUBS), ("code", PHI),
    ("code", IMPACT_EQS), ("code", IMPACT_FUNCS), ("code", RUN), ("code", ANIMATE),
    ("code", "animate(traj)"),
]


def main():
    nb = nbformat.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                  "language": "python"}, "colab": {"provenance": []}}
    nb.cells = [
        nbformat.v4.new_markdown_cell(src) if kind == "markdown" else nbformat.v4.new_code_cell(src)
        for kind, src in CELLS
    ]
    OUT.parent.mkdir(exist_ok=True)
    nbformat.write(nb, OUT)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
