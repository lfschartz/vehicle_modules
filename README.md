# Quarter-Car, Half-Car, and Full-Car Vertical Dynamics Labs Overview

# This repository contains a complete three-lab sequence introducing students to vehicle vertical dynamics, progressing from a quarter-car model to a half-car pitch model, and finally a full planar model with heave, roll, and pitch.

# Each lab includes:
- Background theory
- A structured Jupyter notebook
- Fully defined Python model functions
- Simulation tasks
- Interpretation questions
- Optional extensions

# The labs emphasize computational modeling, physical interpretation, parameter sensitivity, and engineering communication.
# Each lab is designed to span three weeks, making this a nine-week module suitable for undergraduate dynamics, modeling, or controls courses.

Repository Structure
├── veh_dyn/
│   ├── models.py               # All model equations (quarter, half, full)
│   ├── simulation.py           # solve_ivp wrappers
│   ├── profiles.py             # Road and acceleration profiles
│   └── utils.py                # Plotting and helper functions
│
├── quarter_car_lab.ipynb       # Lab 1
├── half_car_lab.ipynb          # Lab 2
├── full_planar_model_lab.ipynb # Lab 3
│
└── README.md                   # This document

# Software Requirements: 

- Python 3.9+
- NumPy
- SciPy
- Matplotlib
- Jupyter Notebook / Jupyter Lab
- A conda environment is recommended.



----------------------------------------
# Course Timeline Summary (9 Weeks)
----------------------------------------
# Week	Lab	    Topic
- 1	    Lab 1	Quarter-car: setup + static sag
- 2	    Lab 1	Road excitation simulations
- 3	    Lab 1	Interpretation + reporting
- 4	    Lab 2	Half-car: setup + static equilibrium
- 5	    Lab 2	Braking simulations
- 6	    Lab 2	Interpretation + reporting
- 7	    Lab 3	Full-car: setup + static equilibrium
- 8	    Lab 3	Vertical + braking response
- 9	    Lab 3	Lane change + roll-stiffness analysis



----------------------------------------
# LAB 1 — Quarter-Car Model
# Ride Dynamics, Static Sag, Road Excitations
----------------------------------------
# Learning Objectives:

- Implement and simulate a 2-DOF quarter-car model
- Compute static sag
- Apply multiple road inputs (step, bump, sinusoid)
- Interpret displacement, acceleration, suspension travel, and tire forces

# Three-Week Schedule for Lab 1:

# Week 1 — Concepts, Setup, and Static Sag

# Goals:

- Understand the physical quarter-car system
- Review equations of motion
- Learn road profile functions

# Tasks:

- Load and run quarter_car_lab.ipynb
- Set masses, stiffnesses, and damping
- Compute static sag
- Verify equilibrium

# Deliverables:

- Sag calculation
- Short explanation of equilibrium

# Week 2 — Road Input Simulations

# Goals:

- Learn how road disturbances propagate through suspension and tires

# Tasks:

- Simulate bump, step, and sine road profiles

# Plot:

- sprung/unsprung displacements
- velocities
- accelerations
- suspension/tire deflection
- Compare damping cases

# Deliverables:

- Plots for all road profiles
- Short explanation of resonance and damping

# Week 3 — Interpretation and Reporting

# Goals:

- Demonstrate understanding of the system’s physics

# Tasks:

- Complete notebook questions
- Write a short mini-report summarizing findings
- Optional: create transmissibility or frequency-response plots

# Deliverables:

- Completed notebook + summary write-up

----------------------------------------
# LAB 2 — Half-Car Model
# Heave + Pitch, Braking Load Transfer
----------------------------------------
# Learning Objectives:

- Model and simulate a 4-DOF half-car system
- Compute front/rear sag
- Study braking dynamics and pitch motion
- Approximate dynamic load transfer

# Three-Week Schedule for Lab 2:
# Week 4 — Concepts & Static Equilibrium

# Goals:

- Understand pitch geometry
- Set up front/rear suspensions

# Tasks:

- Load half_car_lab.ipynb
- Compute static equilibrium
- Verify load distribution (front vs rear)

# Deliverables:

- Sag table (front, rear)
- Explanation of front/rear stiffness relationship

# Week 5 — Braking Simulation

# Goals:

- Analyze transient pitch response

# Tasks:

- Apply braking acceleration profile
- Simulate:
- - heave
- - pitch
- - unsprung motion
- - approximate normal loads
- Identify steady-state vs transient pitch

# Deliverables:

- Plots of heave, pitch, and normal load curves
- Written interpretation

# Week 6 — Interpretation & Reporting

# Goals:

- Understand the physics behind pitch and load transfer

# Tasks:

- Complete notebook questions
- Summarize behavior under braking
- Optional extension: acceleration event or asymmetric suspensions

# Deliverables:

- Completed notebook + summary

----------------------------------------
# LAB 3 — Full Planar Model
# Heave, Roll, Pitch; Maneuver Simulation
----------------------------------------
# Learning Objectives

- Work with a 20-state full-vehicle planar model
- Solve full static equilibrium
- Simulate vertical, braking, and lane-change dynamics
- Conduct a roll-stiffness sensitivity study

# Important Modeling Note for Students:

- The full planar model does not include lateral tire forces or track-width geometry.
- Therefore during a lane-change maneuver:
- - Roll is extremely small
- - Heave does not behave realistically (so it is not plotted)
- - Pitch shows small inertial coupling but no load transfer

- This is expected and is part of the modeling lesson.

# Three-Week Schedule for Lab 3
# Week 7 — Model Setup & Static Equilibrium

# Goals:

- Understand the 20-state structure and corner kinematics

# Tasks:

- Load full_planar_model_lab.ipynb
- Run compute_static_equilibrium
- Verify:
- - body sag
- - unsprung sag
- - corner symmetry

# Deliverables:

- Static equilibrium state vector
- Written explanation of the 5×5 system

# Week 8 — Vertical & Braking Response

# Goals:

- Validate static equilibrium through simulation
- Study braking in a 3-axis body

# Tasks:

- Run “do-nothing” simulation
- Apply braking acceleration

# Plot:

- heave
- pitch
- roll (small, but included)
- approximate normal loads

# Deliverables:

- Correctly labeled plots
- Interpretation of braking in a full-car context

# Week 9 — Lane Change & Roll Stiffness Study

# Goals:

- Analyze roll/pitch coupling during lateral maneuvers
- Explore suspension tuning effects

# Tasks:

- Run lane-change simulation
- Plot roll and pitch only
- Sweep roll stiffness multipliers
- Compare max roll angles

# Deliverables:

- Lane-change roll/pitch curves
- Stiffness sweep summary plot
- Explanations of:
- - Why roll is small in this model
- - How stiffness affects motion
