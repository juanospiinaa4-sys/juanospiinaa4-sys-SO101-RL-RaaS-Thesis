\# Reinforcement Learning-Based Robotics-as-a-Service Framework for the SO-101 Manipulator



\## Project Overview



This repository contains the source code and supplementary experimental evidence for the bachelor's thesis entitled \*\*Design and Implementation of a Reinforcement Learning-Based Robotics-as-a-Service Framework for a Robotic Manipulator\*\*.



\*\*Author:\*\* Juan Manuel Rozo Ospina  

\*\*Supervisor:\*\* Professor Nayrod Villa  

\*\*University:\*\* Kyungdong University Global  

\*\*Department:\*\* Smart Computing  

\*\*Year:\*\* 2026



\## Research Objectives



The research investigates the integration of reinforcement learning-based robotic manipulation policies into a simulation-based Robotics-as-a-Service framework, evaluating nominal task performance, robustness under controlled disturbances, and software-service completion.



\## Robotic Capabilities



\- Touch

\- LookAt

\- Move

\- PickLift

\- PickAndPlace



\## Technologies



\- Python

\- PyTorch

\- NVIDIA Warp

\- MuJoCo

\- Gymnasium

\- Proximal Policy Optimization (PPO)

\- Behavior Cloning (BC)

\- Curriculum Learning

\- Streamlit

\- SQLite

\- REST API



\## Experimental Results



| Capability | Nominal task success |

|---|---:|

| Touch | 100% |

| LookAt | 100% |

| Move | 100% |

| PickLift | 100% |

| PickAndPlace | 78% |



The final evaluation comprised 500 valid nominal policy observations and 6,000 robustness trials.



Original nominal service completion was 99.6% (498/500). Following the infrastructure repair, all 6,000 robustness requests reached the completed service state.



Policy success and service completion were evaluated independently.



\## Repository Organization



\- `so101-nexus/` — Reinforcement learning and simulation implementation.

\- `so101-raas/` — Robotics-as-a-Service framework and dashboard.

\- `checkpoints/` — Selected policy artifacts, where included.

\- `evidence/` — Experimental results and reproducibility material.

\- `docs/` — Technical documentation and setup instructions.



\## Reproducibility



The project was developed using Windows 11 and an NVIDIA GeForce RTX 3050 Ti Laptop GPU.



Refer to the component-specific README files, dependency configurations and experimental evidence for setup, policy execution and evaluation. Any separately required checkpoints or datasets should be obtained and configured before execution.



\## Research Scope



The framework was implemented and evaluated in simulation. Physical robotic deployment, simulation-to-real transfer and production-scale cloud operation remain directions for future research.



\## Acknowledgements



This research was conducted at Kyungdong University Global under the supervision of Professor Nayrod Villa. The original third-party software, models and dependencies retain their respective authorship and licensing terms.

